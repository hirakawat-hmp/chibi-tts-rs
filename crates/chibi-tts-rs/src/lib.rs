//! Japanese text to speech with chibi-tts's voices and chibi-yomi's readings. See README.md.
#[cfg(not(target_arch = "wasm32"))]
#[doc(hidden)]
pub mod cli;
mod gguf;
mod lexibit;
mod load;
mod math;
mod matrix;
mod nn;
mod replace;
mod simd;
mod text;
mod voice;
pub mod wav;
mod weights;
mod yomi;

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

pub use matrix::Precision;

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// More characters, phonemes or frames than a model takes at once.
    TooLong,
    Other(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::TooLong => f.write_str("the sentence is longer than the model takes"),
            Error::Other(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for Error {}

impl From<String> for Error {
    fn from(why: String) -> Self {
        Error::Other(why)
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    /// An index into `Engine::voices`.
    pub voice: usize,
    /// 0.25 to 4; 1 is the voice's own speed.
    pub speed: f32,
    /// Sentences spoken at once. The audio is the same for any number.
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options { voice: 0, speed: 1.0, threads: 1 }
    }
}

/// What the voice model reads of a sentence or a part of one.
#[derive(Clone, Debug, PartialEq)]
pub struct Utterance {
    pub ids: Vec<usize>,
    pub pitch: Vec<usize>,
}

/// What an id of an utterance stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Phone,
    /// The end of an accent phrase that speech goes on after.
    Phrase,
    /// A pause, or the mark that ends the sentence.
    Pause,
    /// The silence before the first phone or after the last.
    Edge,
}

/// Speech with where each id of its utterance starts, in samples.
#[derive(Clone, Debug)]
pub struct Speech {
    pub samples: Vec<f32>,
    pub starts: Vec<(Kind, usize)>,
}

/// A sentence in NFKC -> LexiBit-Yomi's JSON for it.
pub type Read = Box<dyn Fn(&str) -> Result<String, String> + Send + Sync>;

/// What reads the sentences: the model's files.
pub enum Reader {
    /// chibi-yomi's GGUF file, and the text of its words.tsv, or "" to do without the English words.
    ChibiYomi { model: Vec<u8>, words: String },
    /// LexiBit-Yomi's .lbq and .lyx files.
    #[cfg(all(feature = "lexibit", not(target_arch = "wasm32")))]
    LexiBitYomi { model: Vec<u8>, dictionary: Vec<u8> },
    /// LexiBit-Yomi run by the caller: a sentence in NFKC -> its JSON.
    LexiBitOutside(Read),
}

#[cfg(not(target_arch = "wasm32"))]
impl Reader {
    /// The reader `chibi`, `lexibit` or `lexibit-standard`, from the files that scripts/fetch-models.sh puts in `folder`.
    pub fn from_folder(folder: &std::path::Path, name: &str) -> Result<Reader, Error> {
        let file = |name: &str| read_model(&folder.join(name));
        match name {
            "chibi" => Ok(Reader::ChibiYomi {
                model: file("chibi-yomi-int4.gguf")?,
                words: String::from_utf8(file("words.tsv")?).map_err(|e| e.to_string())?,
            }),
            #[cfg(feature = "lexibit")]
            "lexibit" | "lexibit-standard" => {
                let size = if name == "lexibit" { "fast" } else { "standard" };
                Ok(Reader::LexiBitYomi {
                    model: file(&format!("lexibit-yomi-{size}.lbq"))?,
                    dictionary: file("dictionary.lyx")?,
                })
            }
            other => Err(Error::Other(format!("{other} という読みはありません"))),
        }
    }
}

/// A model file, or an error that says how to get it.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_model(path: &std::path::Path) -> Result<Vec<u8>, Error> {
    std::fs::read(path).map_err(|e| {
        Error::Other(format!("{} を読めません: {e}\nREADMEの手順でモデルを取得してください", path.display()))
    })
}

enum Reading {
    Chibi(Box<yomi::Model>, yomi::words::Words),
    LexiBit(Read),
}

pub struct Engine {
    reading: Reading,
    replacements: replace::Replacements,
    symbols: text::Symbols,
    voice: voice::Model,
}

/// Whether `kana` is katakana that can be read by itself, as the reading of a word.
pub fn is_reading(kana: &str) -> bool {
    yomi::layer1::moras_of(kana).is_ok_and(|moras| !moras.is_empty())
}

/// The loudest sample a clip keeps: the model sometimes peaks above 1, which a 16-bit file would clip.
const PEAK: f32 = 0.99;

impl Engine {
    /// `voice` is chibi-tts's GGUF file.
    pub fn new(voice: Vec<u8>, reader: Reader, precision: Precision) -> Result<Engine, Error> {
        let voice = voice::Model::new(&gguf::read(voice)?, precision)?;
        let reading = match reader {
            Reader::ChibiYomi { model, words } => {
                let model = yomi::Model::new(&gguf::read(model)?, precision)?;
                let mut dictionary = yomi::words::Words::default();
                if !words.is_empty() {
                    dictionary.load(&words)?;
                }
                Reading::Chibi(Box::new(model), dictionary)
            }
            #[cfg(all(feature = "lexibit", not(target_arch = "wasm32")))]
            Reader::LexiBitYomi { model, dictionary } => {
                let reader = lexibit::native::Reader::new(&model, &dictionary)?;
                Reading::LexiBit(Box::new(move |sentence| reader.read(sentence)))
            }
            Reader::LexiBitOutside(read) => Reading::LexiBit(read),
        };
        let symbols = text::Symbols::new(&voice.config.symbols, voice.config.pitch_values)?;
        Ok(Engine { reading, replacements: Default::default(), symbols, voice })
    }

    pub fn voices(&self) -> &[String] {
        &self.voice.config.voices
    }

    pub fn sample_rate(&self) -> u32 {
        self.voice.config.sample_rate as u32
    }

    /// Adds a word of four or more Latin letters, or a phrase of words joined by single spaces, or replaces its reading,
    /// which is in katakana. For chibi-yomi alone.
    pub fn add_word(&mut self, word: &str, reading: &str) -> Result<(), Error> {
        match &mut self.reading {
            Reading::Chibi(_, words) => Ok(words.add(word, reading)?),
            Reading::LexiBit(_) => Err(Error::Other("words are added to chibi-yomi alone".into())),
        }
    }

    /// Sets the words that are read otherwise, for any reader: pairs of a word as it is written and what is read in its
    /// place, such as its katakana. The longest word goes first, and the case is ignored from four Latin letters on. A
    /// word is not found where a sentence ends inside it.
    pub fn set_replacements(&mut self, words: Vec<(String, String)>) {
        self.replacements = replace::Replacements::new(words);
    }

    /// Speech for `text`, sentence by sentence. Text without anything to pronounce is an error.
    pub fn speak(&self, text: &str, options: &Options) -> Result<Vec<f32>, Error> {
        let sentences = text::sentences(&text::finished(text));
        let parts =
            in_order(sentences.len(), options.threads, |i| self.speak_sentence(&sentences[i], options));
        let parts = parts.into_iter().collect::<Result<Vec<_>, _>>()?;
        let mut audio = Vec::with_capacity(parts.iter().map(Vec::len).sum());
        for part in parts {
            audio.extend(part);
        }
        if audio.is_empty() {
            return Err(Error::Other("there is nothing to read in the text".into()));
        }
        let loudest = audio.iter().fold(0f32, |m, v| m.max(v.abs()));
        if loudest > PEAK {
            audio.iter_mut().for_each(|v| *v *= PEAK / loudest);
        }
        Ok(audio)
    }

    /// The sentences of `text` that `speak_sentence` takes.
    pub fn sentences(text: &str) -> Vec<String> {
        text::sentences(&text::finished(text))
    }

    /// The first sentence of a text that is still coming in, and the bytes it takes up; None while what comes next could
    /// belong to it. It is one of `sentences`, or empty where nothing is pronounced.
    pub fn first_sentence(text: &str) -> Option<(String, usize)> {
        let end = text::first_end(text)?;
        Some((text::sentences(&text[..end]).pop().unwrap_or_default(), end))
    }

    /// Speech for one sentence, for playing it before the next is ready; its peak is as the model gives it. A sentence
    /// longer than the models take is spoken in parts, and one without anything to pronounce is silent.
    pub fn speak_sentence(&self, sentence: &str, options: &Options) -> Result<Vec<f32>, Error> {
        let spoken = self.read(sentence).and_then(|u| match u {
            Some(u) => self.synthesize(&u, options),
            None => Ok(Vec::new()),
        });
        match spoken {
            Err(Error::TooLong) => {
                let mut audio = Vec::new();
                for part in text::shorter(sentence) {
                    audio.extend(self.speak_sentence(&part, options)?);
                }
                Ok(audio)
            }
            other => other,
        }
    }

    /// What the voice model reads of a sentence, or None when there is nothing to pronounce.
    pub fn read(&self, sentence: &str) -> Result<Option<Utterance>, Error> {
        let sentence = self.replacements.apply(&text::normalized(sentence));
        let layer = match &self.reading {
            Reading::Chibi(model, words) => {
                let sentence = words.substitute(&sentence);
                let reading = model.read(&sentence)?;
                // A reading that is no Japanese, such as a ー alone, is skipped as upstream skips it.
                yomi::layer1::layer1(&sentence, &reading.tokens, &reading.long).ok()
            }
            Reading::LexiBit(read) => lexibit::layer_of(&read(&sentence)?)?,
        };
        let Some(layer) = layer else { return Ok(None) };
        let utterance = self.symbols.utterance(&layer);
        // Upstream's margin.
        if utterance.ids.len() > self.voice.config.max_tokens - 12 {
            return Err(Error::TooLong);
        }
        Ok(Some(utterance))
    }

    /// Speech for an utterance.
    pub fn synthesize(&self, utterance: &Utterance, options: &Options) -> Result<Vec<f32>, Error> {
        Ok(self.voice.synthesize(utterance, options.voice, options.speed)?.0)
    }

    /// The same, with where each id starts.
    pub fn synthesize_timed(&self, utterance: &Utterance, options: &Options) -> Result<Speech, Error> {
        let (samples, frames) = self.voice.synthesize(utterance, options.voice, options.speed)?;
        let mut at = 0;
        let starts = utterance.ids.iter().zip(frames).map(|(&id, frames)| {
            let start = at;
            at += frames * self.voice.config.hop;
            (self.kind(id), start)
        });
        Ok(Speech { starts: starts.collect(), samples })
    }

    fn kind(&self, id: usize) -> Kind {
        let c = &self.voice.config;
        match c.symbols[id].as_str() {
            _ if c.phones[id] => Kind::Phone,
            "<sp>" => Kind::Phrase,
            "_" | "?" | "!" => Kind::Pause,
            _ => Kind::Edge,
        }
    }
}

/// `work(0)..work(count - 1)`, made by up to `threads` threads.
fn in_order<T: Send>(count: usize, threads: usize, work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if threads.min(count) <= 1 {
        return (0..count).map(work).collect();
    }
    let (next, done) = (AtomicUsize::new(0), Mutex::new(Vec::with_capacity(count)));
    std::thread::scope(|scope| {
        for _ in 0..threads.min(count) {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= count {
                        break;
                    }
                    let made = work(i);
                    done.lock().unwrap().push((i, made));
                }
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, made)| made).collect()
}
