//! Speech for a text that is still coming in, such as an LLM's answer. See README.md.
//!
//! Both models read a sentence whole, so a sentence is not spoken letter by letter but up to each 、. Every time, it is
//! read and synthesized again from its start, and only what has not been given yet is taken from it: a clause made alone
//! would sound like the start of a new sentence.
mod markdown;

use std::sync::Arc;

pub use chibi_tts_rs;
use chibi_tts_rs::{Engine, Error, Kind, Options, Speech};
pub use markdown::Markdown;

/// The model's samples peak at up to 1.2, and the loudest of a text is not known before its end, so all are given a bit
/// lower, and the few that are still too loud are cut.
const GAIN: f32 = 0.85;
const PEAK: f32 = 0.99;

/// A sentence of this many characters ends at its next 、: it is made again at each one, and the voice model takes 32
/// seconds at most.
const LONG: usize = 120;

/// The model begins with some 0.15 seconds of silence. Before the first sound of all, only these samples of it are kept.
const LEAD: usize = 480;
const SILENCE: f32 = 0.003;

/// Samples over which speech that goes on begins, for where the model puts no pause.
const RISE: usize = 120;

/// For `Stream::phones` after a text too long to be read whole: no pause comes after so many.
const UNKNOWN: usize = usize::MAX;

pub struct Stream {
    engine: Arc<Engine>,
    options: Options,
    /// The text from the start of the sentence being spoken.
    text: String,
    /// The bytes of it that are spoken.
    spoken: usize,
    /// The phones that are spoken.
    phones: usize,
    finished: bool,
    /// Whether anything has been spoken.
    begun: bool,
}

impl Stream {
    pub fn new(engine: Arc<Engine>, options: Options) -> Stream {
        Stream { engine, options, text: String::new(), spoken: 0, phones: 0, finished: false, begun: false }
    }

    /// Adds text. Nothing is computed until `next_audio`.
    pub fn push(&mut self, text: &str) {
        self.text.push_str(text);
    }

    /// Tells that no more text comes, so that what is left is spoken without waiting for the end of its sentence.
    pub fn finish(&mut self) {
        self.finished = true;
    }

    /// The next piece of the speech, to be played right after the one before; None until there is more text. After an
    /// error, the next call goes on after the text that could not be spoken.
    pub fn next_audio(&mut self) -> Result<Option<Vec<f32>>, Error> {
        loop {
            let (sentence, used, ends) = if let Some((sentence, used)) = Engine::first_sentence(&self.text) {
                (sentence, used, true)
            } else if self.finished && !self.text.is_empty() {
                let sentence = Engine::sentences(&self.text).pop().unwrap_or_default();
                (sentence, self.text.len(), true)
            } else if let Some(end) = last_clause(&self.text, self.spoken) {
                (self.text[..end].to_owned(), end, self.text[..end].chars().count() >= LONG)
            } else {
                return Ok(None);
            };
            // A sentence whose last words are spoken, as in 「行こう。」, still has the silence at its end.
            let made = if is_spoken(&self.text[self.spoken..used]) || ends && self.spoken > 0 {
                self.speak(&sentence, used, ends)
            } else {
                Ok(Vec::new())
            };
            if ends {
                self.text.drain(..used);
                (self.spoken, self.phones) = (0, 0);
            } else {
                self.spoken = used;
            }
            let mut audio = made?;
            if !audio.is_empty() {
                audio.iter_mut().for_each(|v| *v = (*v * GAIN).clamp(-PEAK, PEAK));
                if !std::mem::replace(&mut self.begun, true) {
                    let sound = audio.iter().position(|v| v.abs() > SILENCE).unwrap_or(0);
                    audio.drain(..sound.saturating_sub(LEAD));
                }
                return Ok(Some(audio));
            }
        }
    }

    /// Speech for what is new in `sentence`, the first `used` bytes of the text. Unless the sentence `ends` there, it
    /// stops where the pause at its end begins, since the next piece begins with that pause.
    fn speak(&mut self, sentence: &str, used: usize, ends: bool) -> Result<Vec<f32>, Error> {
        let utterance = match self.engine.read(sentence) {
            Ok(Some(utterance)) => utterance,
            Ok(None) => return Ok(Vec::new()),
            Err(Error::TooLong) => {
                self.phones = UNKNOWN;
                return self.alone(used);
            }
            Err(why) => return Err(why),
        };
        let speech = match self.engine.synthesize_timed(&utterance, &self.options) {
            Err(Error::TooLong) => {
                self.phones = UNKNOWN;
                return self.alone(used);
            }
            speech => speech?,
        };
        let before = std::mem::replace(&mut self.phones, phones(&speech));
        let from = if self.spoken == 0 {
            0
        } else if let Some(at) = pause_after(&speech, before) {
            at
        } else {
            // The longer text is read otherwise, and nothing tells where the new part begins.
            return self.alone(used);
        };
        let to = if ends { speech.samples.len() } else { end_of_speech(&speech) };
        let mut audio = speech.samples;
        audio.truncate(to);
        audio.drain(..from.min(to));
        if self.spoken > 0 {
            rise(&mut audio);
        }
        Ok(audio)
    }

    /// Speech for the new text by itself.
    fn alone(&self, used: usize) -> Result<Vec<f32>, Error> {
        self.engine.speak_sentence(&self.text[self.spoken..used], &self.options)
    }
}

fn is_spoken(text: &str) -> bool {
    text.chars().any(char::is_alphanumeric)
}

/// Where the last clause of `text` ends that has something to pronounce after `from`: after 、, or after the marks that end a
/// sentence inside brackets, once more text follows them. (Outside brackets `Engine::first_sentence` has ended it by then.)
fn last_clause(text: &str, from: usize) -> Option<usize> {
    let ends = |c: char| "。！？!?".contains(c);
    let mut last = None;
    let mut before = ' ';
    for (at, c) in text.char_indices() {
        if at > from && ends(before) && !ends(c) {
            last = Some(at);
        }
        // １，５００ is one number.
        if at >= from && (c == '、' || c == '，' && !before.is_numeric()) {
            last = Some(at + c.len_utf8());
        }
        before = c;
    }
    last.filter(|&end| is_spoken(&text[from..end]))
}

fn phones(speech: &Speech) -> usize {
    speech.starts.iter().filter(|(kind, _)| *kind == Kind::Phone).count()
}

/// Where the pause after the first `count` phones begins.
fn pause_after(speech: &Speech, count: usize) -> Option<usize> {
    let mut seen = 0;
    for &(kind, start) in &speech.starts {
        match kind {
            Kind::Phone if seen == count => return None,
            Kind::Phone => seen += 1,
            Kind::Pause if seen == count => return Some(start),
            _ => {}
        }
    }
    None
}

/// Where the silence after the last phone begins.
fn end_of_speech(speech: &Speech) -> usize {
    let last = speech.starts.iter().rposition(|(kind, _)| *kind == Kind::Phone);
    last.and_then(|i| speech.starts.get(i + 1)).map_or(speech.samples.len(), |(_, start)| *start)
}

fn rise(audio: &mut [f32]) {
    for (i, v) in audio.iter_mut().take(RISE).enumerate() {
        *v *= i as f32 / RISE as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clauses_end_after_their_marks() {
        let end = |text: &str, from: &str| last_clause(text, from.len()).map(|end| text[..end].to_owned());
        assert_eq!(end("今日は晴れなので、散歩に", ""), Some("今日は晴れなので、".into()));
        assert_eq!(end("今日は、晴れなので、散歩に", ""), Some("今日は、晴れなので、".into()));
        assert_eq!(end("今日は晴れなので、散歩に", "今日は晴れなので、"), None);
        assert_eq!(end("彼は「行こう。すぐ", ""), Some("彼は「行こう。".into()));
        assert_eq!(end("彼は「行こう！", ""), None);
        assert_eq!(end("彼は「行こう！？」", ""), Some("彼は「行こう！？".into()));
        assert_eq!(end("価格は１，５００円", ""), None);
        assert_eq!(end("価格は1,500円", ""), None);
        assert_eq!(end("、", ""), None);
    }

    #[test]
    fn a_pause_is_found_by_the_phones_before_it() {
        let starts =
            [Kind::Edge, Kind::Phone, Kind::Phone, Kind::Pause, Kind::Phone, Kind::Phrase, Kind::Phone];
        let starts =
            starts.into_iter().chain([Kind::Pause, Kind::Edge]).enumerate().map(|(i, k)| (k, 10 * i));
        let speech = Speech { samples: vec![0.0; 90], starts: starts.collect() };
        assert_eq!(phones(&speech), 4);
        assert_eq!([1, 2, 3, 4, 5].map(|n| pause_after(&speech, n)), [None, Some(30), None, Some(70), None]);
        assert_eq!(end_of_speech(&speech), 70);
    }
}
