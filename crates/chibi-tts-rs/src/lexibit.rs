// Derived from LexiBit-Yomi's bridge.mjs (Apache-2.0) and changed; see UPSTREAM.md.
//! LexiBit-Yomi's readings as chibi-tts takes them. Its inference is published as a wasm module alone, which `native`
//! runs here and the browser runs on the web; both give the same JSON for a sentence.
use serde::Deserialize;

use crate::yomi::layer1::{Layer1, layer1};

#[derive(Deserialize)]
struct Output {
    text: String,
    phrases: Vec<Phrase>,
    tokens: Vec<Token>,
}

/// Its places are characters of the text.
#[derive(Deserialize)]
struct Phrase {
    start: usize,
    end: usize,
    moras: Vec<String>,
    accent: usize,
}

#[derive(Deserialize)]
struct Token {
    start: usize,
    end: usize,
    surface: String,
    reading: String,
    #[serde(default)]
    kind: String,
}

const PAUSES: &str = "\r\n、。！？!?,;:…—―「」『』（）()[]【】";
const SMALL: &str = "ァィゥェォャュョヮ";
const O_ROW: &str = "オコゴソゾトドノホボポモヨロヲ";
const E_ROW: &str = "エケゲセゼテデネヘベペメレヱ";
/// Morae of two kana with the vowel o, and with e.
const O_PAIRS: &str = "キョギョショジョチョニョヒョビョピョミョリョフォウォヴォツォクォグォテョデョフョ";
const E_PAIRS: &str = "シェジェチェフェウェヴェツェイェクェグェキェギェニェヒェビェピェミェリェ";

/// Verbs whose last う is a syllable of its own.
const VERBS: &[&str] = &[
    "思う",
    "問う",
    "追う",
    "沿う",
    "襲う",
    "覆う",
    "装う",
    "纏う",
    "呪う",
    "揃う",
    "潤う",
    "誘う",
    "迷う",
    "通う",
    "漂う",
    "憩う",
    "集う",
    "繕う",
    "負う",
    "請う",
    "乞う",
    "添う",
    "酔う",
    "雇う",
    "背負う",
    "おもう",
    "まよう",
    "かよう",
    "さそう",
    "そろう",
    "のろう",
    "おそう",
    "よそう",
    "まとう",
    "うるおう",
    "ただよう",
    "つどう",
    "つくろう",
    "やとう",
    "せおう",
];
const VERB_STEMS: &str = "思問追沿襲覆装纏呪揃潤誘迷通漂憩集繕負請乞添酔雇";
/// Compounds with o and u, or e and i, on the two sides of a seam.
const SPLIT_OU: &[&str] =
    &["子牛", "小牛", "子馬", "小馬", "小売り", "小売", "小唄", "小歌", "小宇宙", "小腕"];
const SPLIT_EI: &[&str] = &[
    "毛糸",
    "手入れ",
    "手痛い",
    "手一杯",
    "出入り口",
    "出入口",
    "寝息",
    "寝入り",
    "目一杯",
    "絵入り",
    "根入れ",
    "けいと",
    "ていれ",
    "ていたい",
    "ていっぱい",
    "でいりぐち",
    "でいり",
    "ねいき",
    "ねいり",
    "めいっぱい",
];

/// Whether `mora` is one kana of `row` or two of `pairs`.
fn is_of(mora: &str, row: &str, pairs: &str) -> bool {
    match mora.chars().count() {
        1 => row.contains(mora),
        2 => pairs.as_bytes().chunks_exact(6).any(|pair| pair == mora.as_bytes()),
        _ => false,
    }
}

fn moras_of(kana: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    // Whether a small kana may join the last mora.
    let mut open = false;
    for c in kana.chars() {
        if SMALL.contains(c) && open {
            out.last_mut().unwrap().push(c);
            open = false;
        } else {
            out.push(c.to_string());
            open = !SMALL.contains(c) && !matches!(c, 'ン' | 'ッ' | 'ー');
        }
    }
    out
}

fn is_hiragana(text: &str) -> bool {
    !text.is_empty() && text.chars().all(|c| matches!(c, 'ぁ'..='ゖ'))
}

/// Whether each mora of the tokens is the second half of a long vowel, such as the ウ of ショウ.
fn longs(out: &Output) -> Vec<bool> {
    let mut longs = Vec::new();
    let mut before: Option<(&Token, String)> = None;
    for token in &out.tokens {
        let moras = moras_of(&token.reading);
        let Some(last) = moras.last() else {
            before = None;
            continue;
        };
        let surface = token.surface.as_str();
        let has = |list: &[&str]| list.iter().any(|w| surface.contains(w));
        let foreign = !surface.is_empty() && surface.chars().all(|c| matches!(c, '゠'..='ヿ' | ' '..='~'));
        let verb = VERBS.iter().any(|v| surface.ends_with(v));
        for (i, mora) in moras.iter().enumerate() {
            longs.push(if i == 0 {
                // An う of its own, as in でしょ + う, or a word in hiragana cut before one.
                mora == "ウ"
                    && before.as_ref().is_some_and(|(t, last)| {
                        let joined = t.end == token.start && !out.phrases.iter().any(|p| p.end == t.end);
                        let cut = surface.starts_with('う')
                            && is_hiragana(surface)
                            && is_hiragana(&t.surface)
                            && !["を", "の", "と", "も"].contains(&t.surface.as_str());
                        joined
                            && is_of(last, O_ROW, O_PAIRS)
                            && (surface == "う" || cut)
                            && !t.surface.ends_with(|c| VERB_STEMS.contains(c))
                    })
            } else if foreign {
                false
            } else if mora == "ウ" && is_of(&moras[i - 1], O_ROW, O_PAIRS) {
                !(has(SPLIT_OU) || i + 1 == moras.len() && verb)
            } else {
                mora == "イ" && is_of(&moras[i - 1], E_ROW, E_PAIRS) && !has(SPLIT_EI)
            });
        }
        before = Some((token, last.clone()));
    }
    longs
}

/// Layer 1 of what LexiBit-Yomi gives for a sentence, or None where nothing is pronounced.
pub fn layer_of(json: &str) -> Result<Option<Layer1>, String> {
    let out: Output = serde_json::from_str(json).map_err(|e| format!("not LexiBit-Yomi's output: {e}"))?;
    let chars: Vec<char> = out.text.chars().collect();
    let mut pause: Vec<bool> = chars.iter().map(|c| PAUSES.contains(*c)).collect();
    let is_word = |at: usize| chars.get(at).is_some_and(char::is_ascii_alphanumeric);
    for t in out.tokens.iter().filter(|t| t.kind == "pause") {
        let space = !t.surface.is_empty() && t.surface.chars().all(|c| matches!(c, ' ' | '\t' | '\u{3000}'));
        // The dot of Next.js or example.com
        let inside = t.surface == "." && t.start > 0 && is_word(t.start - 1) && is_word(t.end);
        if !space && !inside {
            pause.iter_mut().take(t.end).skip(t.start).for_each(|p| *p = true);
        }
    }
    let paused = |from: usize, to: usize| (from..to).any(|at| pause.get(at) == Some(&true));
    let (mut marked, mut count) = (String::new(), 0);
    for (i, phrase) in out.phrases.iter().enumerate() {
        let kana = |m: &String| m.chars().filter(|c| matches!(c, 'ァ'..='ヺ' | 'ー')).collect::<String>();
        let moras: Vec<String> = phrase.moras.iter().map(kana).filter(|m| !m.is_empty()).collect();
        if moras.is_empty() {
            continue;
        }
        if !marked.is_empty() {
            marked.push(if paused(out.phrases[i - 1].end, phrase.start) { '_' } else { '/' });
        }
        let n = moras.len();
        // A fall after the last mora has no mora to fall onto before a pause.
        let last = out.phrases.get(i + 1).is_none_or(|next| paused(phrase.end, next.start));
        let accent = if phrase.accent >= n && n > 1 && last { 0 } else { phrase.accent.min(n) };
        for (j, mora) in moras.iter().enumerate() {
            marked.push_str(mora);
            if j + 1 == accent {
                marked.push('\'');
            }
        }
        count += n;
    }
    if marked.is_empty() {
        return Ok(None);
    }
    let longs = longs(&out);
    // A reading that is no Japanese, such as a ー alone, is skipped, as chibi-yomi's are.
    Ok(layer1(&out.text, &marked, if longs.len() == count { &longs } else { &[] }).ok())
}

/// The module under wasmtime, compiled to machine code when this crate was built.
#[cfg(all(feature = "lexibit", not(target_arch = "wasm32")))]
pub mod native {
    use std::sync::Mutex;

    use wasmtime::{Engine, Instance, Memory, Module, Store, TypedFunc};

    static CODE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/lexibit.cwasm"));

    pub struct Reader(Mutex<Running>);

    struct Running {
        store: Store<()>,
        memory: Memory,
        reserve: TypedFunc<u32, u32>,
        read: TypedFunc<(), u32>,
        result: (TypedFunc<(), u32>, TypedFunc<(), u32>),
    }

    impl Running {
        /// Copies the parts, one after another, to where the module reads its input.
        fn give(&mut self, parts: &[&[u8]]) -> wasmtime::Result<()> {
            let size: usize = parts.iter().map(|p| p.len()).sum();
            let mut at = self.reserve.call(&mut self.store, u32::try_from(size)?)? as usize;
            for part in parts {
                self.memory.write(&mut self.store, at, part)?;
                at += part.len();
            }
            Ok(())
        }

        /// The module's result, which is its error where `status` is not 0.
        fn result(&mut self, status: u32) -> wasmtime::Result<String> {
            let at = self.result.0.call(&mut self.store, ())? as usize;
            let mut out = vec![0; self.result.1.call(&mut self.store, ())? as usize];
            self.memory.read(&self.store, at, &mut out)?;
            let out = String::from_utf8(out)?;
            if status == 0 { Ok(out) } else { Err(wasmtime::Error::msg(out)) }
        }
    }

    impl Reader {
        pub fn new(model: &[u8], dictionary: &[u8]) -> Result<Reader, String> {
            start(model, dictionary).map(|r| Reader(Mutex::new(r))).map_err(|e| format!("LexiBit-Yomi: {e}"))
        }

        /// The JSON for a sentence in NFKC.
        pub fn read(&self, sentence: &str) -> Result<String, String> {
            let mut running = self.0.lock().map_err(|_| "LexiBit-Yomi stopped")?;
            let mut read = || {
                running.give(&[sentence.as_bytes()])?;
                let read = running.read.clone();
                let status = read.call(&mut running.store, ())?;
                running.result(status)
            };
            read().map_err(|e| format!("LexiBit-Yomi: {e}"))
        }
    }

    fn start(model: &[u8], dictionary: &[u8]) -> wasmtime::Result<Running> {
        let engine = Engine::default();
        // SAFETY: the bytes are what build.rs compiled with this same version of wasmtime.
        let module = unsafe { Module::deserialize(&engine, CODE)? };
        let mut store = Store::new(&engine, ());
        let i = Instance::new(&mut store, &module, &[])?;
        let mut running = Running {
            memory: i.get_memory(&mut store, "memory").ok_or(wasmtime::Error::msg("no memory"))?,
            reserve: i.get_typed_func(&mut store, "reserve")?,
            read: i.get_typed_func(&mut store, "read")?,
            result: (
                i.get_typed_func(&mut store, "result_ptr")?,
                i.get_typed_func(&mut store, "result_len")?,
            ),
            store,
        };
        running.give(&[dictionary, model])?;
        let load = i.get_typed_func::<u32, u32>(&mut running.store, "load")?;
        let status = load.call(&mut running.store, u32::try_from(dictionary.len())?)?;
        running.result(status)?;
        Ok(running)
    }
}
