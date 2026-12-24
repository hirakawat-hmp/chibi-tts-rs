// Derived from chibi-runtime (Apache-2.0) and changed; see UPSTREAM.md.
//! Text to sentences, and layer 1 of a sentence (chibi-yomi's phonemes and pitch) to what the voice model reads. The rules
//! are those of chibi-runtime's js/frontend.js.
use std::collections::HashMap;

use unicode_normalization::UnicodeNormalization;

use crate::Utterance;
use crate::yomi::layer1::Layer1;

const ENDS: &str = "。．！？!?…";
const COMMAS: &str = "、，,；;：:";
const OPENING: &str = "「『（(【〈《“‘";
const CLOSING: &str = "」』）)】〉》\"'”’";

/// JavaScript's \s: Unicode's white space and the byte order mark, without the next-line control.
fn is_space(c: char) -> bool {
    (c.is_whitespace() && c != '\u{85}') || c == '\u{feff}'
}

fn is_spoken(text: &str) -> bool {
    text.chars().any(char::is_alphanumeric)
}

pub fn normalized(text: &str) -> String {
    text.nfkc().collect::<String>().trim_matches(is_space).to_owned()
}

/// Sentences end after 。！？ (or ． ! ? …) outside brackets, together with the closing brackets and marks right after
/// them; line breaks end one too.
pub fn sentences(text: &str) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    for line in text.split(['\r', '\n']) {
        let words: Vec<&str> = line.split(is_space).filter(|w| !w.is_empty()).collect();
        let chars: Vec<char> = words.join(" ").chars().collect();
        let (mut current, mut depth, mut ended) = (String::new(), 0, false);
        for (i, &c) in chars.iter().enumerate() {
            if ended && (CLOSING.contains(c) || ENDS.contains(c)) {
                // 行こう！」 keeps its bracket, ！？ stays together
                parts.last_mut().unwrap().push(c);
                continue;
            }
            ended = false;
            current.push(c);
            if OPENING.contains(c) {
                depth += 1;
            } else if CLOSING.contains(c) && depth > 0 {
                depth -= 1;
            } else if ENDS.contains(c) && depth == 0 && !is_decimal_point(&chars, i) {
                parts.push(std::mem::take(&mut current));
                ended = true;
            }
        }
        if !current.trim_matches(is_space).is_empty() {
            parts.push(current);
        }
    }
    let mut merged: Vec<String> = Vec::new();
    for part in parts {
        match merged.last_mut() {
            Some(last) if !is_spoken(&part) => last.push_str(&part),
            _ => merged.push(part),
        }
    }
    merged.iter().filter(|p| is_spoken(p)).map(|p| p.trim_matches(is_space).to_owned()).collect()
}

/// Where the first of `sentences` ends in a text that is still coming in, or None while what comes next could belong to it.
pub fn first_end(text: &str) -> Option<usize> {
    let chars: Vec<char> = text.chars().collect();
    let (mut depth, mut ended) = (0, false);
    for (i, (at, c)) in text.char_indices().enumerate() {
        if matches!(c, '\r' | '\n') {
            return Some(at + 1);
        }
        if ended && !CLOSING.contains(c) && !ENDS.contains(c) {
            return Some(at);
        }
        if ended {
            continue;
        }
        if OPENING.contains(c) {
            depth += 1;
        } else if CLOSING.contains(c) && depth > 0 {
            depth -= 1;
        } else if ENDS.contains(c) && depth == 0 && !is_decimal_point(&chars, i) {
            ended = true;
        }
    }
    None
}

/// A full-width ． between two digits (１．５) is a decimal point, not the end of a sentence.
fn is_decimal_point(chars: &[char], i: usize) -> bool {
    let digit = |k: Option<usize>| {
        k.and_then(|k| chars.get(k)).is_some_and(|c| c.is_ascii_digit() || ('０'..='９').contains(c))
    };
    chars[i] == '．' && digit(i.checked_sub(1)) && digit(Some(i + 1))
}

/// 。 is added when the text ends without a final mark.
pub fn finished(text: &str) -> String {
    let body = text.trim_end_matches(is_space);
    let last = body.trim_end_matches(|c| CLOSING.contains(c)).chars().last();
    if body.is_empty() || last.is_some_and(|c| ENDS.contains(c) || "、，,".contains(c)) {
        return text.to_owned();
    }
    format!("{body}。")
}

/// Smaller pieces: after 、 and the like, else two halves by characters.
pub fn shorter(text: &str) -> Vec<String> {
    let pieces: Vec<String> = text.split_inclusive(|c| COMMAS.contains(c)).map(str::to_owned).collect();
    if pieces.len() > 1 {
        return pieces;
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.len() < 2 {
        return Vec::new();
    }
    let (first, second) = chars.split_at(chars.len().div_ceil(2));
    vec![first.iter().collect(), second.iter().collect()]
}

const HIGH: u8 = 2;
/// A high mora with a fall after it.
const FALL: u8 = 3;

/// The voice model's symbols.
pub struct Symbols {
    ids: HashMap<String, usize>,
    unknown: usize,
    /// Whether the model reads falls.
    falls: bool,
}

fn is_mora_end(symbol: &str) -> bool {
    matches!(symbol, "a" | "i" | "u" | "e" | "o" | "A" | "I" | "U" | "E" | "O" | "N" | "cl")
}

fn is_boundary(symbol: &str) -> bool {
    matches!(symbol, "<sp>" | "_" | "?" | "!" | "<eos>")
}

fn is_voiceless(onset: &str) -> bool {
    matches!(
        onset,
        "k" | "s" | "t" | "h" | "p" | "f" | "sh" | "ch" | "ts" | "ky" | "hy" | "py" | "fy" | "ty" | "kw"
    )
}

fn is_fricative(onset: &str) -> bool {
    matches!(onset, "s" | "sh" | "h" | "f" | "hy" | "fy")
}

impl Symbols {
    /// `symbols` in id order.
    pub fn new(symbols: &[String], pitch_values: usize) -> Result<Self, String> {
        let ids: HashMap<String, usize> = symbols.iter().enumerate().map(|(i, s)| (s.clone(), i)).collect();
        let unknown = *ids.get("<unk>").ok_or("the voice model has no symbol <unk>")?;
        Ok(Symbols { ids, unknown, falls: pitch_values == 4 })
    }

    pub fn utterance(&self, layer: &Layer1) -> Utterance {
        let ids = devoiced(layer).iter().map(|s| *self.ids.get(s).unwrap_or(&self.unknown)).collect();
        let pitch = layer
            .pitch
            .iter()
            .map(|&p| usize::from(if p == FALL && !self.falls { HIGH } else { p }))
            .collect();
        Utterance { ids, pitch }
    }
}

struct Mora<'a> {
    onset: Vec<&'a str>,
    /// Where its last symbol is.
    end: usize,
    pitch: u8,
    /// The strongest boundary after it, if any: <sp> gives way to any other.
    after: Option<&'a str>,
}

/// Rule devoice-v2: the symbols with the devoiced vowels in capitals.
fn devoiced(layer: &Layer1) -> Vec<String> {
    let mut morae: Vec<Mora> = Vec::new();
    let mut onset: Vec<&str> = Vec::new();
    for (i, s) in layer.symbols.iter().enumerate() {
        if is_boundary(s) {
            if let Some(last) = morae.last_mut().filter(|m| m.after.is_none_or(|a| a == "<sp>")) {
                last.after = Some(s);
            }
        } else if is_mora_end(s) {
            morae.push(Mora {
                onset: std::mem::take(&mut onset),
                end: i,
                pitch: layer.pitch[i],
                after: None,
            });
        } else if s != "<bos>" {
            onset.push(s);
        }
    }
    let vowel = |m: &Mora| layer.symbols[m.end].as_str();
    let is_final = |m: &Mora| m.after.is_some_and(|a| a != "<sp>");
    let candidate =
        |m: &Mora| matches!(vowel(m), "i" | "u") && m.onset.last().is_some_and(|onset| is_voiceless(onset));
    let can_go = |k: usize| {
        let m = &morae[k];
        match morae.get(k + 1) {
            Some(next) if !is_final(m) => {
                m.pitch != FALL && vowel(next) != "cl" && next.onset.first().is_some_and(|o| is_voiceless(o))
            }
            _ => m.onset.last() == Some(&"s") && vowel(m) == "u",
        }
    };
    let mut out = layer.symbols.clone();
    let mut k = 0;
    let mut previous = false;
    while k < morae.len() {
        if previous || !candidate(&morae[k]) || !can_go(k) {
            previous = false;
            k += 1;
            continue;
        }
        // Of two devoiceable morae in a row, the second goes where it starts with a fricative.
        let second = morae.get(k + 1).is_some_and(|next| {
            !is_final(&morae[k]) && is_fricative(next.onset[0]) && candidate(next) && can_go(k + 1)
        });
        if second {
            k += 1;
        }
        out[morae[k].end].make_ascii_uppercase();
        previous = true;
        k += 1;
    }
    out
}

/// What chibi-runtime 0.4.0 gives, in tests/fixtures/upstream.json.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::yomi::layer1::layer1;
    use serde_json::Value;

    fn upstream() -> Value {
        serde_json::from_str(include_str!("../tests/fixtures/upstream.json")).unwrap()
    }

    fn strings(v: &Value) -> Vec<String> {
        v.as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_owned()).collect()
    }

    fn numbers(v: &Value) -> Vec<usize> {
        v.as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect()
    }

    #[test]
    fn texts_split_as_upstream_splits_them() {
        for case in upstream()["sentences"].as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            assert_eq!(sentences(&finished(text)), strings(&case["sentences"]), "{text:?}");
        }
        for case in upstream()["shorter"].as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            assert_eq!(shorter(text), strings(&case["parts"]), "{text:?}");
        }
    }

    #[test]
    fn a_text_coming_in_splits_alike() {
        let mut texts: Vec<String> = upstream()["sentences"]
            .as_array()
            .unwrap()
            .iter()
            .map(|case| case["text"].as_str().unwrap().to_owned())
            .collect();
        texts.push(
            "彼は「行こう。すぐに。」と言った。本当！？　はい。１．５倍です。\n- 一つ目\r\n- 二つ目".into(),
        );
        for text in texts {
            let (mut from, mut got) = (0, Vec::new());
            while let Some(end) = first_end(&text[from..]) {
                // Nothing short of the next character settles it, but for a line break.
                let before = text[from..from + end].char_indices().last().unwrap().0;
                assert_eq!(first_end(&text[from..from + before]), None, "{text:?}");
                got.extend(sentences(&text[from..from + end]));
                from += end;
            }
            got.extend(sentences(&text[from..]));
            // Marks alone join the sentence before them only where the whole text is known.
            let plain = |all: Vec<String>| -> Vec<String> {
                all.iter().map(|s| s.trim_end_matches(|c: char| !c.is_alphanumeric()).to_owned()).collect()
            };
            assert_eq!(plain(got), plain(sentences(&text)), "{text:?}");
        }
    }

    #[test]
    fn readings_become_the_ids_upstream_makes_of_them() {
        let upstream = upstream();
        let symbols = Symbols::new(&strings(&upstream["symbols"][0]), 4).unwrap();
        for case in upstream["layers"].as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            let long: Vec<bool> =
                case["long"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect();
            let layer = layer1(text, case["tokens"].as_str().unwrap(), &long).unwrap();
            assert_eq!(layer.symbols, strings(&case["symbols"]), "{text}");
            let want = Utterance { ids: numbers(&case["ids"]), pitch: numbers(&case["stress"]) };
            assert_eq!(symbols.utterance(&layer), want, "{text}");
        }
    }
}
