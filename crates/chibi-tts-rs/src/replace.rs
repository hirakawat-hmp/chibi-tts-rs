//! Words that the caller has read otherwise, replaced in a sentence before it is read.
use crate::text::normalized;
use crate::yomi::words::is_other_latin;

#[derive(Default)]
pub struct Replacements(Vec<Word>);

struct Word {
    written: Vec<char>,
    /// Whether the case of its letters is ignored. With fewer than four letters it is not: IT and it.
    any_case: bool,
    read: String,
}

fn is_latin(c: char) -> bool {
    c.is_ascii_alphabetic() || is_other_latin(c)
}

/// Whether `a` and `b`, side by side, belong to one word or one number.
fn joined(a: char, b: char) -> bool {
    is_latin(a) && is_latin(b) || a.is_ascii_digit() && b.is_ascii_digit()
}

impl Replacements {
    /// Pairs of a word as it is written and what is read in its place. Words without a character are left out.
    pub fn new(words: Vec<(String, String)>) -> Replacements {
        let mut words: Vec<Word> = words
            .into_iter()
            .map(|(written, read)| {
                let written: Vec<char> = normalized(&written).chars().collect();
                let any_case = written.iter().filter(|c| c.is_ascii_alphabetic()).count() >= 4;
                Word { written, any_case, read }
            })
            .filter(|w| !w.written.is_empty())
            .collect();
        words.sort_by_key(|w| std::cmp::Reverse(w.written.len()));
        Replacements(words)
    }

    /// `text`, which is in NFKC, with the longest word that starts at each place replaced. A word in Latin letters is not
    /// found inside a longer one, nor a number inside a longer one.
    pub fn apply(&self, text: &str) -> String {
        if self.0.is_empty() {
            return text.to_owned();
        }
        let chars: Vec<char> = text.chars().collect();
        let mut out = String::with_capacity(text.len());
        let mut at = 0;
        while at < chars.len() {
            if let Some(word) = self.0.iter().find(|w| w.is_at(&chars, at)) {
                out.push_str(&word.read);
                at += word.written.len();
            } else {
                out.push(chars[at]);
                at += 1;
            }
        }
        out
    }
}

impl Word {
    fn is_at(&self, text: &[char], at: usize) -> bool {
        let end = at + self.written.len();
        let Some(found) = text.get(at..end) else { return false };
        let same = |(a, b): (&char, &char)| a == b || self.any_case && a.eq_ignore_ascii_case(b);
        found.iter().zip(&self.written).all(same)
            && !(at > 0 && joined(text[at - 1], text[at]))
            && !text.get(end).is_some_and(|&next| joined(text[end - 1], next))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply(words: &[(&str, &str)], text: &str) -> String {
        let words = words.iter().map(|(w, r)| (w.to_string(), r.to_string())).collect();
        Replacements::new(words).apply(text)
    }

    #[test]
    fn the_longest_word_is_replaced() {
        let words = [("Claude", "A"), ("Claude Code", "B"), ("平川", "C")];
        assert_eq!(apply(&words, "Claude CodeとClaudeと平川さん"), "BとAとCさん");
        assert_eq!(apply(&[], "Claude"), "Claude");
        assert_eq!(apply(&[("", "A"), (" ", "A")], "a b"), "a b");
    }

    #[test]
    fn latin_words_and_numbers_are_replaced_whole() {
        let words = [("cat", "A"), ("GPT-4", "B"), ("C++", "C")];
        assert_eq!(apply(&words, "cat、catalog、concat、cat2、猫catの"), "A、catalog、concat、A2、猫Aの");
        assert_eq!(apply(&words, "caté"), "caté");
        assert_eq!(apply(&words, "GPT-4とGPT-45、C++を"), "BとGPT-45、Cを");
    }

    #[test]
    fn the_case_is_ignored_from_four_letters_on() {
        let words = [("IT", "A"), ("karikari-runtime", "B"), ("ＡＢＣＤ", "C")];
        assert_eq!(apply(&words, "ITとit、Karikari-Runtime、abcd"), "Aとit、B、C");
    }
}
