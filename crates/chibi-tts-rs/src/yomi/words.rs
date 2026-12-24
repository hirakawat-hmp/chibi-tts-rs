// Derived from chibi-runtime (Apache-2.0) and changed; see UPSTREAM.md.
//! Units and English words read as kana in place of the Latin letters, before the model reads a sentence. The rules are
//! those of chibi-yomi's text.py: a unit is read only right after a number, in its exact case; a word is four or more
//! ASCII letters, since shorter ones can change their reading with their case (IT and it); a phrase is two or more
//! words of any length joined by single spaces, read as a whole before its words; a reading is katakana and ー that
//! layer 1 reads on its own, so it does not start with ー; and a run of ASCII letters beside another Latin letter or a
//! combining mark is a piece of a longer word (the rich of Zürich), which is left to the model.
use std::collections::HashMap;

/// The first line of a dictionary file.
pub const HEADER: &str = "chibi-yomi-words 2";

/// Units written in letters, read in place of the letters right after a number (a space between them is dropped):
/// chibi-yomi's text.UNITS, the units of two or more letters that mean nothing else there and that the model misreads.
const UNITS: &[(&str, &str)] = &[
    ("ft", "フィート"),
    ("yd", "ヤード"),
    ("oz", "オンス"),
    ("lb", "ポンド"),
    ("lbs", "ポンド"),
    ("kL", "キロリットル"),
    ("ms", "ミリ秒"),
    ("sec", "秒"),
    ("min", "分"),
    ("mph", "マイル毎時"),
    ("kV", "キロボルト"),
    ("mA", "ミリアンペア"),
    ("Wh", "ワットアワー"),
    ("mAh", "ミリアンペアアワー"),
    ("mH", "ミリヘンリー"),
    ("kPa", "キロパスカル"),
    ("MPa", "メガパスカル"),
    ("GPa", "ギガパスカル"),
    ("atm", "気圧"),
    ("bar", "バール"),
    ("kB", "キロバイト"),
    ("bps", "ビーピーエス"),
    ("kbps", "キロビーピーエス"),
    ("Mbps", "メガビーピーエス"),
    ("Gbps", "ギガビーピーエス"),
    ("kJ", "キロジュール"),
    ("MJ", "メガジュール"),
    ("cal", "カロリー"),
    ("eV", "エレクトロンボルト"),
    ("keV", "キロエレクトロンボルト"),
    ("MeV", "メガエレクトロンボルト"),
    ("GeV", "ギガエレクトロンボルト"),
    ("TeV", "テラエレクトロンボルト"),
    ("Da", "ダルトン"),
    ("kDa", "キロダルトン"),
    ("lx", "ルクス"),
    ("lm", "ルーメン"),
    ("px", "ピクセル"),
    ("pt", "ポイント"),
    ("Gy", "グレイ"),
    ("mGy", "ミリグレイ"),
    ("Sv", "シーベルト"),
    ("mSv", "ミリシーベルト"),
    ("Bq", "ベクレル"),
    ("kBq", "キロベクレル"),
    ("kN", "キロニュートン"),
];

#[derive(Default)]
pub struct Words {
    /// Keyed by the word or phrase in lower case.
    readings: HashMap<String, String>,
    /// The most words a key has.
    longest: usize,
}

/// Whether `c` is a Latin letter other than an ASCII one (chibi-yomi's text.OTHER_LATIN) or a combining mark.
pub fn is_other_latin(c: char) -> bool {
    matches!(c, 'À'..='Ö' | 'Ø'..='ö' | 'ø'..='ɏ' | 'Ḁ'..='ỿ' | '\u{300}'..='\u{36f}')
}

fn is_phrase(word: &str) -> bool {
    let mut parts = word.split(' ');
    word.contains(' ') && parts.all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_alphabetic()))
}

/// -> the dictionary's key for `word`, or why the pair is not a word or phrase and its reading.
fn key(word: &str, reading: &str) -> Result<String, String> {
    let is_word = (word.len() >= 4 && word.bytes().all(|b| b.is_ascii_alphabetic())) || is_phrase(word);
    let is_reading = !reading.is_empty() && reading.chars().all(|c| matches!(c, 'ァ'..='ヺ' | 'ー'));
    if !is_word || !is_reading {
        return Err(format!(
            "not a word of four or more letters or a phrase, and its katakana: {word:?} {reading:?}"
        ));
    }
    super::layer1::moras_of(reading)
        .map_err(|e| format!("a reading layer 1 cannot read: {word:?} {reading:?} ({e})"))?;
    Ok(word.to_ascii_lowercase())
}

/// The run of letters text[start..end] read as a unit -> (where its replacement starts, the reading), or None if it is
/// not one of UNITS right after a digit (or a digit and a space) and before anything but a digit.
fn unit_at(text: &str, start: usize, end: usize) -> Option<(usize, &'static str)> {
    let reading = UNITS.iter().find(|(unit, _)| *unit == &text[start..end])?.1;
    let bytes = text.as_bytes();
    if bytes.get(end).is_some_and(u8::is_ascii_digit) {
        return None;
    }
    if start >= 1 && bytes[start - 1].is_ascii_digit() {
        return Some((start, reading));
    }
    if start >= 2 && bytes[start - 1] == b' ' && bytes[start - 2].is_ascii_digit() {
        return Some((start - 1, reading));
    }
    None
}

impl Words {
    fn set(&mut self, readings: HashMap<String, String>) {
        self.longest = readings.keys().map(|k| k.split(' ').count()).max().unwrap_or(1);
        self.readings = readings;
    }

    /// Replaces the words with those of a dictionary file (the line chibi-yomi-words 2, then a word or phrase, a tab
    /// and its kana a line) and returns how many there are. A file that is not one leaves the words as they were.
    pub fn load(&mut self, tsv: &str) -> Result<usize, String> {
        let mut lines = tsv.lines();
        if lines.next() != Some(HEADER) {
            return Err(format!("the dictionary does not start with the line {HEADER}"));
        }
        let mut readings = HashMap::new();
        for (number, line) in (2..).zip(lines) {
            let (word, reading) =
                line.split_once('\t').filter(|(_, reading)| !reading.contains('\t')).ok_or_else(|| {
                    format!("line {number} of the dictionary is not a word, a tab and its reading")
                })?;
            let key = key(word, reading).map_err(|e| format!("line {number} of the dictionary is {e}"))?;
            readings.insert(key, reading.to_owned());
        }
        self.set(readings);
        Ok(self.readings.len())
    }

    /// Adds a word or phrase, or replaces its reading.
    pub fn add(&mut self, word: &str, reading: &str) -> Result<(), String> {
        let mut readings = std::mem::take(&mut self.readings);
        let key = key(word, reading);
        if let Ok(key) = &key {
            readings.insert(key.clone(), reading.to_owned());
        }
        self.set(readings);
        key.map(|_| ())
    }

    /// The longest phrase or word that starts at runs[0] -> (how many runs it takes, its reading). The runs of a phrase
    /// must be joined by spaces alone.
    fn in_dictionary(&self, text: &str, runs: &[(usize, usize)]) -> Option<(usize, &str)> {
        for n in (1..=self.longest.min(runs.len())).rev() {
            if runs[..n].windows(2).any(|w| !text[w[0].1..w[1].0].bytes().all(|b| b == b' ')) {
                continue;
            }
            let key =
                runs[..n].iter().map(|&(s, e)| text[s..e].to_ascii_lowercase()).collect::<Vec<_>>().join(" ");
            if let Some(reading) = self.readings.get(&key) {
                return Some((n, reading));
            }
        }
        None
    }

    /// `text` with each run of ASCII letters that is a unit after a number read as one, and each that the dictionary
    /// has replaced by its kana, in any case: a phrase before a word, the longest first. Only whole runs are replaced,
    /// and a run of Latin letters with any that are not ASCII (Zürich) is left to the model.
    pub fn substitute(&self, text: &str) -> String {
        let mut runs = Vec::new();
        // Where the current run of Latin letters began, and whether its letters are all ASCII.
        let mut run: Option<(usize, bool)> = None;
        for (at, c) in text.char_indices().chain([(text.len(), ' ')]) {
            if c.is_ascii_alphabetic() || is_other_latin(c) {
                let (start, ascii) = run.unwrap_or((at, true));
                run = Some((start, ascii && c.is_ascii()));
            } else if let Some((start, true)) = run.take() {
                runs.push((start, at));
            }
        }
        let mut out = String::with_capacity(text.len());
        let (mut pos, mut i) = (0, 0);
        while i < runs.len() {
            let (start, end) = runs[i];
            if let Some((from, reading)) = unit_at(text, start, end) {
                out.push_str(&text[pos..from]);
                out.push_str(reading);
                pos = end;
                i += 1;
            } else if let Some((n, reading)) = self.in_dictionary(text, &runs[i..]) {
                out.push_str(&text[pos..start]);
                out.push_str(reading);
                pos = runs[i + n - 1].1;
                i += n;
            } else {
                i += 1;
            }
        }
        out.push_str(&text[pos..]);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_line_after_the_header_is_a_word_or_phrase() {
        let mut words = Words::default();
        assert_eq!(
            words.load("chibi-yomi-words 2\nword\tワード\nwords\tワーズ\nthank you\tサンキュー\n"),
            Ok(3)
        );
        assert_eq!(words.substitute("Wordとwordsを開く"), "ワードとワーズを開く");
    }

    #[test]
    fn a_file_that_is_not_a_dictionary_keeps_the_words() {
        let mut words = Words::default();
        words.load("chibi-yomi-words 2\nword\tワード\n").unwrap();
        for bad in [
            "word\tワード\n",
            "chibi-yomi-words 1\nword\tワード\n",
            "chibi-yomi-words 2\nwork\n",
            "chibi-yomi-words 2\nwork\tワーク\tx\n",
            "chibi-yomi-words 2\nwork\tわーく\n",
            "chibi-yomi-words 2\nIT\tアイティー\n",
            "chibi-yomi-words 2\nmail\tーメール\n",
            "chibi-yomi-words 2\nthank  you\tサンキュー\n",
        ] {
            assert!(words.load(bad).is_err(), "{bad:?}");
        }
        assert_eq!(words.substitute("word"), "ワード");
    }

    #[test]
    fn only_whole_runs_of_letters_are_replaced() {
        let mut words = Words::default();
        words.add("word", "ワード").unwrap();
        assert_eq!(words.substitute("keyword、word2、WORD"), "keyword、ワード2、ワード");
        assert!(words.add("it", "イット").is_err());
        assert_eq!(words.substitute("word"), "ワード");
    }

    #[test]
    fn ascii_letters_beside_other_latin_letters_are_left_to_the_model() {
        let mut words = Words::default();
        words.load("chibi-yomi-words 2\nrich\tリッチ\npush\tプッシュ\n").unwrap();
        assert_eq!(words.substitute("Zürichのrich"), "Zürichのリッチ");
        assert_eq!(words.substitute("pushé push\u{301} push"), "pushé push\u{301} プッシュ");
    }

    #[test]
    fn a_phrase_is_read_as_a_whole_before_its_words() {
        let mut words = Words::default();
        words.load("chibi-yomi-words 2\nthank\tサンク\nthank you\tサンキュー\nthank you for coming\tサンキューフォーカミング\n")
            .unwrap();
        assert_eq!(words.substitute("Thank youと言った"), "サンキューと言った");
        assert_eq!(words.substitute("THANK  YOU FOR COMING!"), "サンキューフォーカミング!");
        assert_eq!(words.substitute("Thank you forと書いた"), "サンキュー forと書いた");
        assert_eq!(words.substitute("Thank, you"), "サンク, you");
    }

    #[test]
    fn a_unit_is_read_only_right_after_a_number_and_in_its_own_case() {
        let mut words = Words::default();
        assert_eq!(words.substitute("12kVと30 mphと3min"), "12キロボルトと30マイル毎時と3分");
        assert_eq!(words.substitute("kVの表記"), "kVの表記");
        assert_eq!(words.substitute("12KVと5kV2"), "12KVと5kV2");
        words.add("mins", "ミンズ").unwrap();
        assert_eq!(words.substitute("12mins"), "12ミンズ");
    }
}
