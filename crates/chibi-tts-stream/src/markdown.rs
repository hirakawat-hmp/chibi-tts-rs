/// Takes Markdown's marks out of a text that comes in pieces, since LexiBit-Yomi reads `*` aloud: emphasis, code marks, the
/// marks that begin a heading, a list or a quotation, and the addresses of links.
#[derive(Default)]
pub struct Markdown {
    /// What of the current line's beginning may be a mark.
    beginning: String,
    /// Past the beginning of the line.
    inside: bool,
    /// Whether the last character was a ].
    label: bool,
    /// In the ( ) after a label, which are open this many deep.
    address: usize,
}

impl Markdown {
    /// The text of the piece that is to be spoken. What could still be a mark is kept for the next piece.
    pub fn push(&mut self, piece: &str) -> String {
        let mut out = String::new();
        for c in piece.chars() {
            if c == '\n' {
                self.beginning.clear();
                (self.inside, self.label, self.address) = (false, false, 0);
                out.push(c);
            } else if self.inside {
                self.inline(c, &mut out);
            } else if matches!(c, ' ' | '#' | '>' | '-' | '+' | '*') {
                self.beginning.push(c);
            } else {
                self.begin(&mut out);
                self.inline(c, &mut out);
            }
        }
        out
    }

    /// What was kept at the end of the text.
    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        self.begin(&mut out);
        out
    }

    /// Lets go of the line's beginning: a mark is followed by a space, and what is not, such as the - of -5, is text.
    fn begin(&mut self, out: &mut String) {
        self.inside = true;
        let beginning = std::mem::take(&mut self.beginning);
        for c in beginning.rsplit(' ').next().unwrap_or_default().chars() {
            self.inline(c, out);
        }
    }

    fn inline(&mut self, c: char, out: &mut String) {
        let label = std::mem::take(&mut self.label);
        match c {
            '(' if self.address > 0 || label => self.address += 1,
            ')' if self.address > 0 => self.address -= 1,
            _ if self.address > 0 => {}
            '*' | '`' | '[' => {}
            ']' => self.label = true,
            _ => out.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marks_go_and_text_stays_however_it_is_cut() {
        let cases = [
            ("**重要**なのは、`code`です。", "重要なのは、codeです。"),
            ("## 手順\n\n- 一つ目\n  * **二つ目**\n> 引用\n1. 番号", "手順\n\n一つ目\n二つ目\n引用\n1. 番号"),
            ("詳しくは[公式の説明](https://example.com/a_(b))を見て。", "詳しくは公式の説明を見て。"),
            ("気温は\n-5度(昨日)です。", "気温は\n-5度(昨日)です。"),
            ("---\n終わり", "\n終わり"),
        ];
        for (text, want) in cases {
            let chars: Vec<char> = text.chars().collect();
            for size in [1, 2, 3, 100] {
                let mut markdown = Markdown::default();
                let mut got: String =
                    chars.chunks(size).map(|c| markdown.push(&c.iter().collect::<String>())).collect();
                got += &markdown.finish();
                assert_eq!(got, want, "{size} at a time");
            }
        }
    }
}
