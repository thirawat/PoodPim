//! Glowing words: where other readings of the same speech disagree with the text that was
//! typed, and what they say there (docs/superpowers/specs/2026-12-04-glowing-words-design.md).
//! Text is compared in units: a Latin word, a number, a run of whitespace, or one Thai letter
//! with its marks above and below.

use std::ops::Range;

/// Thai vowel signs and tone marks written above or below the letter before them.
fn is_mark(c: char) -> bool {
    matches!(c, '\u{0E31}' | '\u{0E34}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}')
}

/// The byte ranges of the units of `s`, in order, covering all of it.
pub fn units(s: &str) -> Vec<Range<usize>> {
    let cs: Vec<(usize, char)> = s.char_indices().collect();
    let at = |k: usize| cs.get(k).map_or(s.len(), |&(i, _)| i);
    let mut out = Vec::new();
    let mut k = 0;
    while k < cs.len() {
        let c = cs[k].1;
        let mut e = k + 1;
        if c.is_ascii_alphabetic() {
            while e < cs.len() && (cs[e].1.is_ascii_alphanumeric() || "+#.-'".contains(cs[e].1)) {
                e += 1;
            }
            // "ok." is "ok" then ".", but "C++" and "node.js" stay whole.
            while e > k + 1 && ".-'".contains(cs[e - 1].1) {
                e -= 1;
            }
        } else if c.is_ascii_digit() {
            while e < cs.len()
                && (cs[e].1.is_ascii_digit() || (",.".contains(cs[e].1) && cs.get(e + 1).is_some_and(|d| d.1.is_ascii_digit())))
            {
                e += 1;
            }
        } else if c.is_whitespace() {
            while e < cs.len() && cs[e].1.is_whitespace() {
                e += 1;
            }
        } else {
            while e < cs.len() && is_mark(cs[e].1) {
                e += 1;
            }
        }
        out.push(at(k)..at(e));
        k = e;
    }
    out
}

/// How `b` lines up with `a`, unit by unit (Levenshtein over units, ties as in asr-eval's
/// magi.py: same/substitute, then delete, then insert).
#[cfg_attr(not(test), allow(dead_code))]
struct Alignment {
    /// For each unit of `a`: the unit of `b` aligned to it, or None if `b` drops it.
    sub: Vec<Option<Range<usize>>>,
    /// For each gap before unit i of `a` (and after the last, at `a`'s length): what `b`
    /// inserts there, as one byte range of `b`.
    gap: Vec<Option<Range<usize>>>,
}

#[cfg_attr(not(test), allow(dead_code))]
fn align(a: &str, au: &[Range<usize>], b: &str, bu: &[Range<usize>]) -> Alignment {
    let (n, m) = (au.len(), bu.len());
    let same = |i: usize, j: usize| a[au[i].clone()] == b[bu[j].clone()];
    let mut d = vec![vec![0u32; m + 1]; n + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i as u32;
    }
    for (j, cell) in d[0].iter_mut().enumerate() {
        *cell = j as u32;
    }
    for i in 1..=n {
        for j in 1..=m {
            d[i][j] = (d[i - 1][j] + 1).min(d[i][j - 1] + 1).min(d[i - 1][j - 1] + u32::from(!same(i - 1, j - 1)));
        }
    }
    let mut sub = vec![None; n];
    let mut gap: Vec<Option<Range<usize>>> = vec![None; n + 1];
    let (mut i, mut j) = (n, m);
    while i > 0 || j > 0 {
        if i > 0 && j > 0 && d[i][j] == d[i - 1][j - 1] + u32::from(!same(i - 1, j - 1)) {
            sub[i - 1] = Some(bu[j - 1].clone());
            i -= 1;
            j -= 1;
        } else if i > 0 && d[i][j] == d[i - 1][j] + 1 {
            i -= 1; // b drops a's unit i
        } else {
            let r = bu[j - 1].clone();
            gap[i] = Some(match gap[i].take() {
                Some(g) => r.start..g.end,
                None => r,
            });
            j -= 1;
        }
    }
    Alignment { sub, gap }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts<'a>(s: &'a str, u: &[Range<usize>]) -> Vec<&'a str> {
        u.iter().map(|r| &s[r.clone()]).collect()
    }

    #[test]
    fn units_keep_thai_marks_with_their_letter() {
        let s = "ที่นี่ deploy 1,500 ครับ";
        assert_eq!(texts(s, &units(s)), ["ที่", "นี่", " ", "deploy", " ", "1,500", " ", "ค", "รั", "บ"]);
    }

    #[test]
    fn units_end_a_latin_word_before_trailing_punctuation() {
        let s = "node.js, C++ ok.";
        assert_eq!(texts(s, &units(s)), ["node.js", ",", " ", "C++", " ", "ok", "."]);
    }

    #[test]
    fn units_of_empty_text() {
        assert!(units("").is_empty());
    }

    #[test]
    fn align_accounts_for_every_unit_of_the_other_text() {
        let (a, b) = ("ลอง deploy ก่อน", "ลอง ดีพลอย ก่อนนะ");
        let (au, bu) = (units(a), units(b));
        let al = align(a, &au, b, &bu);
        // Read in order (gap 0, unit 0, gap 1, ..., gap n), the aligned pieces of b are b.
        let mut rebuilt = String::new();
        for i in 0..=au.len() {
            if let Some(g) = &al.gap[i] {
                rebuilt.push_str(&b[g.clone()]);
            }
            if let Some(Some(s)) = al.sub.get(i) {
                rebuilt.push_str(&b[s.clone()]);
            }
        }
        assert_eq!(rebuilt, b);
        // The unchanged start lines up with itself.
        let sub: Vec<Option<&str>> = al.sub.iter().map(|r| r.clone().map(|r| &b[r])).collect();
        assert_eq!(sub[..4], [Some("ล"), Some("อ"), Some("ง"), Some(" ")]);
    }

    #[test]
    fn align_equal_texts_has_no_gaps() {
        let a = "สวัสดี world";
        let u = units(a);
        let al = align(a, &u, a, &u);
        assert!(al.gap.iter().all(Option::is_none));
        assert!(al.sub.iter().zip(&u).all(|(s, r)| s.as_ref() == Some(r)));
    }
}
