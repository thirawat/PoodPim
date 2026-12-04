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
struct Alignment {
    /// For each unit of `a`: the unit of `b` aligned to it, or None if `b` drops it.
    sub: Vec<Option<Range<usize>>>,
    /// For each gap before unit i of `a` (and after the last, at `a`'s length): what `b`
    /// inserts there, as one byte range of `b`.
    gap: Vec<Option<Range<usize>>>,
}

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

/// Other readings a flag offers at most.
pub const MAX_OPTIONS: usize = 3;
/// Units of context around a flag: to find it again (`place`) and to show it (`snippets`).
const CONTEXT: usize = 6;

/// A stretch of text that other readings disagree on.
#[derive(Clone, Debug, PartialEq)]
pub struct Flag {
    /// Byte range in the text the flag belongs to.
    pub range: Range<usize>,
    /// What other readings say there, best reading first: distinct, never empty or equal to
    /// the text there.
    pub options: Vec<String>,
}

/// Where `alternatives` disagree with `text`, merged into stretches, with what they say there.
pub fn flags(text: &str, alternatives: &[String]) -> Vec<Flag> {
    let tu = units(text);
    let n = tu.len();
    let aligned: Vec<(&str, Alignment)> = alternatives
        .iter()
        .filter(|a| a.as_str() != text)
        .map(|a| {
            let au = units(a);
            (a.as_str(), align(text, &tu, a, &au))
        })
        .collect();
    if n == 0 || aligned.is_empty() {
        return Vec::new();
    }
    let space = |i: usize| text[tu[i].clone()].trim().is_empty();
    // A unit is unsure if a reading has something else there, or inserts next to it: an
    // insertion belongs to the unit after it, or to the one before if that one is a space
    // or the text ends there.
    let mut unsure = vec![false; n];
    for (alt, al) in &aligned {
        for i in 0..n {
            if al.sub[i].as_ref().is_none_or(|r| !alt[r.clone()].eq_ignore_ascii_case(&text[tu[i].clone()])) {
                unsure[i] = true;
            }
            if al.gap[i].is_some() {
                unsure[if i > 0 && space(i) { i - 1 } else { i }] = true;
            }
        }
        if al.gap[n].is_some() {
            unsure[n - 1] = true;
        }
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        if !unsure[i] {
            i += 1;
            continue;
        }
        let mut e = i;
        while e < n && unsure[e] {
            e += 1;
        }
        // Trim whitespace units at both ends: a stretch is never only a space.
        let (mut s, mut t) = (i, e);
        while s < t && space(s) {
            s += 1;
        }
        while t > s && space(t - 1) {
            t -= 1;
        }
        if s < t {
            let range = tu[s].start..tu[t - 1].end;
            let here = &text[range.clone()];
            let mut options: Vec<String> = Vec::new();
            for (alt, al) in &aligned {
                let mut pieces: Vec<Range<usize>> = Vec::new();
                for k in s..t {
                    pieces.extend(al.gap[k].clone());
                    pieces.extend(al.sub[k].clone());
                }
                // An insertion right after the stretch, before a space or at the end, is its too.
                if t == n || space(t) {
                    pieces.extend(al.gap[t].clone());
                }
                let (Some(lo), Some(hi)) = (pieces.iter().map(|r| r.start).min(), pieces.iter().map(|r| r.end).max()) else {
                    continue; // the reading drops this stretch: nothing to offer
                };
                let o = alt[lo..hi].trim();
                if !o.is_empty() && !o.eq_ignore_ascii_case(here) && !options.iter().any(|x| x.eq_ignore_ascii_case(o)) && options.len() < MAX_OPTIONS {
                    options.push(o.to_string());
                }
            }
            if !options.is_empty() {
                out.push(Flag { range, options });
            }
        }
        i = e;
    }
    out
}

/// Where `needle` is in `hay`, if it is there exactly once (overlapping copies count).
fn once(hay: &str, needle: &str) -> Option<usize> {
    let k = hay.find(needle)?;
    let next = k + hay[k..].chars().next().map_or(1, char::len_utf8);
    (!needle.is_empty() && !hay[next..].contains(needle)).then_some(k)
}

/// Flags computed on each part (its text after corrections, its flags), placed in `final_text`,
/// the transcript the parts were joined into, in order. A part found whole keeps its flags as
/// they are: found right where the part before it ended, or else found exactly once after
/// that. Otherwise each flag is looked for by its text with up to CONTEXT units on each side,
/// and kept only if that is found exactly once after the previous part. A flag whose text
/// changed is dropped: none is better than one in the wrong place.
pub fn place(final_text: &str, parts: &[(String, Vec<Flag>)]) -> Vec<Flag> {
    let mut out = Vec::new();
    // Nothing of the parts still to place is before `from`; `at_end`: the part before ended
    // exactly there (every part so far was found whole), so the next one starts there too,
    // after the space join_parts may put between them.
    let mut from = 0;
    let mut at_end = true;
    for (part, part_flags) in parts {
        let start = if at_end && from > 0 && final_text[from..].starts_with(' ') { from + 1 } else { from };
        let found = if at_end && final_text[start..].starts_with(part.as_str()) {
            Some(start)
        } else {
            once(&final_text[from..], part).map(|p| p + from)
        };
        if let Some(p) = found {
            out.extend(part_flags.iter().map(|f| Flag { range: f.range.start + p..f.range.end + p, options: f.options.clone() }));
            from = p + part.len();
            at_end = true;
            continue;
        }
        // The part starts at `start` if the one before ended at `from`: what it has in common
        // with the text there is its own, and the next part comes after that.
        let own_end = if at_end {
            start + part.chars().zip(final_text[start..].chars()).take_while(|(a, b)| a == b).map(|(a, _)| a.len_utf8()).sum::<usize>()
        } else {
            from
        };
        at_end = false;
        let u = units(part);
        // Each flag is looked for from where the part may start (a flag's left context can
        // reach into the flag before it); placed flags stay in order and don't overlap.
        let mut end = from;
        for f in part_flags {
            let first = u.iter().position(|r| r.start == f.range.start).unwrap_or(0);
            let last = u.iter().position(|r| r.end == f.range.end).unwrap_or(u.len().saturating_sub(1));
            let lo = u[first.saturating_sub(CONTEXT)].start;
            let hi = u[(last + CONTEXT).min(u.len() - 1)].end;
            let needle = &part[lo..hi];
            if let Some(k) = once(&final_text[from..], needle).map(|k| k + from) {
                let at = k + (f.range.start - lo);
                if at >= end {
                    out.push(Flag { range: at..at + f.range.len(), options: f.options.clone() });
                    end = at + f.range.len();
                }
            }
        }
        from = end.max(own_end);
    }
    out
}

/// A flagged word with a little text around it, for the pill.
#[derive(Clone, Debug, PartialEq)]
pub struct Snippet {
    pub before: String,
    pub word: String,
    pub after: String,
}

/// The first `max` flags of `text` with up to CONTEXT units on each side, "…" where cut.
pub fn snippets(text: &str, flags: &[Flag], max: usize) -> Vec<Snippet> {
    let u = units(text);
    flags
        .iter()
        .take(max)
        .filter_map(|f| {
            let first = u.iter().position(|r| r.start == f.range.start)?;
            let last = u.iter().position(|r| r.end == f.range.end)?;
            let lo = first.saturating_sub(CONTEXT);
            let hi = (last + CONTEXT).min(u.len() - 1);
            let before = format!("{}{}", if lo > 0 { "…" } else { "" }, &text[u[lo].start..f.range.start]);
            let after = format!("{}{}", &text[f.range.end..u[hi].end], if hi + 1 < u.len() { "…" } else { "" });
            Some(Snippet { before, word: text[f.range.clone()].to_string(), after })
        })
        .collect()
}

/// `text` with the flagged stretch replaced by `option`.
pub fn apply(text: &str, flag: &Flag, option: &str) -> String {
    format!("{}{}{}", &text[..flag.range.start], option, &text[flag.range.end..])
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
    fn flags_ignore_ascii_case_differences() {
        assert!(flags("ใช้ Ironman ได้", &["ใช้ ironman ได้".to_string()]).is_empty());
        let f = flags("ใช้ X ได้", &["ใช้ Docker ได้".to_string(), "ใช้ docker ได้".to_string()]);
        assert_eq!(f.len(), 1);
        assert_eq!(&"ใช้ X ได้"[f[0].range.clone()], "X");
        assert_eq!(f[0].options, ["Docker"]);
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

    fn alts(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn equal_readings_flag_nothing() {
        assert!(flags("ลองดูก่อน", &alts(&["ลองดูก่อน", "ลองดูก่อน"])).is_empty());
        assert!(flags("ลองดูก่อน", &[]).is_empty());
    }

    #[test]
    fn a_different_word_is_flagged_with_the_other_reading() {
        let text = "ลอง ดีพลอย ขึ้น prod";
        let f = flags(text, &alts(&["ลอง deploy ขึ้น prod", "ลอง ดีพลอย ขึ้น prod"]));
        assert_eq!(f.len(), 1);
        assert_eq!(&text[f[0].range.clone()], "ดีพลอย");
        assert_eq!(f[0].options, ["deploy"]);
    }

    #[test]
    fn a_rewritten_word_is_one_flag() {
        let text = "เขียนโค้ด";
        let f = flags(text, &alts(&["เขียน code"]));
        assert_eq!(f.len(), 1);
        assert_eq!(&text[f[0].range.clone()], "โค้ด");
        assert_eq!(f[0].options, ["code"]);
    }

    #[test]
    fn options_are_distinct_not_empty_and_at_most_three() {
        let text = "ใช้ ก ได้";
        let f = flags(text, &alts(&["ใช้ ข ได้", "ใช้ ข ได้", "ใช้ ค ได้", "ใช้ ง ได้", "ใช้ จ ได้", "ใช้  ได้"]));
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].options, ["ข", "ค", "ง"]);
    }

    #[test]
    fn an_insertion_before_a_space_flags_the_word_before() {
        let text = "ก ข";
        let f = flags(text, &alts(&["กค ข"]));
        assert_eq!(f.len(), 1);
        assert_eq!(&text[f[0].range.clone()], "ก");
        assert_eq!(f[0].options, ["กค"]);
    }

    #[test]
    fn whitespace_alone_is_never_flagged() {
        assert!(flags("ก ข", &alts(&["ก  ข"])).is_empty());
    }

    #[test]
    fn place_finds_flags_in_the_final_text() {
        let part = "ลอง ดีพลอย ขึ้น prod";
        let f = flags(part, &alts(&["ลอง deploy ขึ้น prod"]));
        let fin = format!("สวัสดีครับ {part} เลย");
        let placed = place(&fin, &[(part.to_string(), f)]);
        assert_eq!(placed.len(), 1);
        assert_eq!(&fin[placed[0].range.clone()], "ดีพลอย");
    }

    #[test]
    fn place_drops_a_flag_whose_text_changed() {
        let part = "ราคา ห้าร้อย บาท";
        let f = flags(part, &alts(&["ราคา ห้าร้อน บาท"]));
        assert_eq!(f.len(), 1);
        // Finishing the joined text turned the number into digits: the flag can't be placed.
        assert!(place("ราคา 500 บาท", &[(part.to_string(), f)]).is_empty());
    }

    /// A flag on all of `part`, with one other reading.
    fn whole(part: &str, option: &str) -> Vec<Flag> {
        vec![Flag { range: 0..part.len(), options: vec![option.to_string()] }]
    }

    #[test]
    fn place_never_puts_a_flag_on_an_earlier_copy_of_its_part() {
        // The first part changed (its number became digits); the second part's "ครับ" is the last one.
        let fin = "ครับ ผม 500 ครับ";
        let placed = place(fin, &[("ครับ ผม ห้าร้อย".to_string(), Vec::new()), ("ครับ".to_string(), whole("ครับ", "คับ"))]);
        assert!(placed.is_empty() || placed[0].range == (fin.rfind("ครับ").unwrap()..fin.len()), "{placed:?}");
    }

    #[test]
    fn place_drops_a_flag_whose_part_is_found_more_than_once() {
        // The first part changed at its start: where it ends is unknown, and "ครับ" is in it too.
        let fin = "500 ครับ ผม ครับ";
        let placed = place(fin, &[("ห้าร้อย ครับ ผม".to_string(), Vec::new()), ("ครับ".to_string(), whole("ครับ", "คับ"))]);
        assert!(placed.is_empty(), "{placed:?}");
    }

    #[test]
    fn place_keeps_a_flag_before_the_change_in_its_part() {
        let part = "ลอง ดีพลอย ขึ้น prod ห้าร้อย";
        let f = flags(part, &alts(&["ลอง deploy ขึ้น prod ห้าร้อย"]));
        let fin = "ลอง ดีพลอย ขึ้น prod 500 ครับ";
        let placed = place(fin, &[(part.to_string(), f), ("ครับ".to_string(), whole("ครับ", "คับ"))]);
        let words: Vec<&str> = placed.iter().map(|f| &fin[f.range.clone()]).collect();
        assert_eq!(words, ["ดีพลอย", "ครับ"]);
    }

    #[test]
    fn place_finds_two_flags_close_together_in_a_changed_part() {
        // "prod" is within CONTEXT units after "ดีพลอย": its left context starts inside it.
        let part = "ห้าร้อยบาท ลอง ดีพลอย ขึ้น prod เลย";
        let f = flags(part, &alts(&["ห้าร้อยบาท ลอง deploy ขึ้น product เลย"]));
        assert_eq!(f.len(), 2);
        let fin = "500 บาท ลอง ดีพลอย ขึ้น prod เลย";
        let placed = place(fin, &[(part.to_string(), f)]);
        let words: Vec<&str> = placed.iter().map(|f| &fin[f.range.clone()]).collect();
        assert_eq!(words, ["ดีพลอย", "prod"]);
    }

    #[test]
    fn place_puts_repeated_parts_in_order() {
        let fin = "ครับ ครับ";
        let placed = place(fin, &[("ครับ".to_string(), whole("ครับ", "คับ")), ("ครับ".to_string(), whole("ครับ", "คับ"))]);
        let ranges: Vec<Range<usize>> = placed.into_iter().map(|f| f.range).collect();
        assert_eq!(ranges, [0..fin.find(' ').unwrap(), fin.rfind("ครับ").unwrap()..fin.len()]);
    }

    #[test]
    fn snippets_show_context_and_cut_with_ellipsis() {
        let text = "วันนี้เราจะลอง ดีพลอย ขึ้น prod ก่อนเที่ยงนะครับ";
        let f = flags(text, &alts(&["วันนี้เราจะลอง deploy ขึ้น prod ก่อนเที่ยงนะครับ"]));
        let s = snippets(text, &f, 2);
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].word, "ดีพลอย");
        assert!(s[0].before.starts_with('…') && s[0].after.ends_with('…'));
        assert!(s[0].before.ends_with("ลอง "));
    }

    #[test]
    fn apply_replaces_the_flagged_range() {
        let text = "ลอง ดีพลอย ขึ้น prod";
        let f = flags(text, &alts(&["ลอง deploy ขึ้น prod"]));
        assert_eq!(apply(text, &f[0], "deploy"), "ลอง deploy ขึ้น prod");
    }
}
