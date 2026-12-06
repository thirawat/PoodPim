# Glowing Words Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** After dictation, the pill highlights the words the model was unsure of. Recent menu offers the other readings; picking one copies the fixed text and can save it as a correction.

**Architecture:** The recogniser returns the typed text plus 4 other readings: the best by the model alone, beam #2, beam #3, and greedy on the same encoder frames. A new pure module `glow` aligns the readings unit by unit and returns flagged byte ranges with options. The app computes flags per part after corrections. It places them in the final transcript, shows them in the pill, and lists them in the Recent menu.

**Tech Stack:** Rust 2024, ONNX Runtime (`ort`), tao/muda menus, objc2 (macOS pill), windows-rs GDI (Windows pill).

**Spec:** `docs/superpowers/specs/2026-12-04-glowing-words-design.md`. Deviation, decided while planning: readings reach the app as their own event, sent by the transcribe closure just before the pipeline's `on_part`. The spec had them passed through `on_part`. This way `Pipeline` and its other users (file jobs, CLI, tests) stay unchanged. Task 5 updates the spec to match.

**Conventions for every task:**
- **Tests:** `rtk proxy cargo test --release --lib <filter>`. Plain `cargo test` output is filtered by the rtk hook and can come back empty.
- **Lint:** `rtk proxy cargo clippy --release --quiet 2>&1 | grep -E "^(warning|error)|-->"`. The only warnings allowed are the ones `main` already has: asr.rs:228–229, corrections.rs, audio.rs:34, pipeline.rs, inserter.rs, overlay.rs:218.
- **Commits:** end every commit message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Heavy jobs:** run one model job at a time; this Mac has 16 GB.
- **Model files:** never touch `~/Library/Application Support/poodpim/openthai-asr`.

---

## File map

| File | Change |
|---|---|
| `src/glow.rs` (new) | Units, alignment, `flags`, `place`, `snippets`, `apply`. Pure, unit-tested. |
| `src/lib.rs` | `pub mod glow;` |
| `src/asr.rs` | `Readings`, `transcribe_readings`, `alternatives`. `transcribe` wraps it. `beam_search` is removed if it has no caller left. |
| `src/main.rs` | Hidden `poodpim glow` command, stdin JSONL like `batch`. |
| `src/hotwords.rs` | `with_term` (pure) and `add_to_user_file`. |
| `src/overlay.rs` | `Snippet` glow state, `set_glow`, `glow_label` (pure, tested), 4 s linger. `View::show` gets highlight ranges on macOS and Windows. |
| `src/app.rs` | `UserEvent::Readings` and `UserEvent::RememberFix`. Per-part flags; placement at the end; pill glow; `Recent { text, flags }`; menu items per option; pick flow. |
| `docs/how-it-works.md`, `README.md` | One bullet each. |
| `asr-eval/lab/glow_check.py` (outside the repo) | Measures flagged share and precision. |

---

### Task 1: `glow` units and alignment

**Files:**
- Create: `src/glow.rs`
- Modify: `src/lib.rs` (add `pub mod glow;` after `pub mod features;`)

- [ ] **Step 1: Write the failing tests.** Create `src/glow.rs` with the module doc, empty stubs and tests:

```rust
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
    unimplemented!()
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
    unimplemented!()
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
```

In `src/lib.rs`, add `pub mod glow;` below `pub mod features;`.

- [ ] **Step 2: Run the tests and see them fail.**
Run: `rtk proxy cargo test --release --lib glow::`
Expected: the 5 tests panic with `not implemented`.

- [ ] **Step 3: Implement `units` and `align`:**

```rust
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

fn align(a: &str, au: &[Range<usize>], b: &str, bu: &[Range<usize>]) -> Alignment {
    let (n, m) = (au.len(), bu.len());
    let same = |i: usize, j: usize| a[au[i].clone()] == b[bu[j].clone()];
    let mut d = vec![vec![0u32; m + 1]; n + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i as u32;
    }
    for j in 0..=m {
        d[0][j] = j as u32;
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
```

- [ ] **Step 4: Run the tests and see them pass.**
Run: `rtk proxy cargo test --release --lib glow::`
Expected: `5 passed`.

- [ ] **Step 5: Commit.**

```bash
git add src/glow.rs src/lib.rs
git commit -m "glow: text units (Thai letter + marks, Latin word, number) and unit alignment"
```

---

### Task 2: `glow::flags`, `place`, `snippets`, `apply`

**Files:**
- Modify: `src/glow.rs`

- [ ] **Step 1: Write the failing tests.** Add to the `tests` module:

```rust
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
```

- [ ] **Step 2: Run the tests and see them fail.**
Run: `rtk proxy cargo test --release --lib glow::`
Expected: compile errors (`flags`, `place`, `snippets`, `apply`, `Snippet` not found).

- [ ] **Step 3: Implement.** Add above `#[cfg(test)]`:

```rust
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
            if al.sub[i].as_ref().is_none_or(|r| alt[r.clone()] != text[tu[i].clone()]) {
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
                if !o.is_empty() && o != here && !options.iter().any(|x| x == o) && options.len() < MAX_OPTIONS {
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

/// Flags computed on each part (its text after corrections, its flags), placed in `final_text`,
/// the transcript the parts were joined into. A part found whole keeps its flags as they are.
/// Otherwise each flag is looked for by its text with up to CONTEXT units on each side, and
/// kept only if that is found exactly once after the previous part. A flag whose text changed
/// is dropped: none is better than one in the wrong place.
pub fn place(final_text: &str, parts: &[(String, Vec<Flag>)]) -> Vec<Flag> {
    let mut out = Vec::new();
    let mut from = 0;
    for (part, part_flags) in parts {
        if let Some(p) = final_text[from..].find(part.as_str()).map(|p| p + from) {
            out.extend(part_flags.iter().map(|f| Flag { range: f.range.start + p..f.range.end + p, options: f.options.clone() }));
            from = p + part.len();
            continue;
        }
        let u = units(part);
        for f in part_flags {
            let first = u.iter().position(|r| r.start == f.range.start).unwrap_or(0);
            let last = u.iter().position(|r| r.end == f.range.end).unwrap_or(u.len().saturating_sub(1));
            let lo = u[first.saturating_sub(CONTEXT)].start;
            let hi = u[(last + CONTEXT).min(u.len() - 1)].end;
            let needle = &part[lo..hi];
            let rest = &final_text[from..];
            let mut hits = rest.match_indices(needle).map(|(k, _)| k + from);
            if let (Some(k), None) = (hits.next(), hits.next()) {
                let start = k + (f.range.start - lo);
                out.push(Flag { range: start..start + f.range.len(), options: f.options.clone() });
                from = start + f.range.len();
            }
        }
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
```

- [ ] **Step 4: Run the tests and see them pass.**
Run: `rtk proxy cargo test --release --lib glow::`
Expected: `15 passed`. If `a_rewritten_word_is_one_flag` gives a different range, check that the alignment matches magi.py on the same strings. Run `python3 -c "import sys; sys.path.insert(0,'/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab'); from magi import *; print(align(units('เขียนโค้ด'), units('เขียน code')))"`. Fix the Rust only if it disagrees with magi.py. The measured numbers depend on that alignment.

- [ ] **Step 5: Commit.**

```bash
git add src/glow.rs
git commit -m "glow: flags, placing them in the joined transcript, pill snippets, applying an option"
```

---

### Task 3: The recogniser returns readings

**Files:**
- Modify: `src/asr.rs` (around lines 283–306, `transcribe`; add `Readings` near `struct Hyp`)

- [ ] **Step 1: Record what `transcribe` gives today, for the byte-identical check.** Use the current build. Make sure no other model job is running.

```bash
cd /Volumes/TEN-SSD/Mac-Offload/asr-eval
python3 lab/loop/eval_loop.py "$HOME/Library/Application Support/poodpim/openthai-asr" before-readings
```

Expected: the same CER lines as `out-base.json`. The command writes `lab/loop/out-before-readings.json`.

- [ ] **Step 2: Add `Readings` and `transcribe_readings`.** Put this above `#[derive(Clone)] struct Hyp`:

```rust
/// What `transcribe` gives (`text`) and other readings of the same speech, for showing where
/// the text is unsure (`crate::glow`). No alternatives where only greedy decoding ran.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Readings {
    pub text: String,
    /// The best by the model alone, beam #2, beam #3, greedy: in that order, may repeat `text`.
    pub alternatives: Vec<String>,
}
```

Replace the body of `pub fn transcribe` with a call, and add `transcribe_readings` and `alternatives`:

```rust
    /// Speech (16 kHz mono) to text. With `mixed_english` and a non-empty `vocabulary`, beam
    /// search favours the vocabulary's words; otherwise greedy decoding.
    pub fn transcribe(&mut self, audio: &[f32], mixed_english: bool, vocabulary: &Hotwords) -> Result<String> {
        Ok(self.transcribe_readings(audio, mixed_english, vocabulary)?.text)
    }

    /// As `transcribe`, with the other readings beam search leaves (none for greedy decoding).
    pub fn transcribe_readings(&mut self, audio: &[f32], mixed_english: bool, vocabulary: &Hotwords) -> Result<Readings> {
        if audio.len() < (SAMPLE_RATE as usize) / 5 {
            return Ok(Readings::default());
        }
        let t_start = std::time::Instant::now();
        let (encoded, frames, t_mel) = self.encode(audio, mixed_english)?;
        let t_enc = t_start.elapsed();

        let short = audio.len() < 2 * SAMPLE_RATE as usize;
        let quiet = if self.pause_frames > 0 { crate::segment::quiet_frames(audio, SAMPLE_RATE as usize) } else { Vec::new() };
        let (ids, at, alternatives) = if self.beam > 0 && !short && mixed_english && !vocabulary.is_empty() {
            let hyps = self.beam_search_all(&encoded, frames, self.beam, self.beam_blank_bias, vocabulary)?;
            let alternatives = self.alternatives(&hyps, &encoded, frames, &quiet, vocabulary)?;
            let (ids, at) = hyps.into_iter().next().map(|h| (h.tokens, h.frames)).unwrap_or_default();
            (ids, at, alternatives)
        } else {
            let (ids, at) = self.greedy(&encoded, frames, if short { -2.5 } else { -1.0 })?;
            (ids, at, Vec::new())
        };
        if std::env::var_os("POODPIM_TIMING").is_some() {
            eprintln!("mel {:?} enc {:?} dec {:?} frames {frames} tokens {}", t_mel, t_enc - t_mel, t_start.elapsed() - t_enc, ids.len());
        }
        Ok(Readings { text: self.detokenize(&ids, &at, &quiet, vocabulary), alternatives })
    }

    /// The readings glow compares the text with (asr-eval lab/magi.py measured these four):
    /// the best hypothesis by the model alone, beam #2 and #3, and greedy decoding of the same
    /// encoder frames (with the blank bias of the plain greedy path).
    fn alternatives(&mut self, hyps: &[Hyp], enc: &[f32], frames: usize, quiet: &[bool], vocabulary: &Hotwords) -> Result<Vec<String>> {
        let mut out: Vec<String> = hyps
            .iter()
            .max_by(|a, b| a.plain.total_cmp(&b.plain))
            .into_iter()
            .chain(hyps.iter().skip(1).take(2))
            .map(|h| self.detokenize(&h.tokens, &h.frames, quiet, vocabulary))
            .collect();
        let (ids, at) = self.greedy(enc, frames, -1.0)?;
        out.push(self.detokenize(&ids, &at, quiet, vocabulary));
        Ok(out)
    }
```

- [ ] **Step 3: Remove `beam_search` if nothing calls it any more.**
Run: `rtk proxy grep -n "beam_search(" src/`
If the only hit is its own `fn beam_search(` line, delete that function, its doc comment included. Move the doc comment's first paragraph onto `beam_search_all`. Otherwise leave it.

- [ ] **Step 4: Build, then run the tests and clippy.**
Run: `rtk proxy cargo build --release 2>&1 | tail -3`, then `rtk proxy cargo test --release --lib`, then the clippy command from Conventions.
Expected: build OK, `73 passed` (58 + 15), and no new warnings.

- [ ] **Step 5: Check the output is byte-identical.**

```bash
cd /Volumes/TEN-SSD/Mac-Offload/asr-eval
python3 lab/loop/eval_loop.py "$HOME/Library/Application Support/poodpim/openthai-asr" after-readings
python3 -c "
import json; a=json.load(open('lab/loop/out-before-readings.json')); b=json.load(open('lab/loop/out-after-readings.json'))
d=[(s,c) for s in a for c in a[s] if a[s][c]!=b[s][c]]; print('different:', d or 'none')"
```

Expected: `different: none`. The time per set may grow a little because of the extra greedy pass. Note both times for Task 9.

- [ ] **Step 6: Commit.**

```bash
git add src/asr.rs
git commit -m "asr: transcribe_readings gives the other readings beam search leaves, plus greedy"
```

---

### Task 4: Hidden `poodpim glow` command, and measuring it

**Files:**
- Modify: `src/main.rs` (next to `batch`, about line 74 and line 195)
- Create: `/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/glow_check.py` (outside the repo, not committed)

- [ ] **Step 1: Add the command.** In the `match`, after `Some("batch") => batch(),` add `Some("glow") => glow(),`. After `fn batch`, add:

```rust
/// As `batch`, with where the text is unsure (crate::glow): one line per job,
/// {"id", "text", "flags": [{"start", "end", "word", "options"}]} (byte offsets in text).
/// For asr-eval's lab/glow_check.py. Not in the help.
fn glow() -> Result<()> {
    use std::io::BufRead;
    let mut asr = asr::OpenThaiAsr::load(&model::model_dir())?;
    let fixes = poodpim::corrections::Corrections::default();
    let finish = |t: &str| poodpim::corrections::finish(t, &fixes, true);
    for line in std::io::stdin().lock().lines() {
        let job: serde_json::Value = serde_json::from_str(&line?)?;
        let terms: Vec<&str> = job["vocab"].as_array().map(|a| a.iter().filter_map(|v| v.as_str()).collect()).unwrap_or_default();
        let vocabulary = poodpim::hotwords::Hotwords::new(&terms.join("\n"));
        let path = job["audio"].as_str().ok_or_else(|| anyhow!("no audio in {job}"))?;
        let (text, flags) = match audio::load_audio(std::path::Path::new(path)) {
            Ok(loaded) => {
                let r = asr.transcribe_readings(&loaded.audio, true, &vocabulary)?;
                let text = finish(&r.text);
                let alts: Vec<String> = r.alternatives.iter().map(|a| finish(a)).collect();
                let flags = poodpim::glow::flags(&text, &alts);
                (text, flags)
            }
            Err(e) => {
                eprintln!("{path}: {e:#}");
                (String::new(), Vec::new())
            }
        };
        let flags: Vec<serde_json::Value> = flags
            .iter()
            .map(|f| serde_json::json!({"start": f.range.start, "end": f.range.end, "word": &text[f.range.clone()], "options": f.options}))
            .collect();
        out!("{}", serde_json::json!({"id": job["id"].clone(), "text": text, "flags": flags}));
    }
    Ok(())
}
```

- [ ] **Step 2: Build.** Run `rtk proxy cargo build --release 2>&1 | tail -3`. Expected: OK.

- [ ] **Step 3: Write `lab/glow_check.py`.** It uses magi.py's unit alignment, so the numbers are comparable:

```python
"""Measure `poodpim glow` on the tech and BA clips: share of text flagged, share of flagged
units that are wrong (vs the subtitle reference), share of wrong units flagged, and how many
flagged wrong units have the reference's unit among the options.

  python3 lab/glow_check.py
"""
import json, subprocess, sys
from pathlib import Path
E = Path("/Volumes/TEN-SSD/Mac-Offload/asr-eval")
sys.path.insert(0, str(E / "lab"))
import score2
from magi import units, align

POODPIM = "/Volumes/TEN-SSD/Mac-Offload/work/my/thocr/target/release/poodpim"
for tag, cands, clipdir in (("tech", "out", "clips"), ("ba", "out-ba", "clips-ba")):
    refs = {c: d["ref"] for c, d in json.load(open(E / f"lab/cands-{cands}.json")).items()}
    jobs = "".join(json.dumps({"id": c, "audio": str(E / clipdir / f"{c}.wav"), "vocab": score2.VOCAB}, ensure_ascii=False) + "\n" for c in refs)
    res = [json.loads(l) for l in subprocess.run([POODPIM, "glow"], input=jobs, capture_output=True, text=True).stdout.splitlines()]
    tot = fl = wrong = wf = fixable = 0
    for r in res:
        text, ref = r["text"], refs[r["id"]]
        tu = units(text)
        sub, _ = align(tu, units(ref))
        pos, starts = 0, []
        for u in tu:
            starts.append(pos); pos += len(u.encode())
        for i, u in enumerate(tu):
            if u.isspace():
                continue
            s = starts[i]
            f = next((f for f in r["flags"] if f["start"] <= s < f["end"]), None)
            bad = sub[i] != u
            tot += 1; fl += f is not None; wrong += bad; wf += bad and f is not None
            fixable += bad and f is not None and any(sub[i] in o for o in f["options"])
    print(f"{tag}: flags {fl / tot:.0%} of units, {wf / max(1, fl):.0%} of flagged are wrong, "
          f"catches {wf / max(1, wrong):.0%} of wrong units, {fixable / max(1, wf):.0%} of flagged wrong units fixable")
```

- [ ] **Step 4: Run it, as a single job.**
Run: `cd /Volumes/TEN-SSD/Mac-Offload/asr-eval && python3 lab/glow_check.py`
Expected: for both sets, about 8–9% flagged and about 60% of flagged wrong, so within ±3 points of magi.py (tech 8% / 61%, BA 9% / 61%). If it is far off, compare `poodpim glow` output on a few clips with `lab/cands-out.json`. Likely causes: alternatives in a different order, or a missing `finish`.

- [ ] **Step 5: Commit, the repo part only.**

```bash
git add src/main.rs
git commit -m "\`poodpim glow\`: text and unsure stretches per file, for asr-eval"
```

---

### Task 5: Readings reach the app; per-part flags; flags in the final transcript

**Files:**
- Modify: `src/app.rs`
- Modify: `docs/superpowers/specs/2026-12-04-glowing-words-design.md` §3 (the deviation)

- [ ] **Step 1: Add the event and state.**
  - In `enum UserEvent`, after `Part(u64, String),`:

```rust
    /// The other readings of a part, just before its Part event (local engine only):
    /// (generation, the part's text as Part will give it, alternatives).
    Readings(u64, String, Vec<String>),
```

  - In `struct App`, after `heard: Vec<String>,`:

```rust
    /// Flags of each part in `heard` (same order; empty if none or no readings).
    heard_flags: Vec<Vec<crate::glow::Flag>>,
    /// The readings that came just before the next Part (see UserEvent::Readings).
    pending_readings: Option<(u64, String, Vec<String>)>,
    /// What the pill shows as unsure for the last transcript, kept to show again when a
    /// Delivered event changes the pill's phase.
    glow_pill: Vec<crate::glow::Snippet>,
```

  - Initialise these in the constructor next to `heard: Vec::new(),`: `heard_flags: Vec::new(), pending_readings: None, glow_pill: Vec::new(),`.
  - In `end_live`, after `self.heard.clear();`, add `self.heard_flags.clear(); self.pending_readings = None;`.

- [ ] **Step 2: Send readings from the local closures.** In `start_pipeline`, change the two local backends (about lines 1797–1810). The waking variant:

```rust
                let waking = self.wake_model();
                let vocabulary = self.vocabulary.clone();
                let (rp, generation) = (self.proxy.clone(), self.rec_gen);
                Pipeline::start(
                    move |a: &[f32]| match waking.wait() {
                        Ok(asr) => {
                            let r = asr.lock().unwrap_or_else(|e| e.into_inner()).transcribe_readings(a, mixed, &vocabulary)?;
                            let _ = rp.send_event(UserEvent::Readings(generation, r.text.trim().to_string(), r.alternatives));
                            Ok(r.text)
                        }
                        Err(e) => Err(anyhow::anyhow!("loading the model: {e}")),
                    },
                    None,
                    on_part,
                )
```

The `Backend::Local` variant:

```rust
                let asr = self.asr.clone().expect("model loaded in Idle state");
                let vocabulary = self.vocabulary.clone();
                let (rp, generation) = (self.proxy.clone(), self.rec_gen);
                Pipeline::start(
                    move |a: &[f32]| {
                        let r = asr.lock().unwrap_or_else(|e| e.into_inner()).transcribe_readings(a, mixed, &vocabulary)?;
                        let _ = rp.send_event(UserEvent::Readings(generation, r.text.trim().to_string(), r.alternatives));
                        Ok(r.text)
                    },
                    None,
                    on_part,
                )
```

The mutex is released before `send_event` because `r` is computed first, and `send_event` doesn't block. No new lock order is introduced. `Backend::Lambda` is unchanged, so it gets no readings.

- [ ] **Step 3: Handle the event and compute flags per part.**
  - In `handle`, next to `UserEvent::Part(generation, text) => self.type_part(generation, text),`:

```rust
            UserEvent::Readings(generation, text, alternatives) => {
                if generation == self.rec_gen {
                    self.pending_readings = Some((generation, text, alternatives));
                }
            }
```

  - In `type_part`, replace these two lines

```rust
        let text = corrections::finish(&text, &self.corrections, self.cfg.numbers_as_digits);
        self.heard.push(text.clone());
```

    with

```rust
        // Its readings came just before (same text); a retried or empty part has none.
        let alternatives = match self.pending_readings.take() {
            Some((g, t, alts)) if g == generation && t == text => alts,
            _ => Vec::new(),
        };
        let text = corrections::finish(&text, &self.corrections, self.cfg.numbers_as_digits);
        let alternatives: Vec<String> =
            alternatives.iter().map(|a| corrections::finish(a.trim(), &self.corrections, self.cfg.numbers_as_digits)).collect();
        self.heard_flags.push(crate::glow::flags(&text, &alternatives));
        self.heard.push(text.clone());
```

- [ ] **Step 4: Keep flags with Recent.**
  - Add near the top of `app.rs`, after the `RECENT` const:

```rust
/// A transcript in menu › Recent, with where it was unsure (never written anywhere).
struct RecentText {
    text: String,
    flags: Vec<crate::glow::Flag>,
}
```

  - Change the field `recent: std::collections::VecDeque<String>` to `recent: std::collections::VecDeque<RecentText>`.
  - In the transcript-finished handler (about line 984, where `self.recent.push_front(text.clone());` is), replace the `if secure { … } else { … }` block with:

```rust
                    let flags = if secure {
                        Vec::new()
                    } else {
                        let parts: Vec<(String, Vec<crate::glow::Flag>)> =
                            self.heard.iter().cloned().zip(self.heard_flags.iter().cloned()).collect();
                        crate::glow::place(&text, &parts)
                    };
                    self.glow_pill = crate::glow::snippets(&text, &flags, 2);
                    if secure {
                        // Likely a password: pasted, but not kept for the menu (nor shown while heard).
                        eprintln!("Secure Input is on: not kept in Recent");
                    } else {
                        self.last_text = text.clone();
                        self.recent.push_front(RecentText { text: text.clone(), flags });
                        self.recent.truncate(RECENT);
                        self.recent_dirty = true;
                    }
```

  - Fix the other uses of `recent`. The compiler lists them. In the menu handler, use `app.recent[k].text.clone()`. In `rebuild_recent`, write `for r in &self.recent { let text = &r.text; … }`. Task 7 changes `rebuild_recent` further.

- [ ] **Step 5: Build, then run the tests and clippy.**
Run: `rtk proxy cargo build --release 2>&1 | tail -3`, then `rtk proxy cargo test --release --lib`, then clippy.
Expected: build OK, 73 passed, and no new warnings.

- [ ] **Step 6: Update spec §3.** In `docs/superpowers/specs/2026-12-04-glowing-words-design.md`, replace the "Per part" bullet with:

```markdown
- **Per part:** the local engine's transcribe closure sends `UserEvent::Readings(generation,
  text, alternatives)` right before returning the text. The pipeline then calls `on_part`, which
  sends `Part`, so the event loop sees Readings first. `type_part` uses them only if the
  generation and text match. `Pipeline` and its other users are unchanged.
```

- [ ] **Step 7: Commit.**

```bash
git add src/app.rs docs/superpowers/specs/2026-12-04-glowing-words-design.md
git commit -m "app: readings per part, flags placed in the final transcript and kept with Recent"
```

---

### Task 6: The pill shows unsure words

**Files:**
- Modify: `src/overlay.rs`
- Modify: `src/app.rs` (the two places that set the final phase)

- [ ] **Step 1: Write the failing test for the label.** In `overlay.rs`'s `tests` module, add:

```rust
    #[test]
    fn glow_label_marks_the_words() {
        let s = [crate::glow::Snippet { before: "…ลอง ".into(), word: "ดีพลอย".into(), after: " ขึ้น…".into() }];
        let (label, marks) = super::glow_label("✓ พิมพ์แล้ว", &s);
        assert_eq!(label, "✓ พิมพ์แล้ว · …ลอง ดีพลอย ขึ้น…");
        assert_eq!(marks.len(), 1);
        assert_eq!(&label[marks[0].clone()], "ดีพลอย");
    }
```

- [ ] **Step 2: Run it and see it fail.**
Run: `rtk proxy cargo test --release --lib overlay::`
Expected: compile error, `glow_label` not found.

- [ ] **Step 3: Add the glow state, the label and the longer linger.** In `overlay.rs`:

```rust
/// How long the pill stays when it shows unsure words.
const GLOW_LINGER: Duration = Duration::from_secs(4);

/// The label followed by the snippets; returns the text and the byte ranges of the words.
fn glow_label(base: &str, snippets: &[crate::glow::Snippet]) -> (String, Vec<std::ops::Range<usize>>) {
    let mut out = format!("{base} ·");
    let mut marks = Vec::new();
    for s in snippets {
        out.push(' ');
        out.push_str(&s.before);
        let start = out.len();
        out.push_str(&s.word);
        marks.push(start..out.len());
        out.push_str(&s.after);
    }
    (out, marks)
}
```

  - Add the field `glow: Vec<crate::glow::Snippet>,` to `struct Overlay` and `glow: Vec::new(),` to `new()`.
  - In `set()`, after `self.preview.clear();`, add `self.glow.clear();`.
  - Every `v.show(&X, self.phase.rgb())` becomes `v.show(&X, &[], self.phase.rgb())`. There are three call sites.
  - Add:

```rust
    /// After Done or Copied: show where the transcript is unsure, and stay GLOW_LINGER.
    pub fn set_glow(&mut self, snippets: Vec<crate::glow::Snippet>) {
        if snippets.is_empty() || !matches!(self.phase, Phase::Done | Phase::Copied { .. }) {
            return;
        }
        self.glow = snippets;
        self.since = Instant::now();
        if let Some(v) = &self.view {
            let (label, marks) = glow_label(&self.phase.label(), &self.glow);
            v.show(&label, &marks, self.phase.rgb());
        }
    }
```

  - In `tick()`, replace `if let Some(d) = self.phase.linger() {` with
    `if let Some(d) = if self.glow.is_empty() { self.phase.linger() } else { Some(GLOW_LINGER) } {`.

- [ ] **Step 4: macOS: draw the marks in yellow.** In `mod mac`:
  - Add to the imports: `NSFontAttributeName, NSForegroundColorAttributeName` (objc2_app_kit) and `NSMutableAttributedString, NSRange` (objc2_foundation).
  - Add a constant, `const GLOW_RGB: [f64; 3] = [1.0, 0.86, 0.35];`.
  - Change `show` to take the marks and set an attributed string when there are any:

```rust
        pub fn show(&self, text: &str, marks: &[std::ops::Range<usize>], rgb: [f64; 3]) {
            unsafe {
                if marks.is_empty() {
                    self.label.setStringValue(&NSString::from_str(text));
                } else {
                    let s = NSMutableAttributedString::initWithString(NSMutableAttributedString::alloc(), &NSString::from_str(text));
                    let utf16 = |b: usize| text[..b].encode_utf16().count();
                    let all = NSRange::new(0, utf16(text.len()));
                    let font = NSFont::systemFontOfSize_weight(14.0, NSFontWeightMedium);
                    s.addAttribute_value_range(NSFontAttributeName, &font, all);
                    s.addAttribute_value_range(NSForegroundColorAttributeName, &NSColor::whiteColor(), all);
                    let glow = color(GLOW_RGB, 1.0);
                    for m in marks {
                        s.addAttribute_value_range(NSForegroundColorAttributeName, &glow, NSRange::new(utf16(m.start), utf16(m.end) - utf16(m.start)));
                    }
                    self.label.setAttributedStringValue(&s);
                }
                // ... the rest of the existing body, unchanged, from `let fit = self.label.fittingSize();`
```

If the compiler rejects `&font` or `&glow` as `&AnyObject`, pass `&**font` and `&**glow`. `setStringValue` brings back the label's own font and colour for plain text, so the next plain label is unaffected.

- [ ] **Step 5: Windows: draw in runs.** In `mod win`:
  - Add `const GLOW_RGB: [f64; 3] = [1.0, 0.86, 0.35];`.
  - Add the field `marks: Vec<std::ops::Range<usize>>` to `Look`. These are UTF-16 index ranges into `text`. Initialise it with `marks: Vec::new()`.
  - In `show(&self, text: &str, marks: &[std::ops::Range<usize>], rgb: [f64; 3])`, convert before `text` is encoded:

```rust
            let utf16 = |b: usize| text[..b].encode_utf16().count();
            let marks: Vec<std::ops::Range<usize>> = marks.iter().map(|m| utf16(m.start)..utf16(m.end)).collect();
```

    Next to `look.text = text;`, store `look.marks = marks;`.
  - In `paint`, replace the single `TextOutW(...)` with:

```rust
                let x0 = look.px(PAD + bars_w + GAP);
                let y = (h - size.cy) / 2;
                // Runs: plain white, marks in GLOW_RGB; each run advances x by its own width.
                let mut cuts: Vec<usize> = vec![0, look.text.len()];
                for m in &look.marks {
                    cuts.push(m.start.min(look.text.len()));
                    cuts.push(m.end.min(look.text.len()));
                }
                cuts.sort_unstable();
                cuts.dedup();
                let mut x = x0;
                for w in cuts.windows(2) {
                    let run = &look.text[w[0]..w[1]];
                    let marked = look.marks.iter().any(|m| m.start <= w[0] && w[1] <= m.end);
                    SetTextColor(mem, if marked { colorref(GLOW_RGB) } else { COLORREF(0x00FF_FFFF) });
                    let _ = TextOutW(mem, x, y, run);
                    let mut rs = SIZE::default();
                    let _ = GetTextExtentPoint32W(mem, run, &mut rs);
                    x += rs.cx;
                }
```

    Keep the earlier `GetTextExtentPoint32W(mem, &look.text, &mut size)`, which `y` uses.

- [ ] **Step 6: Show the glow from the app.**
  - In the transcript-finished handler, after
    `self.overlay.set(if phase == Phase::Done && self.mic_lost { Phase::MicLost } else { phase });`
    add the line `self.overlay.set_glow(self.glow_pill.clone());`. It does nothing unless the phase is Done or Copied.
  - In `UserEvent::Delivered`, after `self.overlay.set(phase);`, add `self.overlay.set_glow(self.glow_pill.clone());`.
  - At the start of `start_pipeline`, after `self.end_live();`, add `self.glow_pill.clear();`. This stops a newer recording's Delivered from showing an older glow.

- [ ] **Step 7: Build, then run the tests and clippy.**
  - Run: `rtk proxy cargo test --release --lib`, then clippy.
    Expected: 74 passed and no new warnings.
  - Windows compiles only in CI. If the target is installed, run `rustup target list --installed | grep windows && cargo check --release --target x86_64-pc-windows-msvc 2>&1 | tail -5`. Otherwise note in the PR that Windows is checked by CI.

- [ ] **Step 8: Commit.**

```bash
git add src/overlay.rs src/app.rs
git commit -m "pill: after typing, show unsure words in yellow for 4 s (macOS, Windows)"
```

---

### Task 7: Recent menu: pick an option, copy, ask to remember

**Files:**
- Modify: `src/hotwords.rs`
- Modify: `src/app.rs`
- Modify: `src/overlay.rs` (new phase `FixCopied`)

- [ ] **Step 1: Write the failing test for adding a vocabulary term.** In `hotwords.rs`'s tests:

```rust
    #[test]
    fn a_term_is_added_once() {
        assert_eq!(with_term("# my words\nKubernetes\n", "deploy").as_deref(), Some("# my words\nKubernetes\ndeploy\n"));
        assert_eq!(with_term("Kubernetes", "deploy").as_deref(), Some("Kubernetes\ndeploy\n"));
        assert_eq!(with_term("Deploy\n", "deploy"), None);
        assert_eq!(with_term("x\n", "  "), None);
    }
```

- [ ] **Step 2: Run it and see it fail.**
Run: `rtk proxy cargo test --release --lib hotwords::`
Expected: compile error, `with_term` not found.

- [ ] **Step 3: Implement it in `hotwords.rs`.**

```rust
/// `list` with `term` added as a new line, or None if it is empty or already there (ignoring case).
fn with_term(list: &str, term: &str) -> Option<String> {
    let term = term.trim();
    if term.is_empty() || list.lines().any(|l| l.trim().eq_ignore_ascii_case(term)) {
        return None;
    }
    let mut out = list.to_string();
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(term);
    out.push('\n');
    Some(out)
}

/// Adds `term` to the user's vocabulary file unless it is there. Returns whether it was added.
pub fn add_to_user_file(term: &str) -> std::io::Result<bool> {
    let (list, _) = read_user_list(); // creates the file from the default the first time
    match with_term(&list, term) {
        Some(new) => std::fs::write(user_file(), new).map(|()| true),
        None => Ok(false),
    }
}
```

Run: `rtk proxy cargo test --release --lib hotwords::`. Expected: pass.

- [ ] **Step 4: Add the `FixCopied` phase.** In `overlay.rs`:
  - In `enum Phase`, add `FixCopied,` with the doc comment `/// A Recent pick: the fixed transcript is on the clipboard.`
  - In `label()`, add:
    `Phase::FixCopied => format!("คัดลอกข้อความที่แก้แล้ว กด {} เพื่อวาง", crate::platform::PASTE_KEY_LABEL),`
  - Add `| Phase::FixCopied` to the 3500 ms arm of `linger()` and to the arm of `rgb()` that holds `Copied`.

- [ ] **Step 5: Menu items per option.** In `app.rs`:
  - Add the field `recent_fixes: Vec<(MenuId, usize, usize, usize)>`, meaning (item, recent index, flag index, option index). Initialise it with `Vec::new()`.
  - Add `RememberFix(Option<(String, String)>),` to `UserEvent`, with the doc comment `/// "Remember this fix?" after a Recent pick: Some((heard, wanted)) if yes.`
  - In `rebuild_recent`, call `self.recent_fixes.clear();` at the start. Replace the loop body with:

```rust
        for (ri, r) in self.recent.iter().enumerate() {
            let text = &r.text;
            let label: String = if text.chars().count() > 40 { text.chars().take(40).chain("…".chars()).collect() } else { text.clone() };
            let entry = Submenu::new(label.replace('&', "&&"), true);
            let mut items: Vec<MenuItem> = Vec::new();
            'fixes: for (fi, f) in r.flags.iter().enumerate() {
                for (oi, o) in f.options.iter().enumerate() {
                    if items.len() == 6 {
                        break 'fixes;
                    }
                    let item = MenuItem::new(format!("{} → {}", &text[f.range.clone()], o).replace('&', "&&"), true, None);
                    self.recent_fixes.push((item.id().clone(), ri, fi, oi));
                    items.push(item);
                }
            }
            let paste = MenuItem::new("Paste", true, None);
            let fix = MenuItem::new("Fix a word…", true, None);
            let mut all: Vec<&dyn IsMenuItem> = items.iter().map(|i| i as &dyn IsMenuItem).collect();
            all.extend([&paste as &dyn IsMenuItem, &fix]);
            let _ = entry.append_items(&all);
            let _ = menu.append(&entry);
            self.recent_ids.push((paste.id().clone(), fix.id().clone()));
            self.recent_entries.push(entry);
        }
```

  Add `IsMenuItem` to the existing import `use tray_icon::menu::{Menu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem, Submenu};`.

- [ ] **Step 6: Handle a pick.** In the menu event branch, before `} else if let Some(k) = app.recent_ids…`, add:

```rust
                    } else if let Some(&(_, ri, fi, oi)) = app.recent_fixes.iter().find(|(m, ..)| m == id) {
                        app.pick_fix(ri, fi, oi);
```

Add the method to `impl App`:

```rust
    /// A Recent pick: copy the transcript with the option in place, then ask whether to
    /// remember it (a correction, and the term in My vocabulary if it has Latin letters).
    fn pick_fix(&mut self, ri: usize, fi: usize, oi: usize) {
        let Some(r) = self.recent.get(ri) else { return };
        let Some(f) = r.flags.get(fi) else { return };
        let Some(option) = f.options.get(oi).cloned() else { return };
        let heard = r.text[f.range.clone()].to_string();
        let fixed = crate::glow::apply(&r.text, f, &option);
        match inserter::copy_text(&fixed) {
            Ok(()) => self.overlay.set(Phase::FixCopied),
            Err(e) => {
                eprintln!("copy error: {e:#}");
                self.overlay.set(Phase::Failed);
                return;
            }
        }
        if self.dialog_open {
            return;
        }
        self.dialog_open = true;
        let p = self.proxy.clone();
        std::thread::spawn(move || {
            let yes = platform::confirm(&format!("จำไว้ใช้ครั้งต่อไปไหม\n\"{heard}\" → \"{option}\""), "จำไว้", "ไม่ต้อง");
            let _ = p.send_event(UserEvent::RememberFix(yes.then_some((heard, option))));
        });
    }
```


- [ ] **Step 7: Handle the answer.** Next to `UserEvent::CorrectionAnswer`, add:

```rust
            UserEvent::RememberFix(answer) => {
                self.dialog_open = false;
                let Some((heard, wanted)) = answer else { return };
                let saved = corrections::add_to_user_file(&heard, &wanted).and_then(|()| {
                    if wanted.chars().any(|c| c.is_ascii_alphabetic()) { hotwords::add_to_user_file(&wanted).map(|_| ()) } else { Ok(()) }
                });
                match saved {
                    Ok(()) => {
                        self.reload_vocabulary();
                        eprintln!("remembered a fix");
                    }
                    Err(e) => show_alert(format!("บันทึกไม่ได้: {e}")),
                }
            }
```

`hotwords` and `corrections` are already imported in app.rs (`use crate::hotwords::{self, Hotwords};`).

- [ ] **Step 8: Build, then run the tests and clippy.**
Run: `rtk proxy cargo test --release --lib`, then clippy.
Expected: 75 passed and no new warnings.

- [ ] **Step 9: Commit.**

```bash
git add src/hotwords.rs src/app.rs src/overlay.rs
git commit -m "Recent: pick another reading of an unsure word; copy the fixed text, ask to remember it"
```

---

### Task 8: Docs

**Files:**
- Modify: `docs/how-it-works.md` (the decoding section, after the bullet "The model's own reading is kept too…")
- Modify: `README.md` (`## Features`, after the "Thai mixed with English" bullet)

- [ ] **Step 1: Add the how-it-works bullet.** Fill in the numbers measured in Task 4:

```markdown
- **Unsure words glow.** Besides its best reading, the beam leaves others: the best by the
  model alone, its 2nd and 3rd, and a greedy decode of the same encoder output. Where they
  disagree with the typed text, the pill shows the words in yellow for a few seconds, and
  menu › Recent offers the other readings; picking one copies the fixed text and can save it
  as a correction. On the tech and BA clips this flagged about <N>% of the text, and <P>% of
  what it flagged was wrong (about 20% of all text is). Voting between the readings didn't
  lower errors: they come from one model and make the same mistakes.
```

- [ ] **Step 2: Add the README bullet:**

```markdown
- **Shows where it's unsure:** words the model wasn't sure of glow in the pill, and Recent
  offers what else it may have been — pick one to copy the fixed text and remember it.
```

- [ ] **Step 3: Commit.**

```bash
git add docs/how-it-works.md README.md
git commit -m "Docs: unsure words glow"
```

---

### Task 9: Cost, idle CPU, manual test

No code changes unless a check fails.

- [ ] **Step 1: Time per part.** From Task 3 Step 5, the tech and BA times went from `T_before` to `T_after`. Accept at most 5% slower overall. If the extra greedy pass costs more than that, measure it alone with `POODPIM_TIMING=1`. Report it, and don't optimise inside this plan.

- [ ] **Step 2: Idle CPU,** following memory `poodpim-idle-cpu-check`.
  - Build and install the local build on this Mac, following memory `poodpim-test-locally-first`. Don't publish an RC.
  - Dictate once with a glow showing, then leave the app idle 2 minutes.
  - Run `ps -o %cpu,rss -p $(pgrep -x PoodPim)` a few times.
  - Expected: about the same as the idle baseline (L0 vs no-app), with no lasting tick after the pill hides.

- [ ] **Step 3: Manual checks.** Tick each one:
  - [ ] `tests/audio/01–10.m4a` through `poodpim glow`: flags look sensible, for example 05's "Cwindows" area.
  - [ ] Dictate into TextEdit, VS Code and LINE: the text is typed as before, and the pill shows yellow words with context and stays about 4 s.
  - [ ] Recent › a transcript › `word → option`: the clipboard has the fixed text, and the pill shows the FixCopied label.
    - "จำไว้" adds the correction, and adds to vocabulary for Latin words.
    - "ไม่ต้อง" changes nothing.
  - [ ] Dictate into a password field (Secure Input): no glow, and nothing in Recent.
  - [ ] Hands-free with live typing across 3+ parts: flags appear on the right words in the final text.
  - [ ] Team server backend, if configured: no glow, and everything else unchanged.

- [ ] **Step 4: Push and open a PR.**
  - Branch `glowing-words` is based on `hotword-beam` (PR #25). Open it against `hotword-beam` until #25 is merged, then retarget to `main`.
  - In the PR body, give the measured numbers and the deviation from the spec (§3). Also say whether Windows was checked locally or only by CI.
  - End the body with the Claude Code attribution line.
