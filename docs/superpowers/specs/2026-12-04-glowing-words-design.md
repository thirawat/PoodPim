# Glowing words: show where the transcript is unsure, offer the other readings

Status: design, approved in conversation 2026-12-04. Branch `glowing-words` (on top of
`hotword-beam`, PR #25, which adds `beam_search_all`).

## Goal

After a dictation is typed, the pill shows the few words the model was unsure of, and the
Recent menu offers the other readings of each one. Picking a reading copies the fixed transcript
and, if the user says yes, saves it as a correction so it is right next time.

Typing itself does not change: text is still typed as today, part by part. Nothing edits text
already typed into another app.

## Why it works (measured)

`asr-eval/lab/magi.py`, on the tech (60) and BA (36) clips, with the user's vocabulary:

| Readings compared with the typed text | Text flagged | Flagged that is wrong | Errors caught | Flagged errors whose right form is among the readings |
|---|---|---|---|---|
| model-only best, beam #2, beam #3, greedy | 8–9% | 61% | 28–31% | 38–43% |
| model-only best, beam #2, beam #3 (no greedy) | 4–5% | 63–65% | 16–17% | 36–47% |

Across all text, about 20% of units are wrong. Among flagged units, 61% are. Greedy roughly
doubles the errors caught. It reuses the encoder output already computed, so it costs only an
extra decoder pass. Voting between the readings (ROVER) did not lower CER: they come from one
model and make the same mistakes. So the readings are used to point at likely errors, not to
change the text.

References are YouTube subtitles, which have their own errors, so the numbers are approximate.

## Scope

In:
- Local engine, dictation (push-to-talk and hands-free, live typing or not).
- Pill highlight after typing, on macOS and Windows.
- Recent menu items per alternative, copying the fixed text, asking whether to save.

Out:
- Editing text already typed in another app (Shift+Left counts differ per app with Thai marks).
- The team server. It returns text only, so it gets no flags.
- Transcribing files.
- A setting to turn the feature off. It is always on; flags only appear when readings disagree.

## Design

### 1. Readings from the recogniser (`src/asr.rs`)

`pub fn transcribe_readings(&mut self, audio, mixed_english, vocabulary) -> Result<Readings>`

```rust
pub struct Readings {
    pub text: String,              // exactly what `transcribe` returns today
    pub alternatives: Vec<String>, // other readings, same detokenisation, may repeat `text`
}
```

- **Beam path** (vocabulary non-empty, mixed English, not short): `beam_search_all` gives the
  hypotheses. `text` is the best by score, as today. Alternatives are:
  - the best hypothesis by `plain` score,
  - beam #2 and beam #3,
  - one greedy decode of the same encoder frames, with the same blank bias as the greedy path.
  The greedy decode rides along with the beam: while its pieces are a hypothesis the beam
  is expanding on that frame, it takes the step's scores from the beam's call, and calls the
  decoder itself only after it leaves the beam. It is not an extra row in the beam's call: the
  int8 decoder quantizes the whole batch at once, so an extra row changes the typed text.
  Measured on the 60 tech clips: +3.6% time per part (a separate greedy pass was +8.8%).
  (OpenThai2.1's decoder is fp32: there an extra row changes nothing and greedy uses one; see
  the 2026-12-06 spec, §4.)
- **Greedy path** (no vocabulary, Thai-only, or clips under 2 s): no alternatives. The beam
  isn't run, and running it only for flags would change the cost of the plain path.
- `transcribe` becomes `transcribe_readings(..).map(|r| r.text)`. Its output must stay
  byte-identical, checked on the 60 tech clips as in PR #25.

### 2. Comparing readings (`src/glow.rs`, new, pure functions)

```rust
pub struct Flag {
    pub range: std::ops::Range<usize>, // byte range in the text it was computed on
    pub options: Vec<String>,          // other readings of that range: distinct, not equal to the text's, at most 3
}
pub fn flags(text: &str, alternatives: &[String]) -> Vec<Flag>;
pub fn place(final_text: &str, part: &str, flags: &[Flag]) -> Vec<Flag>; // see §3
```

- **Units:** a Latin word (`[A-Za-z][A-Za-z0-9+#.\-']*`), a number, a run of whitespace, or one
  Thai letter with its marks above and below (U+0E31, U+0E34–0E3A, U+0E47–0E4E). These are the
  same as `magi.py`.
- **Alignment:** each alternative is aligned to `text` by Levenshtein over units, with
  backtrace. A text unit is flagged when any alternative substitutes or deletes it, or inserts
  next to it.
- **Spans:** adjacent flagged units merge into one span. A span is widened to whole Latin words
  and never covers only whitespace. For each span, the option from each alternative is the
  text that alternative aligns to it. Options are trimmed, deduplicated, and dropped if empty
  or equal to the span. Spans with no option left are dropped.
- **Ordering:** options are ordered model-only best, beam #2, beam #3, greedy. That is roughly
  the order of how often each is right; spot-check it during implementation.

### 3. Through the pipeline and corrections

Text is post-processed by `corrections::finish` (corrections, digits). Live parts are finished
one by one in `type_part`. The rest is finished joined at the end. Flags are computed on
finished strings, then placed in the final transcript:

- **Per part:** the local engine's transcribe closure sends `UserEvent::Readings(generation,
  text, alternatives)` right before returning the text. The pipeline then calls `on_part`, which
  sends `Part`, so the event loop sees Readings first. `type_part` uses them only if the
  generation and text match. `Pipeline` and its other users are unchanged.
- In the app, `finish` is applied to the part's text and each of its alternatives. Then
  `glow::flags` runs on those finished strings.
- **Placement:** `glow::place` finds each flagged span in the final transcript by its span plus
  up to 6 units of context on each side. The search starts after the previous part's position.
  If the span isn't found exactly once, the flag is dropped. That can happen when finishing the
  joined rest changed text across a part boundary, for example a number that spans two parts.
  Dropping is safe: no flag is better than a wrong one.
- **Secure Input:** if it was seen during the recording, no flags are kept. This is the same
  rule as Recent.

### 4. Pill (`src/overlay.rs`, `src/platform/*`)

- `Phase::Done` and `Phase::Copied` gain `flags: Vec<Snippet>`, where
  `Snippet { before, word, after }`. Show at most 2 snippets, with up to 6 units of context on
  each side, cut at a unit boundary, with `…` where text was cut.
- **Label:** `✓ พิมพ์แล้ว · …ลอง ⟨ดีพลอย⟩ ขึ้น prod…`. The flagged word is drawn in a warm yellow;
  everything else stays in the current colours.
- **Timing:** with flags, the pill stays 4 s instead of 0.9 s. A new recording replaces it at
  once, as today.
- **macOS:** the label gets an `NSAttributedString` (`setAttributedStringValue`). The width is
  fitted as today.
- **Windows:** the label is drawn in runs with `SetTextColor` per run. Each run is measured with
  `GetTextExtentPoint32W`.
- No animation or extra timers. The existing tick ends when the pill hides, so idle CPU is
  unchanged.

### 5. Recent menu (`src/app.rs`)

- `recent: VecDeque<String>` becomes `VecDeque<Recent { text, flags }>`. It stays in memory only,
  as today. `last_text` stays a `String`.
- Each transcript's submenu lists, above **Paste** and **Fix a word…**, one item per option:
  `ดีพลอย → deploy`. There are at most 6 items, in flag order then option order.
- **Picking one:**
  1. Copy the transcript with that span replaced to the clipboard. The pill shows
     `คัดลอกข้อความที่แก้แล้ว กด {PASTE_KEY_LABEL} เพื่อวาง` (⌘V / Ctrl+V), as a new phase
     `Phase::FixCopied` that lingers like `Copied`.
  2. Ask once, as a yes/no dialog on the dialog thread, as `ask_correction` does:
     `จำไว้ใช้ครั้งต่อไปไหม: "ดีพลอย" → "deploy"`.
  3. **Yes:** save through the same path as `UserEvent::CorrectionAnswer` (`ดีพลอย=deploy`). If the
     option contains Latin letters and isn't already in My vocabulary, add it there too. Both
     files are reloaded by the existing modified-time check.
  4. **No:** nothing else.
- Recent entries are not edited after a pick, so their flags stay as they were.

### 6. Threads, locks, callbacks

- No new threads, locks, channels or callbacks. Readings and flags are computed in the existing
  worker (recogniser) and on the event loop (finish, flags, place). The pill and menu are
  changed only on the event loop.
- The yes/no dialog uses the existing `dialog_open` guard and `UserEvent` round trip, so there is
  no re-entry.
- **Cost per part:**
  - one greedy decoder pass over frames already encoded;
  - finishing at most 4 extra strings;
  - aligning 4 strings of about 100 units each (O(n·m) units, microseconds).
- Before release, measure the time per part on the tech clips. Accept at most 5% slower.
  Also do the idle-CPU check.

### 7. Testing

- `glow.rs` unit tests:
  - Units: Thai marks stay with their letter; Latin words and numbers are single units.
  - Equal readings give no flags.
  - A substituted Latin word gives one flag with the alternative as its option.
  - An inserted unit flags its neighbour.
  - Adjacent flags merge.
  - Duplicate, empty and equal options are dropped, and there are at most 3 options.
  - `place` finds a span by its context, drops a span seen twice, and drops one changed by finish.
- `asr.rs`: `transcribe` output is unchanged. On the beam path, alternatives are non-empty and
  include a greedy reading. On the greedy path, they are empty.
- **Measurement:** add a hidden command, `poodpim glow FILES…` (like `nbest`), that prints the
  text and flags per file as JSON. Run it on the tech and BA clips and check that the flagged
  share and precision are close to the `magi.py` numbers above (8–9%, about 60%).
- **Manual, on this Mac:**
  - `tests/audio/01–10.m4a`;
  - dictation into TextEdit, VS Code and LINE;
  - check the pill highlight and a Recent pick, both yes and no;
  - check that no flags are kept with Secure Input on.

## Open questions

None blocking. Two can be decided during implementation, with a note in the PR: the yellow
shade, checked for contrast on both pill backgrounds, and whether `Copied` pills (copy-only
mode) show flags. The default is yes.
