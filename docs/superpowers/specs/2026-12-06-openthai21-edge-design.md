# Switch the recogniser to OpenThai2.1 ASR Edge

Status: design, approved in conversation 2026-12-06. Branch `openthai21-edge`, on top of
`glowing-words`.

## Goal

PoodPim moves from OpenThai2.0 ASR Streaming (a 640M-parameter FastConformer RNN-T, int8 ONNX,
972 MB on disk) to OpenThai2.1 ASR Edge
([iapp/OpenThai2.1-ASR-Edge-20261205](https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205)).
The new model is a 33M-parameter FastConformer with TDT and CTC heads, about 140 MB on disk and
about 0.5 GB of RAM. It runs on macOS and Windows, in the app and on the team server.

These keep working as they do today:
- My vocabulary (hotword boosting in beam search);
- glowing words;
- corrections and digits;
- live typing;
- pauses written as spaces;
- file transcription.

2.0 is removed, and its files are deleted once 2.1 works.

## Why (measured)

All results are greedy unless marked; CER is after the app's postprocessing.

| Set | 2.0 as the app runs it (vocabulary beam) | 2.0 greedy | 2.1 Edge TDT greedy | 2.1 Edge CTC |
|---|---|---|---|---|
| The user's own 10 recordings (`tests/audio`, `refs.txt`) | 15.9% | 24.3% | **13.7%** | 20.7% |
| Tech YouTube clips (60) | **20.2%** | 21.6% | 23.9% | 24.3% |
| BA YouTube clips (36) | **23.2%** | 25.0% | 24.7% | 26.1% |

- Close-mic dictation, which is what the app is for, favours 2.1 even without boosting. The
  YouTube clips favour 2.0. The user's recordings are only 93 s from one speaker.
- On the user's recordings, boosting cut 2.0's CER from 24.3% to 15.9%, so a boosted 2.1
  should gain too. Step 0 measures this.
- Speed, measured on this Mac with 4 threads: 600 s of tech audio took 13 s with 2.1 TDT
  greedy, against about 48 s for 2.0 as the app runs it.

## Step 0: decide by measurement, before any Rust

Build a Python prototype in `asr-eval/lab/ot21/`, on the downloaded ONNX files. It has these parts:

1. **Features and greedy TDT decoding**, ported to match the app. The greedy text must equal
   iApp's `edge_onnx.py` on every test clip.
2. **TDT beam search with hotword boosting**, as designed in §2 below, using the trie and the
   bonus of `src/hotwords.rs`. Ported as written; no tuning beyond beam size, reserve and bonus.
3. **The CTC head's reading**, taken from the encoder output (see §2, "CTC reading").
4. **An int8 encoder and decoder**: `edge_onnx.py quantize`, dynamic, on MatMul.

Measure with the app's postprocessing, on the user's 10 recordings and on the tech and BA clips:

- **Boosting goes in if** it lowers CER on the user's recordings by at least 1 point and does
  not raise it on tech or BA by more than 0.3. Otherwise the app ships greedy only, and §2's
  beam search is dropped from the plan.
- **int8 goes in if** its CER is within 0.5 points of fp32 on every set. Otherwise fp32 ships.
- **The CTC reading joins the glow alternatives if**, in `glow_check`, it raises the share of
  wrong units caught without lowering precision by more than 3 points.

The step ends with a short results note in `asr-eval/lab/ot21/RESULTS.md`, and the decisions
are recorded in this spec's "Decisions" section before the plan's Rust tasks start.

## Design

### 1. Features (`src/features.rs`)

The new model uses NeMo's log-mel features with these values: 16 kHz, n_fft 512, a symmetric
Hann window of 400 samples centred in n_fft, hop 160, pre-emphasis 0.97, a Slaney mel
filterbank, power 2, and log guard 2^-24. These are the same as today. Three things change:

- 80 mel bands, not 128. The filterbank is librosa's Slaney filterbank, which `frontend.npz`
  matches exactly (checked: maximum difference 0.0).
- The signal is padded by reflection (`n_fft/2` on each side), not with zeros. The frame count
  is `len / hop + 1`.
- **Per-feature normalisation:** each mel band gets its mean subtracted and is divided by its
  standard deviation over the utterance (n−1 denominator) plus 1e-5.

The 2.0 path is deleted, not kept behind a flag.

Test: features of a fixed clip match `edge_onnx.Frontend` within 1e-4, from a small fixture
checked in under `tests/`.

### 2. Recogniser (`src/asr.rs`)

**Model I/O:**
- encoder: `audio_signal [1, 80, T]` and `length` in; `outputs [1, 256, T']` and
  `encoded_lengths` out. There is no prompt input.
- decoder_joint: `encoder_outputs [B, 256, 1]`, `targets [B, 1]`, `target_length [B]`, and
  states `[1, B, 640]` ×2 in; `outputs [B, 1, 1, 2054]` and new states out. The 2054 values
  are 2049 token logits (2048 pieces plus blank at 2048) and 5 duration logits for durations
  [0, 1, 2, 3, 4].

**Tokens:** read at load time from the downloaded `tokenizer.model`. A minimal protobuf reader
takes the pieces of `ModelProto` (field 1: piece string, score, type). This avoids shipping any
part of the model inside the MIT-licensed binary (see §5). `▁` marks a word start, as today.

**Greedy TDT** follows NeMo's `GreedyTDTInfer`, as in `edge_onnx.py`:
- token = arg-max of the token logits;
- jump = arg-max of the duration logits;
- at most 10 symbols on one frame;
- a blank with jump 0 ends the frame.

Each emitted token keeps the frame it was emitted on, for pause spacing. The blank bias of the
greedy path (−1.0, or −2.5 for clips under 2 s) is re-tuned in step 0: it was tuned for 2.0.

**Beam search with hotwords** (only if step 0 keeps it):
- Each hypothesis carries its frame `t`. A step takes every live hypothesis at the smallest
  `t` and expands them in one batched decoder call.
- **Scores:** log-softmax over the token part and over the duration part, added.
- **Blank:** the best duration ≥ 1 moves the hypothesis to `t + d`.
- **Each of the top `beam` tokens:** the hypothesis emits it, with its best duration (0
  included). If `d = 0` it stays on `t`, at most 10 symbols per frame.
- **Hotword bonus** and its withdrawal on a failed match: as today (`Hotwords::advance`, `pending`).
- **Merge and prune:** hypotheses with the same tokens at the same `t` are merged by log-add.
  Pruning is per `t`, to `beam` plus `reserve` (by plain score), as in `merge_and_prune`.
- **End:** a hypothesis at `t ≥ T` is finished. Search stops when none are live. The final list
  is best first, after removing any unfinished hotword.

**Readings for glow:** the same four as today:
- best by plain score;
- beam #2;
- beam #3;
- greedy.

The greedy reading rides along with the beam where the token prefix matches, as today. With
TDT, the greedy and beam hypotheses only line up when they sit on the same frame. If step 0
shows that riding along saves little, greedy runs on its own; it is a cheap pass with this
model. The CTC reading is added if step 0 keeps it.

As built: where no beam row on its frame has its pieces, greedy's step is one extra row, on
its own frame, in the beam's next call. The fp32 decoder gives each row the same outputs, bit
for bit, in any batch (checked on batches of 1 to 9), so no text changes; with the int8
decoder an extra row did change the text. On the 60 tech clips, greedy's own decoder calls
went from 1,730 to 4.

**CTC reading:** the CTC head is one 1×1 convolution, 256 → 2049. Its weights are cut out of
`ctc.onnx` into `ctc_head.onnx`, a graph of about 2 MB that takes the encoder output. This runs
the encoder once instead of twice, as running `ctc.onnx` whole would. Step 0 checks that this
gives the same logits as the full graph.

**Settings:**
- "Thai + English" off ("Thai only") keeps today's meaning: greedy decoding, no vocabulary
  boosting. The model has no language prompt any more.
- The beam path runs when the vocabulary is non-empty, mixed English is on, and the clip is
  2 s or longer, as today.

**Unchanged:**
- `transcribe` and `transcribe_readings` keep their signatures.
- So do `Pipeline`, `app.rs` callers, `nbest`, `batch` and `glow`.
- `transcribe` stays byte-identical to `transcribe_readings(..).text`.

### 3. Model files, download and moving off 2.0 (`src/model.rs`, `src/app.rs`, `src/main.rs`)

**Folder:** `<data dir>/poodpim/openthai2.1-asr-edge` (macOS: Application Support, Windows:
`%APPDATA%`). `POODPIM_MODEL_DIR` still overrides it.

**Files, pinned to one Hugging Face revision, each checked by SHA-256:**
- `encoder.onnx` (115 MB), `decoder_joint.onnx` (26 MB);
- `tokenizer.model`, `meta.json`, `LICENSE` and `NOTICE`.

`ctc.onnx` (117 MB) is never downloaded. If the CTC reading is kept, `ctc_head.onnx` is cut from
it once, on this Mac. PoodPim's GitHub release then hosts it under the same terms as the int8
files below.

**If int8 wins in step 0:**
- PoodPim's GitHub release `model-openthai21-edge-int8-1` holds a zip with the int8
  `encoder.int8.onnx`, `decoder_joint.int8.onnx`, `ctc_head.onnx` (if used), `LICENSE`,
  `NOTICE`, and a `CHANGES.md`.
- `CHANGES.md` states what was converted and how, and includes the sentence the licence
  requires: "Built on OpenThai2.1 ASR Edge by iApp Technology, released under the OpenThai
  Community License 1.0."
- The tokenizer, LICENSE and NOTICE still come from Hugging Face.

**Moving off 2.0:**
- **Starting a version with 2.1 when only 2.0 is on disk:** the app shows the model-needed
  state and downloads 2.1 through the existing download flow and progress.
  - The text of the download prompt changes to the new size.
  - The prompt also gets one line about the licence: "โมเดลใช้ OpenThai Community License 1.0:
    ใช้ฟรี ยกเว้นองค์กรรายได้เกิน 10 ล้านดอลลาร์ต่อปีที่ใช้เชิงพาณิชย์ ต้องขอ Enterprise License
    จาก iApp".
- **After 2.1 loads successfully once:** the app deletes the known 2.0 files in the old
  `openthai-asr` folder, and then the folder if it is empty.
  - The 2.0 files are `encoder.int8.onnx`, `encoder.int8.onnx.data`, `decoder_joint.onnx`,
    `decoder_joint.int8.onnx`, `tokens.txt`, the zip, the old fp32 files and partial downloads.
  - It deletes by name, and never follows a link to delete what it points at; it deletes the
    files inside the link's target folder instead.
  - **Windows:** a file still open there can't be deleted, so a failed delete is retried at
    the next start. The app marks this with a `.remove-2.0` file in the data folder.
- **Old 2.0 code paths are removed:** the fp32 → int8 upgrade offer (`offer_model_upgrade`),
  `download_decoder_int8`, and the 2.0 file list.
- **Uninstall:** asks about deleting the model with the new size. It deletes both folders.

**This Mac:** before installing the first local build of this branch, copy 2.0's folder into
`asr-eval` (`asr-eval/models/openthai2.0-int8`), because the eval tools still read it.

### 4. Glowing words

`glow.rs`, the pill and Recent menu don't change. They get their readings from §2.

Budget: dictation with readings may cost at most 5% more time per part than without, as
before. It is measured on the tech clips with `POODPIM_TIMING`.

Measured (`glow` against `batch`, medians of 3, two rounds): +2.7–4.0% decode time and
+1.6–1.7% wall time. With greedy's steps in calls of their own it was +13.8–14.6% and
+8.6–9.4%.

### 5. Licence and documents

- **PoodPim's code stays MIT** (`LICENSE`). The binary contains no part of the model: tokens
  are read from the downloaded `tokenizer.model`.
- **The model is under the OpenThai Community License 1.0**, received from iApp's Hugging Face
  repository. Its `LICENSE` and `NOTICE` are downloaded into the model folder.
- **README.md, README.th.md and `docs/how-it-works.md`:**
  - the model is now 2.1 Edge, with the new sizes;
  - the licence section: code MIT; model OCL 1.0 with the USD 10 million line and the
    Enterprise License contact;
  - the "powered by" badge and links point to 2.1.
- **THIRD-PARTY-NOTICES:** regenerated by `scripts/make-notices.sh` if the crate set changes
  (a protobuf reader is written by hand, so it should not).
- **The download prompt** carries the licence line in §3.

### 6. Team server (`deploy/lambda`)

The Lambda image uses the same `asr.rs`. `setup.sh`, the S3 model prefix and the README move
to the 2.1 files (`openthai21-edge/`). Running the model for a team is that team's use under
licence §4.5. The README says so in one line.

### 7. Windows

- §1–§3 are shared code. The only Windows-specific parts are the `%APPDATA%` path (already
  handled) and the delayed delete in §3.
- Built with `scripts/package-windows.sh` on this Mac. Unit tests run on macOS.
- A dictation test on a Windows PC by the user is part of the release check. It can't run here.

### 8. Threads, locks, callbacks

- No new threads, locks or callbacks. Decoding stays in the recogniser worker.
- The 2.0 cleanup runs on the existing load-finished event, on the event loop, as file
  deletes only.
- The download uses the existing flow.

## Testing

- **Unit:**
  - features vs the fixture;
  - the protobuf token reader on `tokenizer.model` gives 2048 pieces that match SentencePiece;
  - greedy TDT on 3 fixture clips gives `edge_onnx.py`'s text, where the model files are
    present (ignored test, like the existing model tests);
  - beam search: same-text merge, per-frame prune, reserve;
  - the 2.0 cleanup deletes only known names, keeps unknown files, and doesn't follow links.
- **Measurement on this Mac:**
  - CER on the user's recordings, tech and BA, with `batch` and the app's postprocessing:
    within 0.3 points of step 0's prototype numbers;
  - time per clip;
  - peak RAM;
  - idle CPU (`ps`, three times).
- **Manual on this Mac:**
  - the end-to-end run from 2026-12-05: dictation into TextEdit, the pill, Recent picks, the
    remember dialog, Secure Input;
  - the first-run download from a clean data folder;
  - moving off 2.0 from a folder holding 2.0.
- **Windows:** the user installs the build and dictates once; the 2.0 cleanup runs on a PC
  that had 2.0.

## Decisions

From step 0, 2026-12-06. The numbers are in `asr-eval/lab/ot21/RESULTS.md`, given as CER on mine / tech / BA after the app's postprocessing.

- **Boosting: kept.**
  - Settings: beam 6, reserve 2, bonus **1.0** (was 2.0), no emit bonus (`POODPIM_BEAM_BLANK_BIAS` default 0, was −0.5).
  - Greedy (bias 0) gives 13.71 / 23.86 / 24.71; the beam gives 10.73 / 23.65 / 24.69.
  - Bonus 2.0 pulls in terms that weren't said: 13.23 / 25.14 / 26.76.
- **Precision: fp32.**
  - The beam passes in int8 (9.06 / 23.23 / 25.08), but greedy on mine is 1.55 points worse than fp32 (13.23 → 14.78), over the 0.5 limit.
  - The app downloads `encoder.onnx` and `decoder_joint.onnx` from iApp's pinned revision `783ff111a86527de0997a4ab9293a4b5fec84096`, 141 MB in all.
  - §3's PoodPim model release (`model-openthai21-edge-int8-1`) is not made.
- **CTC reading: not in glow.**
  - Catches go up (tech 21 → 35%), but precision drops 5 points on tech and 13 on mine. The limit is 3.
  - `ctc_head.onnx` is not shipped.
- **Greedy blank bias: −1.5.**
  - Greedy CER: 13.23 / 24.85 / 25.51 at −1.5, against 13.71 / 23.86 / 24.71 at 0. −1.5 is the lowest on mine; the spread on mine is under 0.6.
  - Used for the greedy reading among the alternatives and for greedy without beam. Clips under 2 s keep −2.5.

## Out of scope

- Streaming or live captions (iApp's 2.1 Streaming model).
- Keeping 2.0 selectable.
- Retuning `corrections.txt` or adding the generated transliteration list (measured
  2026-12-06: no CER gain, casing and data errors). A curated list is separate work.
