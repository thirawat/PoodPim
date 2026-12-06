# OpenThai2.1 ASR Edge in the App Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** PoodPim's Rust app and its Lambda server move from OpenThai2.0 ASR Streaming to OpenThai2.1 ASR Edge. They get the same output as the verified Python prototype, and 2.0's files are removed once 2.1 works.

**Architecture:** The front end (`features.rs`) moves to 80 mels with reflect padding and per-band normalisation. Tokens are read from the downloaded `tokenizer.model` (new `tokenizer.rs`). `asr.rs` replaces RNN-T decoding with TDT: greedy is a `Rider` state machine that rides along with the beam rows when they match, and the beam is a port of `ot21._beam`. `model.rs` downloads iApp's fp32 files from the pinned revision and deletes 2.0's files by name after 2.1 loads. The app, CLI, docs, Lambda and packaging follow.

**Tech Stack:** Rust 2024, `ort` 2.0.0-rc.15 (ONNX Runtime), `realfft`, `sha2` (dev and desktop), `ureq`. The reference is the Python prototype in `/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21/` and its venv (`.venv/bin/python -I`).

**Spec:** `docs/superpowers/specs/2026-12-06-openthai21-edge-design.md`. Its "Decisions" section overrides the rest: fp32 straight from iApp's revision `783ff111a86527de0997a4ab9293a4b5fec84096`, no PoodPim model release, no CTC reading, beam 6 / reserve 2 / bonus 1.0 / beam blank bias 0, greedy blank bias −1.5 (−2.5 under 2 s).

---

## Findings (spec vs code, and what the spec missed)

Each finding is handled in the task named.

1. **The files are in a subfolder on Hugging Face.** The model files are under `onnx/` in iApp's repo, and `LICENSE` and `NOTICE` are at the top (checked with the HF tree API at the pinned revision). The spec lists them flat. Each download entry therefore has a local name and a repo path. All six SHA-256s and sizes were checked against `asr-eval/models/openthai2.1-edge/SHA256SUMS` and against fresh downloads. → Task 7.
2. **2.0 and 2.1 share file names** (`decoder_joint.onnx`, `LICENSE`). The 2.0 cleanup must never run on the folder in use. It is skipped when the old folder is the current model folder. The app also skips it whenever `POODPIM_MODEL_DIR` is set: otherwise a dev or eval run on this Mac would delete the installed app's 2.0 folder. → Task 7.
3. **The encoder output layout changed.** 2.0 gave `[1, T, 1024]`, frame-major. 2.1 gives `outputs [1, 256, T']`, channel-major, so it must be transposed before frames are sliced. The spec gives the shape but not this consequence. → Task 3.
4. **Piece 0 of the tokenizer is `<unk>`** (type UNKNOWN). The other 2047 pieces are normal, there are no byte pieces, the normaliser is identity, and blank = 2048 = the piece count. The reader turns non-text pieces into `""`; SentencePiece's own decode would write ` ⁇ `. Joining the pieces and turning `▁` into a space equals `sp.decode`: checked on 2,000 random id sequences. → Task 2.
5. **The live Lambda would break.** Every existing deployment, including `thocr-asr` (the team server), points `POODPIM_MODEL_S3`/`THOCR_MODEL_S3` and its IAM policy at the 2.0 prefix. A 2.1 image deployed with `deploy.sh` would fail on every cold start. The spec only covers `setup.sh`. → Task 10: `deploy.sh` moves a function to the new prefix and is run on the team server only when the user says so; `add-int8-decoder.sh` is replaced by `upload-model.sh`.
6. **Uninstall keeps the wrong folder.** When the user keeps the model, Windows uninstall (`update.rs`) and `uninstall.sh` keep the folder named `openthai-asr`. They now keep `openthai2.1-asr-edge`. The 2.0 folder is always removed, because no 2.1 version can use it. → Task 8.
7. **Settings skips the licence.** The Settings window's Download button starts the download without the prompt, so a user who downloads from there would never see the licence line. The line goes into that row's hint too. → Task 8.
8. **"Thai + English" off has nothing left to switch.** With 2.0 it chose the Thai-only language prompt. 2.1 has no prompt, so off now means only greedy decoding without the vocabulary (spec §2). The hint "ปิด = ภาษาไทยอย่างเดียว" promises something 2.1 cannot do, and is reworded. **The user should confirm this wording.** → Task 8.
9. **Upgraders see the wrong first line.** A user moving from 2.0 would see "ยังไม่มีโมเดลถอดเสียงในเครื่องนี้" (no model on this computer). When 2.0's files are present, the prompt says instead that PoodPim moved to a smaller model and will delete the old one. → Tasks 7 and 8 (`model::has_old_model`).
10. **The model licence is wrong in two places.** `THIRD-PARTY-NOTICES.txt` and `scripts/make-notices.sh` say the model is under OpenMDW-1.1, and so do both READMEs. → Task 9 regenerates the notices with `make-notices.sh`, since cargo-about 0.9.3 is installed. The crate set does not change: `zip` stays, because `update.rs` uses it on Windows.
11. **2.0 sizes outside the spec's list.** "1 GB", "2.4 GB", "~0.75 GB" and "~3 GB" also appear in `assets/settings.html`, `scripts/share/install-th*.txt`, `config.rs`, the file-job prompts in `app.rs` and `uninstall.sh`. → Tasks 8 and 9.
12. **Pause spacing was tuned on 2.0.** `PAUSE_FRAMES = 8` and the 160 ms emission lag in `silence_between` fit 2.0's timing. TDT emits on different frames, and CER ignores spaces, so no automated check covers this. It is not retuned here (out of scope); Task 13 adds a manual check.
13. **Decoder threads.** 2.0's large decoder used `min(cores, 4)` threads. iApp's runtime and the prototype give 2.1's small decoder 1 thread. The default becomes 1, and Task 12 measures 4 against it with a rule for switching back.
14. **The Rider needs its own frame.** In TDT each hypothesis is on its own frame, and 2.0's per-frame loop (`BEAM_SYMBOLS_PER_FRAME = 3`, `start_frame`, `waiting`) goes away. The Rider now carries its frame `t`. It rides when a beam row on that frame has the same pieces, and before each beam step it catches up alone with `ride_until`. → Tasks 4 and 5.
15. **The 2.0 int8 tooling stays.** `tools/quantize-decoder.py` and the GitHub release `model-decoder-int8-1` are kept: older app versions still download from that release, and it must never be deleted.
16. **One eval script reads the app's 2.0 folder.** `asr-eval/lab/loop/make_loop.py` reads `…/poodpim/openthai-asr`. After the local install deletes that folder, point it at `asr-eval/models/openthai2.0-int8`. → Task 13 (outside the repo).
17. **Task order changed.** Decoder I/O (listed as task 5) comes before greedy and beam (tasks 3 and 4), because both call it. The env defaults (bonus 1.0, beam blank bias 0) are set in the beam task, so the beam is never committed with 2.0's settings; Task 8 checks them.
18. **The greedy test uses WAV copies, not m4a.** The ignored greedy test reads asr-eval's 16 kHz WAV copies of the user's recordings (`clips-mine/*.wav`), which are what the prototype read. Rust's m4a decoding can flip borderline words compared with ffmpeg's WAV. The expected texts stay in asr-eval and are not committed: `tests/audio/*.m4a` and `refs.txt` are untracked (the user's own voice).
19. **Lambda memory** is set to 4096 MB, sized for 2.0 (about 2.1 GB used). It is probably too large now, but it is not changed until it has been measured.
20. **No version bump here.** Versions and RCs follow the release flow, and only when the user says so.

## File map

| File | Change | Responsible for |
|---|---|---|
| `src/features.rs` | modify (rewrite) | 80-mel log-mel, reflect padding, per-feature normalisation |
| `tests/fixtures/ot21-features.f32` | create (6.7 KB) | `edge_onnx.Frontend` output for a fixed 0.2 s signal |
| `src/tokenizer.rs` | create | minimal protobuf reader: the pieces of `tokenizer.model` |
| `src/lib.rs` | modify | `pub mod tokenizer`, crate doc |
| `src/asr.rs` | modify (most of it) | 2.1 I/O (`Step`, `run_step`, `frames_major`), greedy TDT `Rider`, TDT beam (`Hyp`, `merge`, `prune`, `beam_search`), settings |
| `src/model.rs` | modify (rewrite) | 2.1 files and download, folder `openthai2.1-asr-edge`, 2.0 cleanup (`remove_old_model`, `.remove-2.0`), `SIZE_TEXT`, `progress_text` |
| `src/config.rs` | modify | drop `model_upgrade_declined`, fix comments |
| `src/app.rs` | modify | remove the fp32/int8 upgrade code, run the 2.0 cleanup, download prompt with licence line, sizes, uninstall |
| `src/main.rs` | modify | help text, Windows uninstall, download progress |
| `src/update.rs` | modify | Windows uninstall keeps `openthai2.1-asr-edge` |
| `src/bin/poodpim-lambda.rs` | modify | doc comment (S3 prefix) |
| `uninstall.sh` | modify | keep or delete the 2.1 folder; always delete the 2.0 one |
| `assets/settings.html` | modify | download size, licence, Thai + English hint, free-memory hint |
| `README.md`, `README.th.md`, `docs/how-it-works.md` | modify | 2.1, sizes, OCL 1.0 licence, badge link |
| `scripts/make-notices.sh`, `THIRD-PARTY-NOTICES.txt` | modify, regenerate | model licence line |
| `scripts/share/install-th.txt`, `scripts/share/install-th-windows.txt` | modify | sizes |
| `deploy/lambda/upload-model.sh` | create | fetch the 2.1 files, check the SHA-256s, upload to S3 |
| `deploy/lambda/add-int8-decoder.sh` | delete | 2.0's int8 decoder |
| `deploy/lambda/setup.sh`, `deploy.sh`, `teardown.sh`, `README.md` | modify | prefix `openthai21-edge/`, moving a function, licence §4.5 |
| `/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21/rust_batch.py` | create (outside the repo) | runs `poodpim batch`/`glow` on the three sets for `score.py` |

Unchanged (the spec keeps them as they are): `hotwords.rs` (trie, bonus, `pending`), `glow.rs`, `corrections.rs`, `numbers.rs`, `pipeline.rs`, `segment.rs`, `filejob.rs`, `overlay.rs`, live typing, and in `asr.rs` `Readings`, `alternatives`, `detokenize`, the pause spacing and the `environment()` singleton. `scripts/package-windows.sh` and `scripts/package-macos.sh` need no change (Task 11).

**Project rule, for every task:** no new threads, locks or callbacks, and no callback loops or deadlocks. Each task that touches the decoder or the app flow says how it keeps to this.

---

### Task 1: Features: 80 mels, reflect padding, per-feature normalisation

**Files:**
- Create: `tests/fixtures/ot21-features.f32`
- Modify: `src/features.rs` (whole file)

Threads, locks, callbacks: none. `log_mel` stays a pure function, with the same signature, called on the recogniser worker as before.

- [ ] **Step 1: Write the fixture from iApp's `Frontend`**

Run from the repo root. It writes 80 × 21 little-endian f32 values (6,720 bytes) for 0.2 s of integer LCG noise on a 400 Hz square wave. The signal is exact in both languages.

```bash
cd /Volumes/TEN-SSD/Mac-Offload/work/my/thocr && mkdir -p tests/fixtures && \
/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21/.venv/bin/python -I - "$PWD/tests/fixtures/ot21-features.f32" <<'PY'
import json, sys
import numpy as np
sys.path.insert(0, "/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21/iapp")
from edge_onnx import Frontend
M = "/Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.1-edge"
fe = Frontend(M, json.load(open(M + "/meta.json")))
state, x = 12345, []
for i in range(3200):
    state = (state * 1103515245 + 12345) & 0xFFFFFFFF
    noise = (state >> 16) % 2001 - 1000
    square = 3000 if (i // 20) % 2 == 0 else -3000
    x.append((noise + square) / 32768.0)
f = fe(np.array(x, dtype=np.float32))
assert f.shape == (1, 80, 21), f.shape
f[0].astype("<f4").tofile(sys.argv[1])
print(f.shape, f.dtype, float(f.min()), float(f.max()))
PY
ls -l tests/fixtures/ot21-features.f32
```

Expected: `(1, 80, 21) float32 -4.208484172821045 3.61232590675354`, and the file is 6720 bytes.

- [ ] **Step 2: Write the failing tests**

Replace the end of `src/features.rs` (after `log_mel`) by adding this test module:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    /// The signal tests/fixtures/ot21-features.f32 was made from: 0.2 s of LCG noise on a
    /// 400 Hz square wave, in integers, so it is exactly the same in Python and Rust.
    fn test_signal() -> Vec<f32> {
        let mut state: u32 = 12345;
        (0..3200)
            .map(|i| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let noise = ((state >> 16) % 2001) as i32 - 1000;
                let square = if (i / 20) % 2 == 0 { 3000 } else { -3000 };
                (noise + square) as f32 / 32768.0
            })
            .collect()
    }

    #[test]
    fn reflect_mirrors_without_repeating_the_edge() {
        // numpy: np.pad([0, 1, 2, 3, 4], 3, mode="reflect") = [3 2 1 0 1 2 3 4 3 2 1]
        let got: Vec<usize> = (-3..8).map(|i| reflect(i, 5)).collect();
        assert_eq!(got, [3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1]);
    }

    #[test]
    fn matches_iapps_frontend() {
        let want: Vec<f32> = include_bytes!("../tests/fixtures/ot21-features.f32")
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let (got, t) = log_mel(&test_signal());
        assert_eq!((t, got.len()), (21, want.len()));
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "largest difference from edge_onnx.Frontend: {worst}");
    }

    #[test]
    fn each_band_is_normalised() {
        let (f, t) = log_mel(&test_signal());
        for m in 0..N_MELS {
            let mean = f[m * t..(m + 1) * t].iter().sum::<f32>() / t as f32;
            assert!(mean.abs() < 1e-4, "band {m}: mean {mean}");
        }
    }
}
```

- [ ] **Step 3: Run them to see them fail**

Run: `cargo test --lib features::tests`
Expected: FAIL. It does not compile (`cannot find function reflect`). With a stub `reflect` it would still fail on `assertion left == right failed: (21, 2688) vs (21, 1680)`.

- [ ] **Step 4: Replace `src/features.rs` above the tests with the 2.1 front end**

```rust
//! Log-mel features matching NeMo's AudioToMelSpectrogramPreprocessor as OpenThai2.1 ASR Edge
//! uses it (iApp's edge_onnx.py `Frontend`): 16 kHz, pre-emphasis 0.97, the signal padded by
//! reflection (n_fft/2 on each side), a 25 ms symmetric Hann window centred in n_fft 512, 10 ms
//! hop, power spectrum, 80 Slaney mel filters, log(x + 2^-24), then each mel band normalised
//! over the utterance (mean subtracted, divided by its standard deviation (n−1) plus 1e-5).

use std::sync::OnceLock;

use realfft::RealFftPlanner;

pub const SAMPLE_RATE: u32 = 16_000;
const N_FFT: usize = 512;
const WIN_LENGTH: usize = 400;
const HOP_LENGTH: usize = 160;
pub const N_MELS: usize = 80;
const N_BINS: usize = N_FFT / 2 + 1;
const PREEMPH: f64 = 0.97;
const LOG_GUARD: f64 = 5.960_464_477_539_063e-8; // 2^-24
/// Added to each band's standard deviation (NeMo's normalize_batch, "per_feature").
const STD_GUARD: f64 = 1e-5;

fn hz_to_mel(f: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() / logstep
    } else {
        f / f_sp
    }
}

fn mel_to_hz(m: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if m >= min_log_mel {
        min_log_hz * (logstep * (m - min_log_mel)).exp()
    } else {
        f_sp * m
    }
}

/// librosa.filters.mel(sr=16000, n_fft=512, n_mels=80, htk=False, norm="slaney"), row-major
/// [N_MELS][N_BINS]: the `fb` in iApp's frontend.npz (within 1.6e-9).
fn mel_filterbank() -> &'static [f64] {
    static FB: OnceLock<Vec<f64>> = OnceLock::new();
    FB.get_or_init(|| {
        let sr = SAMPLE_RATE as f64;
        let fftfreqs: Vec<f64> = (0..N_BINS).map(|i| i as f64 * (sr / 2.0) / (N_BINS - 1) as f64).collect();
        let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(sr / 2.0));
        let mel_f: Vec<f64> = (0..N_MELS + 2)
            .map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (N_MELS + 1) as f64))
            .collect();
        let mut w = vec![0.0; N_MELS * N_BINS];
        for m in 0..N_MELS {
            let enorm = 2.0 / (mel_f[m + 2] - mel_f[m]);
            for (k, &f) in fftfreqs.iter().enumerate() {
                let lower = (f - mel_f[m]) / (mel_f[m + 1] - mel_f[m]);
                let upper = (mel_f[m + 2] - f) / (mel_f[m + 2] - mel_f[m + 1]);
                w[m * N_BINS + k] = lower.min(upper).max(0.0) * enorm;
            }
        }
        w
    })
}

/// torch.hann_window(400, periodic=False) zero-padded and centred in n_fft, as torch.stft does.
fn window() -> &'static [f64] {
    static W: OnceLock<Vec<f64>> = OnceLock::new();
    W.get_or_init(|| {
        let left = (N_FFT - WIN_LENGTH) / 2;
        let mut w = vec![0.0; N_FFT];
        for i in 0..WIN_LENGTH {
            w[left + i] = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (WIN_LENGTH - 1) as f64).cos();
        }
        w
    })
}

/// numpy's "reflect" padding: the sample of a signal of `n` samples at index `i` (negative or
/// past the end), mirrored at the ends without repeating the edge sample, as often as needed.
fn reflect(i: isize, n: usize) -> usize {
    if n < 2 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    let i = i.rem_euclid(period);
    if i >= n as isize { (period - i) as usize } else { i as usize }
}

/// Returns (features in [N_MELS][T] row-major order, T), T = samples / HOP_LENGTH + 1.
pub fn log_mel(audio: &[f32]) -> (Vec<f32>, usize) {
    if audio.is_empty() {
        return (Vec::new(), 0);
    }
    let n = audio.len();
    // Pre-emphasis, then reflection padding of the result (edge_onnx.py does it in that order).
    let emph: Vec<f64> =
        std::iter::once(audio[0] as f64).chain(audio.windows(2).map(|w| w[1] as f64 - PREEMPH * w[0] as f64)).collect();
    let pad = N_FFT / 2;
    let x: Vec<f64> = (0..n + 2 * pad).map(|j| emph[reflect(j as isize - pad as isize, n)]).collect();
    let n_frames = n / HOP_LENGTH + 1;

    let mut planner = RealFftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let mut input = fft.make_input_vec();
    let mut spectrum = fft.make_output_vec();
    let win = window();
    let fb = mel_filterbank();
    let mut power = vec![0.0f64; N_BINS];
    let mut mel = vec![0.0f64; N_MELS * n_frames];

    for t in 0..n_frames {
        let start = t * HOP_LENGTH;
        for i in 0..N_FFT {
            input[i] = x[start + i] * win[i];
        }
        fft.process(&mut input, &mut spectrum).expect("fft");
        for (p, c) in power.iter_mut().zip(spectrum.iter()) {
            *p = c.re * c.re + c.im * c.im;
        }
        for m in 0..N_MELS {
            let row = &fb[m * N_BINS..(m + 1) * N_BINS];
            let e: f64 = row.iter().zip(power.iter()).map(|(a, b)| a * b).sum();
            mel[m * n_frames + t] = (e + LOG_GUARD).ln();
        }
    }

    // Per-feature normalisation over the utterance.
    let mut out = vec![0.0f32; N_MELS * n_frames];
    let denom = n_frames.saturating_sub(1).max(1) as f64;
    for m in 0..N_MELS {
        let row = &mel[m * n_frames..(m + 1) * n_frames];
        let mean = row.iter().sum::<f64>() / n_frames as f64;
        let std = (row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / denom).sqrt() + STD_GUARD;
        for (o, v) in out[m * n_frames..(m + 1) * n_frames].iter_mut().zip(row) {
            *o = ((v - mean) / std) as f32;
        }
    }
    (out, n_frames)
}
```

The 2.0 path (128 mels, zero padding, no normalisation) is gone, with no flag. (A numpy replica of exactly this algorithm differs from the fixture by at most 1.4e-5.)

- [ ] **Step 5: Run the tests to see them pass, then the whole suite and clippy**

Run: `cargo test --lib features::tests`
Expected: `test result: ok. 3 passed; 0 failed`

Run: `cargo test && cargo clippy --all-targets -- -D warnings`
Expected: all tests pass (the ignored ones stay ignored) and clippy prints no warnings. `asr.rs` still compiles: it only uses `N_MELS` for the encoder input shape.

- [ ] **Step 6: Commit**

```bash
git add src/features.rs tests/fixtures/ot21-features.f32
git commit -m "$(cat <<'EOF'
features: 80 mels, reflect padding and per-band normalisation (OpenThai2.1)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 2: Token list from `tokenizer.model`

**Files:**
- Create: `src/tokenizer.rs`
- Modify: `src/lib.rs`

Threads, locks, callbacks: none. This is a pure function, called once when the model loads.

- [ ] **Step 1: Get SentencePiece's reference (hash of the piece list)**

The test compares against a hash, so no part of the model is committed to the MIT repository.

```bash
/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21/.venv/bin/python -I - <<'PY'
import hashlib, sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file="/Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.1-edge/tokenizer.model")
P = ["" if sp.is_unknown(i) or sp.is_control(i) or sp.is_unused(i) else sp.id_to_piece(i) for i in range(sp.get_piece_size())]
print(len(P), hashlib.sha256("\n".join(P).encode("utf-8")).hexdigest(), repr(P[0]), repr(P[1]), repr(P[6]))
PY
```

Expected: `2048 9cbef0229906d578166bc5f980176807317fd6f43a0eb45eba323e0e74a3a40d '' 'ี่' 'ที่'`

- [ ] **Step 2: Write the failing tests**

Create `src/tokenizer.rs` with only the tests and a stub:

```rust
use anyhow::Result;

pub fn read_pieces(_bytes: &[u8]) -> Result<Vec<String>> {
    anyhow::bail!("not yet")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A protobuf length-delimited field (bodies under 128 bytes).
    fn field(n: u8, body: &[u8]) -> Vec<u8> {
        let mut v = vec![(n << 3) | 2, body.len() as u8];
        v.extend_from_slice(body);
        v
    }

    /// A ModelProto `pieces` entry: piece text, score 1.0 (fixed32), type (varint).
    fn piece(text: &str, kind: u8) -> Vec<u8> {
        let mut p = field(1, text.as_bytes());
        p.extend_from_slice(&[(2 << 3) | 5, 0, 0, 0x80, 0x3f]);
        p.extend_from_slice(&[3 << 3, kind]);
        field(1, &p)
    }

    #[test]
    fn reads_pieces_in_order_and_skips_the_rest() {
        let mut model = piece("<unk>", 2);
        model.extend(piece("\u{2581}\u{0E17}\u{0E35}\u{0E48}", 1));
        model.extend(field(2, &[0x08, 0x96, 0x01])); // trainer_spec, skipped whole
        model.extend(piece("ab", 1));
        assert_eq!(read_pieces(&model).unwrap(), ["", "\u{2581}\u{0E17}\u{0E35}\u{0E48}", "ab"]);
    }

    #[test]
    fn a_cut_short_file_is_an_error() {
        let model = piece("abc", 1);
        assert!(read_pieces(&model[..model.len() - 2]).is_err());
        assert!(read_pieces(&[]).is_err());
    }

    /// The model's pieces equal SentencePiece's (`id_to_piece`, "" for unknown, control and
    /// unused): the SHA-256 of all of them joined by "\n" (plan, Task 2 step 1).
    #[test]
    #[ignore = "needs the OpenThai2.1 model files (POODPIM_OT21_DIR)"]
    fn reads_the_openthai21_tokenizer() {
        use sha2::{Digest, Sha256};
        let dir = std::env::var_os("POODPIM_OT21_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "/Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.1-edge".into());
        let pieces = read_pieces(&std::fs::read(dir.join("tokenizer.model")).unwrap()).unwrap();
        assert_eq!(pieces.len(), 2048);
        assert_eq!(pieces[0], "");
        assert_eq!(pieces[1], "\u{0E35}\u{0E48}");
        assert_eq!(pieces[6], "\u{0E17}\u{0E35}\u{0E48}");
        let sha: String = Sha256::digest(pieces.join("\n").as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(sha, "9cbef0229906d578166bc5f980176807317fd6f43a0eb45eba323e0e74a3a40d");
    }
}
```

In `src/lib.rs`, add `pub mod tokenizer;` after `pub mod segment;`, and change the first doc line to:

```rust
//! poodpim: Thai speech-to-text with iapp/OpenThai2.1-ASR-Edge.
```

- [ ] **Step 3: Run them to see them fail**

Run: `cargo test --lib tokenizer::tests`
Expected: FAIL. `reads_pieces_in_order_and_skips_the_rest` panics on `called Result::unwrap() on an Err value: not yet`, and `a_cut_short_file_is_an_error` passes by accident.

- [ ] **Step 4: Implement the reader (replace the stub; keep the tests)**

```rust
//! The pieces of a SentencePiece model (`tokenizer.model`), read when the model loads, so that
//! no part of the model is built into PoodPim (its code is MIT, the model isn't).
//!
//! The file is a protobuf `ModelProto`. Only its field 1 (`pieces`, repeated) is read, and of
//! each `SentencePiece` only field 1 (`piece`, the text) and field 3 (`type`). Everything else
//! is skipped by its wire type.

use anyhow::{Result, anyhow, bail};

/// SentencePiece types whose text isn't text: UNKNOWN (2), CONTROL (3), UNUSED (5).
const NOT_TEXT: [u64; 3] = [2, 3, 5];

/// The pieces in id order; pieces that aren't text (`<unk>`, `<s>`, `</s>`) are "".
pub fn read_pieces(bytes: &[u8]) -> Result<Vec<String>> {
    let mut pieces = Vec::new();
    let mut r = Reader { buf: bytes, pos: 0 };
    while !r.done() {
        let (field, wire) = r.key()?;
        if field == 1 && wire == 2 {
            pieces.push(read_piece(r.bytes()?)?);
        } else {
            r.skip(wire)?;
        }
    }
    if pieces.is_empty() {
        bail!("no pieces in the tokenizer model");
    }
    Ok(pieces)
}

fn read_piece(bytes: &[u8]) -> Result<String> {
    let mut r = Reader { buf: bytes, pos: 0 };
    let (mut text, mut kind) = (String::new(), 1u64);
    while !r.done() {
        match r.key()? {
            (1, 2) => text = String::from_utf8(r.bytes()?.to_vec()).map_err(|_| anyhow!("a tokenizer piece isn't UTF-8"))?,
            (3, 0) => kind = r.varint()?,
            (_, wire) => r.skip(wire)?,
        }
    }
    Ok(if NOT_TEXT.contains(&kind) { String::new() } else { text })
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn done(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn varint(&mut self) -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = *self.buf.get(self.pos).ok_or_else(|| anyhow!("tokenizer model cut short"))?;
            self.pos += 1;
            v |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        bail!("tokenizer model: a number is too long")
    }

    /// A field's number and wire type.
    fn key(&mut self) -> Result<(u64, u64)> {
        let k = self.varint()?;
        Ok((k >> 3, k & 7))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.buf.len()).ok_or_else(|| anyhow!("tokenizer model cut short"))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    /// A length-delimited field's bytes.
    fn bytes(&mut self) -> Result<&'a [u8]> {
        let n = self.varint()? as usize;
        self.take(n)
    }

    fn skip(&mut self, wire: u64) -> Result<()> {
        match wire {
            0 => self.varint().map(drop),
            1 => self.take(8).map(drop),
            2 => self.bytes().map(drop),
            5 => self.take(4).map(drop),
            _ => bail!("tokenizer model: unsupported wire type {wire}"),
        }
    }
}
```

- [ ] **Step 5: Run the tests to see them pass, the ignored one included**

Run: `cargo test --lib tokenizer::tests && cargo test --lib tokenizer::tests -- --ignored`
Expected: `test result: ok. 2 passed; 0 failed; 1 ignored`, then `test result: ok. 1 passed; 0 failed`.

Run: `cargo clippy --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 6: Commit**

```bash
git add src/tokenizer.rs src/lib.rs
git commit -m "$(cat <<'EOF'
tokenizer: read the pieces of tokenizer.model with a minimal protobuf reader

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 3: Decoder and encoder I/O for OpenThai2.1 (listed as task 5; moved first because greedy and beam call it)

**Files:**
- Modify: `src/asr.rs` (header and constants, `decoder_step` → `Step`/`run_step`/`frames_major`, `load_with`, `encode`, `ride_alone`, `expand`, the `encode` calls in `decode` and `nbest`)
- Modify: `src/model.rs` (three file-name constants only)

Threads, locks, callbacks: none added. All decoder calls stay on the calling thread (the recogniser worker). `run_step` is a plain function; no locks are held.

- [ ] **Step 1: Check the exact I/O names with the Python venv**

```bash
/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21/.venv/bin/python -I -c "
import onnxruntime as ort
d='/Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.1-edge/'
for n in ('encoder.onnx','decoder_joint.onnx'):
    s=ort.InferenceSession(d+n, providers=['CPUExecutionProvider'])
    print(n)
    for x in s.get_inputs(): print('  in ', x.name, x.shape, x.type)
    for x in s.get_outputs(): print('  out', x.name, x.shape, x.type)"
```

Expected (dynamic axis names shortened here):

```
encoder.onnx
  in  audio_signal [B, 80, T] tensor(float)
  in  length [B] tensor(int64)
  out outputs [B, 256, T'] tensor(float)
  out encoded_lengths [B] tensor(int64)
decoder_joint.onnx
  in  encoder_outputs [B, 256, 1] tensor(float)
  in  targets [B, 1] tensor(int32)
  in  target_length [B] tensor(int32)
  in  input_states_1 [1, B, 640] tensor(float)
  in  input_states_2 [1, B, 640] tensor(float)
  out outputs [B, 1, 1, 2054] tensor(float)
  out prednet_lengths [B] tensor(int32)
  out output_states_1 [1, B, 640] tensor(float)
  out output_states_2 [1, B, 640] tensor(float)
```

If a name differs, use the printed one in the code below.

- [ ] **Step 2: Write the failing tests**

Add to the `#[cfg(test)] mod tests` in `src/asr.rs`:

```rust
    fn ot21_dir() -> std::path::PathBuf {
        std::env::var_os("POODPIM_OT21_DIR")
            .map(Into::into)
            .unwrap_or_else(|| "/Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.1-edge".into())
    }

    #[test]
    fn encoder_output_is_read_frame_by_frame() {
        // [1, ENC_DIM, 3], channel-major: the value at (channel c, frame t) is c * 3 + t.
        let data: Vec<f32> = (0..ENC_DIM * 3).map(|i| i as f32).collect();
        let enc = frames_major(&data, 3, 2);
        assert_eq!(enc.len(), 2 * ENC_DIM);
        assert_eq!(&enc[..3], &[0.0, 3.0, 6.0]);
        assert_eq!(&enc[ENC_DIM..ENC_DIM + 3], &[1.0, 4.0, 7.0]);
        assert!(frames_major(&[], 0, 0).is_empty());
    }

    #[test]
    fn a_step_splits_its_rows() {
        let vocab = 3;
        let width = vocab + DURATIONS.len();
        let states: Vec<f32> = (0..2 * STATE_LEN).map(|i| i as f32).collect();
        let s = Step { out: (0..2 * width).map(|i| i as f32).collect(), states_1: states.clone(), states_2: states, vocab };
        assert_eq!(s.tokens(1), &[8.0, 9.0, 10.0]);
        assert_eq!(s.s1(1)[0], STATE_LEN as f32);
        assert_eq!(s.s2(0).len(), STATE_LEN);
    }

    #[test]
    #[ignore = "needs the OpenThai2.1 model files (POODPIM_OT21_DIR)"]
    fn loads_the_openthai21_model() {
        let mut asr = OpenThaiAsr::load_with(&ot21_dir(), false).unwrap();
        assert_eq!((asr.tokens.len(), asr.blank), (2048, 2048));
        let (enc, frames, _) = asr.encode(&vec![0.0; SAMPLE_RATE as usize]).unwrap();
        assert_eq!(frames, 13, "1 s: 101 feature frames, subsampled 8 times");
        assert_eq!(enc.len(), frames * ENC_DIM);
    }
```

- [ ] **Step 3: Run them to see them fail**

Run: `cargo test --lib asr::tests`
Expected: FAIL to compile: `cannot find function frames_major`, `cannot find struct Step`.

- [ ] **Step 4: Add the file-name constants to `src/model.rs`**

Insert after the `use std::path::{Path, PathBuf};` line:

```rust
/// The model files the app loads (OpenThai2.1 ASR Edge).
pub const ENCODER: &str = "encoder.onnx";
pub const DECODER: &str = "decoder_joint.onnx";
pub const TOKENIZER: &str = "tokenizer.model";
```

- [ ] **Step 5: Replace the head of `src/asr.rs` (lines 1–18: doc, uses, `PROMPT_*`, `ENC_DIM`, `STATE_LEN`, `MAX_SYMBOLS_PER_FRAME`)**

```rust
//! iapp/OpenThai2.1-ASR-Edge (ONNX): FastConformer encoder + TDT decoder. The whole utterance
//! is encoded at once, which suits push-to-talk dictation.

use std::path::Path;

use anyhow::{Context, Result, anyhow};
use ort::session::Session;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use ort::value::{Tensor, TensorRef};

use crate::features::{N_MELS, SAMPLE_RATE, log_mel};
use crate::hotwords::Hotwords;

/// Encoder output values per frame (one frame = 80 ms).
const ENC_DIM: usize = 256;
/// One of the decoder's two states, per hypothesis (`input_states_1/2` are [1, B, 640]).
const STATE_LEN: usize = 640;
/// The frames a TDT step moves on by: the last 5 decoder outputs of a row score these.
const DURATIONS: [u32; 5] = [0, 1, 2, 3, 4];
const MAX_SYMBOLS_PER_FRAME: usize = 10;
```

`PAUSE_FRAMES`, `PAUSE_MS`, `silence_between`, `PAUSE`, `PARTICLES`, `starts_with_particle`, `pause_spaces` and `starts_thai_word` are unchanged.

- [ ] **Step 6: Replace `fn decoder_step` (the "One decoder step on silence" function) with `Step`, `run_step` and `frames_major`**

```rust
/// One batched decoder call's result. Row `i` belongs to the hypothesis given as `rows[i]`.
struct Step {
    /// Per row: the token logits (`vocab` of them: the pieces, then blank), then the duration
    /// logits (one per DURATIONS).
    out: Vec<f32>,
    states_1: Vec<f32>,
    states_2: Vec<f32>,
    vocab: usize,
}

impl Step {
    fn width(&self) -> usize {
        self.vocab + DURATIONS.len()
    }

    fn tokens(&self, i: usize) -> &[f32] {
        let w = self.width();
        &self.out[i * w..i * w + self.vocab]
    }

    fn s1(&self, i: usize) -> &[f32] {
        &self.states_1[i * STATE_LEN..(i + 1) * STATE_LEN]
    }

    fn s2(&self, i: usize) -> &[f32] {
        &self.states_2[i * STATE_LEN..(i + 1) * STATE_LEN]
    }
}

/// One decoder call for `rows` hypotheses (last piece, state 1, state 2) on one encoder frame
/// (ENC_DIM values). In: encoder_outputs [B, 256, 1] f32, targets [B, 1] i32, target_length
/// [B] i32, input_states_1/2 [1, B, 640] f32. Out: outputs [B, 1, 1, vocab + 5],
/// prednet_lengths, output_states_1/2 [1, B, 640].
fn run_step(decoder: &mut Session, frame: &[f32], rows: &[(i32, &[f32], &[f32])], vocab: usize) -> Result<Step> {
    let b = rows.len();
    let enc: Vec<f32> = (0..b).flat_map(|_| frame.iter().copied()).collect();
    let targets: Vec<i32> = rows.iter().map(|r| r.0).collect();
    let lengths = vec![1i32; b];
    let s1: Vec<f32> = rows.iter().flat_map(|r| r.1.iter().copied()).collect();
    let s2: Vec<f32> = rows.iter().flat_map(|r| r.2.iter().copied()).collect();
    let res = decoder.run(ort::inputs![
        "encoder_outputs" => TensorRef::from_array_view(([b, ENC_DIM, 1], &enc[..]))?,
        "targets" => TensorRef::from_array_view(([b, 1], &targets[..]))?,
        "target_length" => TensorRef::from_array_view(([b], &lengths[..]))?,
        "input_states_1" => TensorRef::from_array_view(([1, b, STATE_LEN], &s1[..]))?,
        "input_states_2" => TensorRef::from_array_view(([1, b, STATE_LEN], &s2[..]))?,
    ])?;
    let (_, out) = res["outputs"].try_extract_tensor::<f32>()?;
    let (_, o1) = res["output_states_1"].try_extract_tensor::<f32>()?;
    let (_, o2) = res["output_states_2"].try_extract_tensor::<f32>()?;
    let width = vocab + DURATIONS.len();
    if out.len() != b * width || o1.len() != b * STATE_LEN || o2.len() != b * STATE_LEN {
        return Err(anyhow!(
            "{} gave {} values for {b} rows, expected {}: the model files don't belong together",
            crate::model::DECODER,
            out.len(),
            b * width
        ));
    }
    Ok(Step { out: out.to_vec(), states_1: o1.to_vec(), states_2: o2.to_vec(), vocab })
}

/// The encoder's output, [1, ENC_DIM, total] (channel-major), as `frames` rows of ENC_DIM
/// values (frame-major), the layout the decoder steps take their frame from.
fn frames_major(data: &[f32], total: usize, frames: usize) -> Vec<f32> {
    if total == 0 {
        return Vec::new();
    }
    let mut enc = vec![0.0f32; frames * ENC_DIM];
    for (c, channel) in data.chunks_exact(total).take(ENC_DIM).enumerate() {
        for (t, &v) in channel[..frames].iter().enumerate() {
            enc[t * ENC_DIM + c] = v;
        }
    }
    enc
}
```

- [ ] **Step 7: Replace `pub fn load_with` (the whole function)**

```rust
    /// `warm_up`: run the model twice on noise so the first real dictation is fast. Not worth
    /// it when real speech follows straight away (loading again after being freed when idle).
    pub fn load_with(dir: &Path, warm_up: bool) -> Result<Self> {
        let env = environment()?;
        let env_n = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let threads = env_n("POODPIM_ENC_THREADS", cores.min(4));
        // The decoder is a small graph called once per piece: one thread, as in iApp's
        // edge_onnx.py and asr-eval's prototype (lab/ot21).
        let dec_threads = env_n("POODPIM_DEC_THREADS", 1);
        let build = |path: std::path::PathBuf, threads: usize| -> Result<Session> {
            Session::builder(&env)?
                // ort defaults to MaxEfficiency, which on macOS routes the model through CoreML;
                // for OpenThai2.0 that was ~2x slower than plain CPU, so pin it to the CPU.
                .with_auto_device(AutoDevicePolicy::PreferCPU)
                .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::All))
                .and_then(|b| b.with_intra_threads(threads))
                .map_err(|e| anyhow!("{e}"))?
                .commit_from_file(&path)
                .with_context(|| format!("loading {}", path.display()))
        };
        eprintln!("loading {} + {} ({threads}/{dec_threads} threads)", crate::model::ENCODER, crate::model::DECODER);
        let encoder = build(dir.join(crate::model::ENCODER), threads)?;
        let mut decoder = build(dir.join(crate::model::DECODER), dec_threads)?;
        let tokenizer = dir.join(crate::model::TOKENIZER);
        let tokens = crate::tokenizer::read_pieces(&std::fs::read(&tokenizer).with_context(|| format!("reading {}", tokenizer.display()))?)?;
        let blank = tokens.len();
        // One step on silence: the decoder runs on this machine and fits the tokenizer (an
        // error now rather than a wrong transcript later).
        let zeros = vec![0.0f32; STATE_LEN];
        let check = run_step(&mut decoder, &[0.0; ENC_DIM], &[(blank as i32, &zeros[..], &zeros[..])], blank + 1)?;
        if check.out.iter().any(|v| !v.is_finite()) {
            return Err(anyhow!("{} gave non-finite scores", crate::model::DECODER));
        }
        // Tuned on two sets: tools/asr-eval (fast Thai/English tech podcast) and ten dev
        // sentences in a user's own voice. Beam 6 with a 2.0 bonus per hotword piece found the
        // most English terms in that voice (50% vs 39% with beam 4 / 1.5) with fewer wrong
        // Latin words, and more on the podcast (63% vs 59%) at the same CER; beams of 8-12 or
        // bigger bonuses found a few more words but put in more wrong ones. Decoding takes
        // about 1.8x as long as with beam 4. A reserve of 2 (see merge_and_prune) lowered CER
        // on both sets (tech 24.0 -> 23.2%, BA 26.0 -> 24.9%) and found more English words
        // (63.0 -> 65.2%, 50.0 -> 51.2%) at no measurable cost; 3 did worse, and beams of 8 or
        // 12 without it less well. The variables are for re-tuning, not for users.
        let envf = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let beam = env_n("POODPIM_BEAM", 6);
        let bonus = envf("POODPIM_BONUS", 2.0);
        let beam_blank_bias = envf("POODPIM_BEAM_BLANK_BIAS", -0.5);
        let reserve = env_n("POODPIM_BEAM_RESERVE", 2);
        let pause_frames = env_n("POODPIM_PAUSE_FRAMES", PAUSE_FRAMES as usize) as u32;
        let mut asr = Self { _env: env, encoder, decoder, tokens, blank, beam, reserve, bonus, beam_blank_bias, pause_frames };
        // ONNX Runtime is slow on its first runs (allocations, kernel set-up); warm it up
        // so the first real dictation is fast.
        let noise: Vec<f32> = (0..SAMPLE_RATE as usize * 3).map(|i| ((i * 7919 % 1000) as f32 / 1000.0 - 0.5) * 0.01).collect();
        for _ in 0..if warm_up { 2 } else { 0 } {
            asr.transcribe(&noise, true, &Hotwords::default())?;
        }
        Ok(asr)
    }

    /// One decoder call for `rows` on encoder frame `frame` (see `run_step`).
    fn step(&mut self, frame: &[f32], rows: &[(i32, &[f32], &[f32])]) -> Result<Step> {
        run_step(&mut self.decoder, frame, rows, self.blank + 1)
    }
```

(The beam settings block stays as it is until Task 5.)

- [ ] **Step 8: Replace `fn encode`, and fix its two callers**

```rust
    /// Log-mel features through the encoder: (encoded frames, `frames` rows of ENC_DIM values;
    /// frames; time the features took).
    fn encode(&mut self, audio: &[f32]) -> Result<(Vec<f32>, usize, std::time::Duration)> {
        let t_start = std::time::Instant::now();
        let (feats, t) = log_mel(audio);
        let t_mel = t_start.elapsed();
        let enc_out = self.encoder.run(ort::inputs![
            "audio_signal" => Tensor::from_array(([1usize, N_MELS, t], feats))?,
            "length" => Tensor::from_array(([1usize], vec![t as i64]))?,
        ])?;
        let (shape, data) = enc_out["outputs"].try_extract_tensor::<f32>()?;
        let total = shape[2] as usize;
        let frames = total.min(enc_out["encoded_lengths"].try_extract_tensor::<i64>()?.1[0] as usize);
        Ok((frames_major(data, total, frames), frames, t_mel))
    }
```

In `decode`, change `let (encoded, frames, t_mel) = self.encode(audio, mixed_english)?;` to `let (encoded, frames, t_mel) = self.encode(audio)?;`. In `nbest`, change `self.encode(audio, true)?` to `self.encode(audio)?`.

- [ ] **Step 9: Replace `fn ride_alone` and `fn expand` so they call `step`**

These still decode RNN-T style on the token logits. Task 4 replaces greedy and Task 5 replaces the beam; this step only keeps the crate building.

```rust
    /// The rest of `r`'s steps on `frame`, in decoder calls of its own.
    fn ride_alone(&mut self, frame: &[f32], t: u32, r: &mut Rider) -> Result<()> {
        while r.waiting {
            let s = self.step(frame, &[(r.last, &r.s1[..], &r.s2[..])])?;
            r.take(s.tokens(0), self.blank, t, s.s1(0), s.s2(0));
        }
        Ok(())
    }
```

```rust
    /// One decoder call for all `hyps` on `frame`: for each, the blank extension (emitted =
    /// false, same state) and the `beam` best pieces (emitted = true, new state). A `rider` still
    /// waiting on this frame, with the same pieces as one of `hyps`, takes its step from that row.
    #[allow(clippy::too_many_arguments)]
    fn expand(&mut self, frame: &[f32], t: u32, hyps: &[Hyp], beam: usize, blank_bias: f32, hw: &Hotwords, rider: Option<&mut Rider>) -> Result<Vec<(Hyp, bool)>> {
        let rider = rider.filter(|r| r.waiting).and_then(|r| {
            let row = hyps.iter().position(|h| h.last == r.last && h.tokens == r.tokens)?;
            Some((r, row))
        });
        let s = {
            let rows: Vec<(i32, &[f32], &[f32])> = hyps.iter().map(|h| (h.last, &h.s1[..], &h.s2[..])).collect();
            self.step(frame, &rows)?
        };
        if let Some((r, i)) = rider {
            r.take(s.tokens(i), self.blank, t, s.s1(i), s.s2(i));
        }
        let mut out = Vec::with_capacity(hyps.len() * (beam + 1));
        for (i, h) in hyps.iter().enumerate() {
            let logits = s.tokens(i);
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = max + logits.iter().map(|&v| (v - max).exp()).sum::<f32>().ln();
            let mut stay = h.clone();
            stay.score += logits[self.blank] - lse;
            stay.plain += logits[self.blank] - lse;
            out.push((stay, false));
            let mut top: Vec<(usize, f32)> = Vec::with_capacity(beam + 1);
            for (k, &v) in logits.iter().enumerate() {
                if k != self.blank && (top.len() < beam || v > top[top.len() - 1].1) {
                    let pos = top.iter().position(|&(_, x)| v > x).unwrap_or(top.len());
                    top.insert(pos, (k, v));
                    top.truncate(beam);
                }
            }
            for (k, v) in top {
                let (ctx, delta) = hw.advance(h.ctx, &self.tokens[k], self.bonus);
                let mut tokens = h.tokens.clone();
                tokens.push(k);
                let mut frames = h.frames.clone();
                frames.push(t);
                let plain = h.plain + v - lse - blank_bias;
                let score = h.score + v - lse - blank_bias + delta;
                out.push((Hyp { tokens, frames, last: k as i32, s1: s.s1(i).to_vec(), s2: s.s2(i).to_vec(), score, plain, ctx }, true));
            }
        }
        Ok(out)
    }
```

- [ ] **Step 10: Run the tests to see them pass, the ignored load test included**

Run: `cargo test --lib asr::tests`
Expected: `test result: ok. 6 passed; 0 failed; 1 ignored` (the 4 existing tests and the 2 new ones).

Run: `cargo test --lib asr::tests::loads_the_openthai21_model -- --ignored`
Expected: `test result: ok. 1 passed`.

Run: `cargo clippy --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 11: Commit**

```bash
git add src/asr.rs src/model.rs
git commit -m "$(cat <<'EOF'
asr: OpenThai2.1 encoder and decoder I/O, tokens from tokenizer.model

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 4: Greedy TDT, with the Rider (listed as task 3)

**Files:**
- Modify: `src/asr.rs` (`Rider`, `argmax`, blank-bias constants, `Step::durations`, `greedy`, `ride_alone` → `ride_until`, the old beam without its rider, `decode`)

Threads, locks, callbacks: none. The Rider is a plain struct owned by `decode`, and riding along is a function argument, not a callback. `ride_until` only loops over decoder calls on this thread, and it ends: each step either emits (at most MAX_SYMBOLS_PER_FRAME per frame) or moves `t` forward.

- [ ] **Step 1: Write the failing tests**

Add to `mod tests` in `src/asr.rs`:

```rust
    /// One step's logits for 3 pieces + blank (id 3): `best` scores 1, the rest 0; the
    /// duration logits pick DURATIONS[`skip`].
    fn feed(r: &mut Rider, best: usize, skip: usize) {
        let mut tok = vec![0.0; 4];
        tok[best] = 1.0;
        let mut dur = vec![0.0; DURATIONS.len()];
        dur[skip] = 1.0;
        let state = vec![best as f32; STATE_LEN];
        r.take(&tok, &dur, 3, &state, &state);
    }

    #[test]
    fn greedy_tdt_steps_as_nemo_does() {
        let mut r = Rider::new(3, 0.0);
        feed(&mut r, 1, 0); // a piece on frame 0, staying there
        feed(&mut r, 2, 2); // a piece on frame 0, moving on 2
        assert_eq!((r.tokens.clone(), r.frames.clone(), r.t, r.added), (vec![1, 2], vec![0, 0], 2, 0));
        feed(&mut r, 3, 0); // a blank that stays: the frame ends
        assert_eq!((r.t, r.added), (3, 0));
        feed(&mut r, 3, 3); // a blank moving on 3
        assert_eq!(r.t, 6);
        assert_eq!(r.last, 2);
        assert_eq!(r.s1[0], 2.0, "a blank keeps the state of the last piece");
    }

    #[test]
    fn at_most_ten_pieces_on_one_frame() {
        let mut r = Rider::new(3, 0.0);
        for _ in 0..9 {
            feed(&mut r, 1, 0);
        }
        assert_eq!((r.t, r.added), (0, 9));
        feed(&mut r, 1, 0);
        assert_eq!((r.t, r.added, r.tokens.len()), (1, 0, 10), "the 10th moves on one frame");
        // NeMo adds that frame even when the 10th step moved on by itself.
        let mut r = Rider::new(3, 0.0);
        for _ in 0..9 {
            feed(&mut r, 1, 0);
        }
        feed(&mut r, 1, 2);
        assert_eq!(r.t, 3);
    }

    #[test]
    fn the_blank_bias_tips_close_calls() {
        let tok = [0.0, 0.5, 0.0, 1.0]; // blank (3) ahead by 0.5
        let dur = [0.0, 1.0, 0.0, 0.0, 0.0];
        let state = vec![0.0; STATE_LEN];
        let mut r = Rider::new(3, 0.0);
        r.take(&tok, &dur, 3, &state, &state);
        assert!(r.tokens.is_empty());
        let mut r = Rider::new(3, GREEDY_BLANK_BIAS);
        r.take(&tok, &dur, 3, &state, &state);
        assert_eq!(r.tokens, [1]);
    }

    #[test]
    fn argmax_takes_the_first_of_equals() {
        assert_eq!(argmax(&[0.0, 2.0, 2.0, 1.0]), 1);
    }
```

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test --lib asr::tests`
Expected: FAIL to compile: `Rider::take` takes 6 arguments, not 5; `no field t on Rider`; `cannot find value GREEDY_BLANK_BIAS`; `cannot find function argmax`.

- [ ] **Step 3: Add the blank-bias constants after `MAX_SYMBOLS_PER_FRAME`**

```rust
/// Blank bias of greedy decoding: the lowest CER on the user's recordings in the prototype
/// (asr-eval lab/ot21 RESULTS.md: 13.23% against 13.71% at 0). Also used for the greedy
/// reading among glow's alternatives. Clips under 2 s keep the bias they had with OpenThai2.0.
const GREEDY_BLANK_BIAS: f32 = -1.5;
const SHORT_BLANK_BIAS: f32 = -2.5;
```

- [ ] **Step 4: Add `durations` to `impl Step` (after `fn tokens`)**

```rust
    fn durations(&self, i: usize) -> &[f32] {
        let w = self.width();
        &self.out[i * w + self.vocab..(i + 1) * w]
    }
```

- [ ] **Step 5: Replace `struct Rider` and `impl Rider` with the TDT rider, and add `argmax`**

```rust
/// Greedy TDT decoding (NeMo's GreedyTDTInfer, as iApp's edge_onnx.py and asr-eval's
/// lab/ot21 `Model.greedy`), one decoder step at a time. The piece is the arg-max of the token
/// logits (with `blank_bias` added to the blank's), and the jump is the arg-max of the duration
/// logits. A blank that stays on its frame ends the frame, and so do MAX_SYMBOLS_PER_FRAME
/// steps on one frame.
///
/// It is a state machine so that it can ride along with the beam search. When the beam
/// expands a hypothesis with the same pieces on the frame the rider is on, that row's scores
/// are also the rider's next step, so the rider needs no decoder call of its own
/// (`beam_search`). `ride_until` runs the steps the beam doesn't. The rider is not an extra
/// row in every beam call, because that row would cost something on every step, while a row
/// the beam runs anyway costs nothing.
struct Rider {
    s1: Vec<f32>,
    s2: Vec<f32>,
    last: i32,
    tokens: Vec<usize>,
    frames: Vec<u32>,
    blank_bias: f32,
    /// The encoder frame of the next step.
    t: u32,
    /// Steps taken on frame `t` so far (NeMo's symbols_added).
    added: usize,
}

impl Rider {
    fn new(blank: usize, blank_bias: f32) -> Self {
        Rider {
            s1: vec![0.0; STATE_LEN],
            s2: vec![0.0; STATE_LEN],
            last: blank as i32,
            tokens: Vec::new(),
            frames: Vec::new(),
            blank_bias,
            t: 0,
            added: 0,
        }
    }

    /// One step's result for this rider: `tokens` and `durations` are its row's logits; `s1`
    /// and `s2` are the decoder states after it.
    fn take(&mut self, tokens: &[f32], durations: &[f32], blank: usize, s1: &[f32], s2: &[f32]) {
        let mut k = 0;
        let mut best = f32::NEG_INFINITY;
        for (i, &v) in tokens.iter().enumerate() {
            let v = if i == blank { v + self.blank_bias } else { v };
            if v > best {
                best = v;
                k = i;
            }
        }
        let skip = DURATIONS[argmax(durations)];
        if k != blank {
            self.tokens.push(k);
            self.frames.push(self.t);
            self.last = k as i32;
            self.s1.copy_from_slice(s1);
            self.s2.copy_from_slice(s2);
        } else if skip == 0 {
            // A blank that stays on its frame: NeMo moves on by one.
            self.t += 1;
            self.added = 0;
            return;
        }
        self.added += 1;
        self.t += skip;
        if skip != 0 || self.added == MAX_SYMBOLS_PER_FRAME {
            if self.added == MAX_SYMBOLS_PER_FRAME {
                self.t += 1; // out of symbols on this frame: NeMo moves on one more
            }
            self.added = 0;
        }
    }
}

/// The index of the largest value; the first of equal ones, as numpy's argmax.
fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}
```

- [ ] **Step 6: Replace `fn greedy` and `fn ride_alone` with `greedy` and `ride_until`**

```rust
    fn greedy(&mut self, enc: &[f32], frames: usize, blank_bias: f32) -> Result<(Vec<usize>, Vec<u32>)> {
        let mut r = Rider::new(self.blank, blank_bias);
        self.ride_until(enc, frames, &mut r, frames)?;
        Ok((r.tokens, r.frames))
    }

    /// `r`'s steps, in decoder calls of its own, until it reaches frame `until` (or the end).
    fn ride_until(&mut self, enc: &[f32], frames: usize, r: &mut Rider, until: usize) -> Result<()> {
        while (r.t as usize) < until.min(frames) {
            let t = r.t as usize;
            let s = self.step(&enc[t * ENC_DIM..(t + 1) * ENC_DIM], &[(r.last, &r.s1[..], &r.s2[..])])?;
            r.take(s.tokens(0), s.durations(0), self.blank, s.s1(0), s.s2(0));
        }
        Ok(())
    }
```

- [ ] **Step 7: Take the rider out of the old beam (Task 5 replaces it; it must still build)**

Replace `fn beam_search_all` and `fn expand` with these versions, which have no rider:

```rust
    /// Beam search over the decoder with hotword biasing, one frame at a time. Every
    /// hypothesis left at the end, best first (an unfinished hotword match doesn't count).
    fn beam_search_all(&mut self, enc: &[f32], frames: usize, beam: usize, blank_bias: f32, hw: &Hotwords) -> Result<Vec<Hyp>> {
        const BEAM_SYMBOLS_PER_FRAME: usize = 3;
        let mut hyps = vec![Hyp {
            tokens: Vec::new(),
            frames: Vec::new(),
            last: self.blank as i32,
            s1: vec![0.0; STATE_LEN],
            s2: vec![0.0; STATE_LEN],
            score: 0.0,
            plain: 0.0,
            ctx: Default::default(),
        }];
        for t in 0..frames {
            let frame = &enc[t * ENC_DIM..(t + 1) * ENC_DIM];
            let mut ended: Vec<Hyp> = Vec::with_capacity(beam * 2);
            let mut active = std::mem::take(&mut hyps);
            for round in 0..BEAM_SYMBOLS_PER_FRAME {
                if active.is_empty() {
                    break;
                }
                let expanded = self.expand(frame, t as u32, &active, beam, blank_bias, hw)?;
                let mut going_on = Vec::new();
                for (h, emitted) in expanded {
                    if emitted { going_on.push(h) } else { ended.push(h) }
                }
                ended = merge_and_prune(ended, beam, self.reserve);
                let floor = if ended.len() >= beam { ended[beam - 1].score } else { f32::NEG_INFINITY };
                let plain_floor = nth_best_plain(&ended, self.reserve);
                going_on.retain(|h| h.score > floor || h.plain > plain_floor);
                active = merge_and_prune(going_on, beam, self.reserve);
                if round + 1 == BEAM_SYMBOLS_PER_FRAME {
                    ended.append(&mut active);
                }
            }
            hyps = merge_and_prune(ended, beam, self.reserve);
        }
        for h in &mut hyps {
            h.score -= hw.pending(h.ctx);
        }
        hyps.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(hyps)
    }

    /// One decoder call for all `hyps` on `frame`: for each, the blank extension (emitted =
    /// false) and the `beam` best pieces (emitted = true, new state).
    fn expand(&mut self, frame: &[f32], t: u32, hyps: &[Hyp], beam: usize, blank_bias: f32, hw: &Hotwords) -> Result<Vec<(Hyp, bool)>> {
        let s = {
            let rows: Vec<(i32, &[f32], &[f32])> = hyps.iter().map(|h| (h.last, &h.s1[..], &h.s2[..])).collect();
            self.step(frame, &rows)?
        };
        let mut out = Vec::with_capacity(hyps.len() * (beam + 1));
        for (i, h) in hyps.iter().enumerate() {
            let logits = s.tokens(i);
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = max + logits.iter().map(|&v| (v - max).exp()).sum::<f32>().ln();
            let mut stay = h.clone();
            stay.score += logits[self.blank] - lse;
            stay.plain += logits[self.blank] - lse;
            out.push((stay, false));
            let mut top: Vec<(usize, f32)> = Vec::with_capacity(beam + 1);
            for (k, &v) in logits.iter().enumerate() {
                if k != self.blank && (top.len() < beam || v > top[top.len() - 1].1) {
                    let pos = top.iter().position(|&(_, x)| v > x).unwrap_or(top.len());
                    top.insert(pos, (k, v));
                    top.truncate(beam);
                }
            }
            for (k, v) in top {
                let (ctx, delta) = hw.advance(h.ctx, &self.tokens[k], self.bonus);
                let mut tokens = h.tokens.clone();
                tokens.push(k);
                let mut frames = h.frames.clone();
                frames.push(t);
                let plain = h.plain + v - lse - blank_bias;
                let score = h.score + v - lse - blank_bias + delta;
                out.push((Hyp { tokens, frames, last: k as i32, s1: s.s1(i).to_vec(), s2: s.s2(i).to_vec(), score, plain, ctx }, true));
            }
        }
        Ok(out)
    }
```

In `nbest`, change the call to `self.beam_search_all(&encoded, frames, self.beam, self.beam_blank_bias, vocabulary)?`.

- [ ] **Step 8: Replace the decoding branch in `decode` (from `let (ids, at, alternatives) =` to the end of its `else` block)**

```rust
        let (ids, at, alternatives) = if self.beam > 0 && !short && mixed_english && !vocabulary.is_empty() {
            let hyps = self.beam_search_all(&encoded, frames, self.beam, self.beam_blank_bias, vocabulary)?;
            // The greedy reading among the alternatives: its own pass over the same frames.
            let alternatives = if with_alternatives {
                let mut r = Rider::new(self.blank, GREEDY_BLANK_BIAS);
                self.ride_until(&encoded, frames, &mut r, frames)?;
                self.alternatives(&hyps, r, &quiet, vocabulary)
            } else {
                Vec::new()
            };
            let (ids, at) = hyps.into_iter().next().map(|h| (h.tokens, h.frames)).unwrap_or_default();
            (ids, at, alternatives)
        } else {
            let (ids, at) = self.greedy(&encoded, frames, if short { SHORT_BLANK_BIAS } else { GREEDY_BLANK_BIAS })?;
            (ids, at, Vec::new())
        };
```

- [ ] **Step 9: Run the tests to see them pass**

Run: `cargo test --lib asr::tests`
Expected: `test result: ok. 10 passed; 0 failed; 1 ignored`.

Run: `cargo clippy --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 10: Commit**

```bash
git add src/asr.rs
git commit -m "$(cat <<'EOF'
asr: greedy TDT decoding as NeMo's GreedyTDTInfer, blank bias -1.5

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 5: TDT beam search with hotwords; the greedy reading rides along again (listed as task 4)

**Files:**
- Modify: `src/asr.rs` (`Hyp`; delete `nth_best_plain`, `merge_and_prune`, `beam_search_all`, `expand`; add `log_softmax`, `top_k`, `merge`, `prune`, `beam_search`; `decode`, `nbest`, the settings block in `load_with`, struct field docs, tests)

Threads, locks, callbacks: none. `beam_search` is a loop on the calling thread. It ends because every step moves each group hypothesis forward: a blank moves on by at least one frame, and a piece either moves on or raises `sym`, which is capped at MAX_SYMBOLS_PER_FRAME. The rider is passed as `Option<&mut Rider>`; there is no shared state and no callback.

- [ ] **Step 1: Write the failing tests (replace the two old `merge_and_prune` tests)**

In `mod tests`, replace `fn hyp`, `the_reserve_keeps_the_best_reading_without_hotwords` and `same_text_is_merged_before_pruning` with:

```rust
    fn hyp(tokens: &[usize], t: u32, score: f32, plain: f32) -> Hyp {
        Hyp {
            tokens: tokens.to_vec(),
            frames: vec![0; tokens.len()],
            t,
            sym: 0,
            last: 0,
            s1: Vec::new(),
            s2: Vec::new(),
            score,
            plain,
            ctx: Default::default(),
        }
    }

    fn firsts(v: &[Hyp]) -> Vec<usize> {
        v.iter().map(|h| h.tokens[0]).collect()
    }

    #[test]
    fn same_pieces_on_the_same_frame_merge_by_log_add() {
        let out = merge(vec![hyp(&[1], 4, -0.5, -0.5), hyp(&[1], 3, -1.0, -1.0), hyp(&[1], 3, -1.0, -1.0)], true);
        assert_eq!(out.len(), 2);
        let m = out.iter().find(|h| h.t == 3).unwrap();
        assert!((m.score - (-1.0 + 2f32.ln())).abs() < 1e-5 && (m.plain - m.score).abs() < 1e-5);
        assert_eq!(out[0].t, 3, "the merged one (-0.31) now beats -0.5: best first");
        let done = merge(vec![hyp(&[1], 3, -1.0, -1.0), hyp(&[1], 4, -0.5, -0.5)], false);
        assert_eq!(done.len(), 1, "finished hypotheses merge on their pieces alone");
    }

    #[test]
    fn prune_keeps_the_best_and_the_reserve_by_plain_score() {
        // The prototype's test_beam.py.
        let hs = vec![hyp(&[1], 0, -1.0, -9.0), hyp(&[2], 0, -2.0, -8.0), hyp(&[3], 0, -3.0, -0.5), hyp(&[4], 0, -4.0, -0.6)];
        assert_eq!(firsts(&prune(hs, 2, 1)), [1, 2, 3]);
    }

    #[test]
    fn the_reserve_keeps_the_best_reading_without_hotwords() {
        // Three hypotheses inflated by unfinished hotword matches, and the model's own best.
        let hyps = || vec![hyp(&[1], 0, -1.0, -9.0), hyp(&[2], 0, -2.0, -9.0), hyp(&[3], 0, -3.0, -9.0), hyp(&[4], 0, -4.0, -2.0)];
        assert_eq!(firsts(&prune(hyps(), 2, 0)), [1, 2]);
        assert_eq!(firsts(&prune(hyps(), 2, 1)), [1, 2, 4]);
        // The model's best already in the beam: nothing added.
        let plain_best_first = vec![hyp(&[1], 0, -1.0, -1.0), hyp(&[2], 0, -2.0, -9.0), hyp(&[3], 0, -3.0, -3.0)];
        assert_eq!(firsts(&prune(plain_best_first, 2, 1)), [1, 2]);
    }

    #[test]
    fn top_k_is_best_first() {
        assert_eq!(top_k(&[0.1, 0.9, 0.5, 0.7], 2), [1, 3]);
        assert_eq!(top_k(&[0.1, 0.9], 5), [1, 0]);
        assert!(top_k(&[0.1], 0).is_empty());
    }

    #[test]
    fn log_softmax_is_a_distribution() {
        let l = log_softmax(&[1.0, 2.0, 3.0]);
        assert!((l.iter().map(|v| v.exp()).sum::<f32>() - 1.0).abs() < 1e-6);
    }

    /// asr-eval's 16 kHz WAV copies of the user's recordings (what the prototype read).
    fn clip(name: &str) -> Vec<f32> {
        let p = format!("/Volumes/TEN-SSD/Mac-Offload/asr-eval/clips-mine/{name}.wav");
        crate::audio::decode_wav(&std::fs::read(&p).unwrap_or_else(|e| panic!("{p}: {e}"))).unwrap()
    }

    #[test]
    #[ignore = "needs the OpenThai2.1 model files and asr-eval's clips"]
    fn the_beam_without_vocabulary_gives_greedys_text() {
        // The prototype's test_beam.py: beam 4, no reserve, no bonus, clip 10.
        let mut asr = OpenThaiAsr::load_with(&ot21_dir(), false).unwrap();
        (asr.beam, asr.reserve, asr.bonus, asr.beam_blank_bias) = (4, 0, 0.0, 0.0);
        let (enc, frames, _) = asr.encode(&clip("10")).unwrap();
        let (greedy, _) = asr.greedy(&enc, frames, 0.0).unwrap();
        let hyps = asr.beam_search(&enc, frames, &Hotwords::default(), None).unwrap();
        assert_eq!(hyps[0].tokens, greedy);
    }

    #[test]
    #[ignore = "needs the OpenThai2.1 model files and asr-eval's clips"]
    fn the_rider_reads_what_greedy_alone_reads() {
        let mut asr = OpenThaiAsr::load_with(&ot21_dir(), false).unwrap();
        let hw = Hotwords::new("GPU\nNvidia\nPython\ndeploy\nserver");
        for name in ["01", "05", "10"] {
            let (enc, frames, _) = asr.encode(&clip(name)).unwrap();
            let mut rider = Rider::new(asr.blank, GREEDY_BLANK_BIAS);
            asr.beam_search(&enc, frames, &hw, Some(&mut rider)).unwrap();
            let (alone, at) = asr.greedy(&enc, frames, GREEDY_BLANK_BIAS).unwrap();
            assert_eq!((rider.tokens, rider.frames), (alone, at), "clip {name}");
        }
    }
```

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test --lib asr::tests`
Expected: FAIL to compile: `cannot find function merge`, `prune`, `top_k`, `log_softmax`; `struct Hyp has no field named t`; `no method named beam_search`.

- [ ] **Step 3: Replace `struct Hyp`**

```rust
#[derive(Clone)]
struct Hyp {
    tokens: Vec<usize>,
    /// The encoder frame (80 ms) each token was emitted on.
    frames: Vec<u32>,
    /// The encoder frame this hypothesis is on.
    t: u32,
    /// Pieces emitted on frame `t` so far.
    sym: usize,
    last: i32,
    s1: Vec<f32>,
    s2: Vec<f32>,
    score: f32,
    /// `score` without any hotword bonus: what the model alone thinks of this text.
    plain: f32,
    ctx: crate::hotwords::State,
}
```

- [ ] **Step 4: Replace `fn nth_best_plain` and `fn merge_and_prune` (keep `fn log_add`) with**

```rust
fn log_softmax(v: &[f32]) -> Vec<f32> {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = max + v.iter().map(|&x| (x - max).exp()).sum::<f32>().ln();
    v.iter().map(|&x| x - lse).collect()
}

/// The indices of the `k` largest values, largest first (the earlier of equal ones first).
fn top_k(values: &[f32], k: usize) -> Vec<usize> {
    if k == 0 {
        return Vec::new();
    }
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    for (i, &v) in values.iter().enumerate() {
        if top.len() < k || v > top[top.len() - 1].1 {
            let pos = top.iter().position(|&(_, x)| v > x).unwrap_or(top.len());
            top.insert(pos, (i, v));
            top.truncate(k);
        }
    }
    top.into_iter().map(|(i, _)| i).collect()
}

/// Hypotheses with the same pieces (and, `by_frame`, on the same frame) are one: their scores
/// are log-added and the rest of the best one is kept. Best score first.
fn merge(mut hyps: Vec<Hyp>, by_frame: bool) -> Vec<Hyp> {
    hyps.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut out: Vec<Hyp> = Vec::with_capacity(hyps.len());
    for h in hyps {
        match out.iter_mut().find(|m| m.tokens == h.tokens && (!by_frame || m.t == h.t)) {
            Some(m) => {
                m.score = log_add(m.score, h.score);
                m.plain = log_add(m.plain, h.plain);
            }
            None => out.push(h),
        }
    }
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    out
}

/// `hyps`, best first, cut to the best `beam` by score plus any of the best `reserve` by
/// `plain` score that missed the cut; best score first.
///
/// The reserve is there because the hotword bonus is earned piece by piece and only taken back
/// when a match fails. By then, hypotheses chasing English words could have pushed every other
/// one out of a small beam, and the speech they replaced was lost: with OpenThai2.0,
/// "…ดูก่อนแล้วค่อยเขียนโค้ด…" was decoded as "Cwindows". The reserve keeps the model's own
/// best reading alive.
fn prune(mut hyps: Vec<Hyp>, beam: usize, reserve: usize) -> Vec<Hyp> {
    if hyps.len() <= beam {
        return hyps;
    }
    let mut rest = hyps.split_off(beam);
    if reserve > 0 {
        let mut plains: Vec<f32> = hyps.iter().chain(rest.iter()).map(|h| h.plain).collect();
        plains.sort_by(|a, b| b.total_cmp(a));
        let cut = plains[reserve.min(plains.len()) - 1];
        let kept = hyps.iter().filter(|h| h.plain >= cut).count();
        rest.retain(|h| h.plain >= cut);
        rest.sort_by(|a, b| b.plain.total_cmp(&a.plain));
        rest.truncate(reserve.saturating_sub(kept));
        hyps.append(&mut rest);
        hyps.sort_by(|a, b| b.score.total_cmp(&a.score));
    }
    hyps
}
```

- [ ] **Step 5: Replace `fn beam_search_all` and `fn expand` with `beam_search`**

```rust
    /// TDT beam search with hotword boosting, as asr-eval's prototype (lab/ot21/ot21.py
    /// `_beam`). Every hypothesis carries its frame. Each step expands all live hypotheses on
    /// the earliest frame in one batched decoder call. Scores are the log-softmax of the token
    /// logits plus the log-softmax of the duration logits:
    /// - a blank moves a hypothesis on by its best duration of 1 or more;
    /// - each of the `beam` best pieces is emitted with its best duration, 0 included; 0 keeps
    ///   it on the frame, with at most MAX_SYMBOLS_PER_FRAME pieces there.
    ///
    /// Each piece that continues a hotword earns `bonus` (withdrawn if the match fails), and
    /// each emitted piece earns −`beam_blank_bias`. The same pieces on the same frame merge,
    /// and each frame keeps `beam` + `reserve` (`prune`). A hypothesis at or past the last
    /// frame is finished.
    ///
    /// Returns every finished hypothesis, best first; an unfinished hotword match doesn't
    /// count. If `rider` is given, it is decoded greedily over the same frames along the way,
    /// taking its steps from the beam's rows where they match.
    fn beam_search(&mut self, enc: &[f32], frames: usize, hw: &Hotwords, mut rider: Option<&mut Rider>) -> Result<Vec<Hyp>> {
        if frames == 0 {
            return Ok(Vec::new());
        }
        let (beam, reserve, bonus, emit_bonus) = (self.beam, self.reserve, self.bonus, -self.beam_blank_bias);
        let end = frames as u32;
        let mut live = vec![Hyp {
            tokens: Vec::new(),
            frames: Vec::new(),
            t: 0,
            sym: 0,
            last: self.blank as i32,
            s1: vec![0.0; STATE_LEN],
            s2: vec![0.0; STATE_LEN],
            score: 0.0,
            plain: 0.0,
            ctx: Default::default(),
        }];
        let mut done: Vec<Hyp> = Vec::new();
        while !live.is_empty() {
            let t = live.iter().map(|h| h.t).min().unwrap_or(end);
            let ti = t as usize;
            let (group, rest): (Vec<Hyp>, Vec<Hyp>) = live.into_iter().partition(|h| h.t == t);
            // The rider catches up alone to this frame, then rides on a row with its pieces.
            if let Some(r) = rider.as_deref_mut() {
                self.ride_until(enc, frames, r, ti)?;
            }
            let ride = rider.as_deref_mut().filter(|r| r.t == t).and_then(|r| {
                let i = group.iter().position(|h| h.tokens == r.tokens)?;
                Some((r, i))
            });
            let s = {
                let rows: Vec<(i32, &[f32], &[f32])> = group.iter().map(|h| (h.last, &h.s1[..], &h.s2[..])).collect();
                self.step(&enc[ti * ENC_DIM..(ti + 1) * ENC_DIM], &rows)?
            };
            if let Some((r, i)) = ride {
                r.take(s.tokens(i), s.durations(i), self.blank, s.s1(i), s.s2(i));
            }
            let mut pool = rest;
            for (i, h) in group.into_iter().enumerate() {
                let lt = log_softmax(s.tokens(i));
                let ld = log_softmax(s.durations(i));
                let mut emits = Vec::new();
                if h.sym < MAX_SYMBOLS_PER_FRAME {
                    let jt = argmax(&ld);
                    let dt = DURATIONS[jt];
                    for k in top_k(&lt[..self.blank], beam) {
                        let (ctx, delta) = hw.advance(h.ctx, &self.tokens[k], bonus);
                        let sc = lt[k] + ld[jt] + emit_bonus;
                        let mut tokens = h.tokens.clone();
                        tokens.push(k);
                        let mut at = h.frames.clone();
                        at.push(t);
                        emits.push(Hyp {
                            tokens,
                            frames: at,
                            t: t + dt,
                            sym: if dt == 0 { h.sym + 1 } else { 0 },
                            last: k as i32,
                            s1: s.s1(i).to_vec(),
                            s2: s.s2(i).to_vec(),
                            score: h.score + sc + delta,
                            plain: h.plain + sc,
                            ctx,
                        });
                    }
                }
                // Blank: the best duration of 1 or more (same pieces, same state).
                let j = 1 + argmax(&ld[1..]);
                let sb = lt[self.blank] + ld[j];
                pool.push(Hyp { t: t + DURATIONS[j], sym: 0, score: h.score + sb, plain: h.plain + sb, ..h });
                pool.append(&mut emits);
            }
            let (finished, going): (Vec<Hyp>, Vec<Hyp>) = pool.into_iter().partition(|h| h.t >= end);
            done.extend(finished);
            // Merge on (pieces, frame); prune each frame on its own, frames in order of first
            // appearance (as the prototype's dict).
            let merged = merge(going, true);
            let mut order: Vec<u32> = Vec::new();
            for h in &merged {
                if !order.contains(&h.t) {
                    order.push(h.t);
                }
            }
            let mut left = merged;
            live = Vec::with_capacity(left.len());
            for ft in order {
                let (same, other): (Vec<Hyp>, Vec<Hyp>) = left.into_iter().partition(|h| h.t == ft);
                left = other;
                live.extend(prune(same, beam, reserve));
            }
            done = prune(merge(done, false), beam, reserve);
        }
        if let Some(r) = rider {
            self.ride_until(enc, frames, r, frames)?;
        }
        // An unfinished hotword match doesn't count.
        for h in &mut done {
            h.score -= hw.pending(h.ctx);
        }
        done.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(done)
    }
```

- [ ] **Step 6: Update `decode`, `nbest`, the settings and the struct docs**

In `decode`, replace the beam branch (the `if … {` block before `} else {`) with:

```rust
        let (ids, at, alternatives) = if self.beam > 0 && !short && mixed_english && !vocabulary.is_empty() {
            // The greedy reading among the alternatives rides along in the beam's decoder calls.
            let mut rider = with_alternatives.then(|| Rider::new(self.blank, GREEDY_BLANK_BIAS));
            let hyps = self.beam_search(&encoded, frames, vocabulary, rider.as_mut())?;
            let alternatives = match rider {
                Some(r) => self.alternatives(&hyps, r, &quiet, vocabulary),
                None => Vec::new(),
            };
            let (ids, at) = hyps.into_iter().next().map(|h| (h.tokens, h.frames)).unwrap_or_default();
            (ids, at, alternatives)
```

The `else` branch (greedy with `SHORT_BLANK_BIAS` / `GREEDY_BLANK_BIAS`) stays as written in Task 4.

In `nbest`, replace the `beam_search_all` line with:

```rust
        let hyps = self.beam_search(&encoded, frames, vocabulary, None)?;
```

In `load_with`, replace the comment and the four `beam`/`bonus`/`beam_blank_bias`/`reserve` lines (from `// Tuned on two sets:` to `let reserve = …;`) with:

```rust
        // Beam search settings, measured with asr-eval's prototype of this decoder (lab/ot21,
        // RESULTS.md; CER after the app's clean-up on the user's recordings / tech / BA). Beam 6
        // with a bonus of 1.0 per hotword piece gave 10.73 / 23.65 / 24.69%, against greedy's
        // 13.71 / 23.86 / 24.71%. A bonus of 2.0 (OpenThai2.0's) pulled in terms that weren't
        // said (13.23 / 25.14 / 26.76%), and a preference for emitting (2.0's blank bias of -0.5)
        // made every set worse. Beam 8 gained little for a third more time. The reserve of 2 is
        // explained at `prune`. The variables are for re-tuning, not for users.
        let envf = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let beam = env_n("POODPIM_BEAM", 6);
        let bonus = envf("POODPIM_BONUS", 1.0);
        let beam_blank_bias = envf("POODPIM_BEAM_BLANK_BIAS", 0.0);
        let reserve = env_n("POODPIM_BEAM_RESERVE", 2);
```

In `struct OpenThaiAsr`, replace the comment above `beam` with:

```rust
    /// Beam search settings (see load_with; env overrides for tuning only). Each emitted piece
    /// earns -`beam_blank_bias`.
```

- [ ] **Step 7: Run the tests to see them pass, the ignored ones included**

Run: `cargo test --lib asr::tests`
Expected: `test result: ok. 13 passed; 0 failed; 3 ignored`.

Run: `cargo test --lib asr::tests -- --ignored`
Expected: `test result: ok. 3 passed`.

If `the_rider_reads_what_greedy_alone_reads` fails, a batched row gave different scores than a lone call (floating-point rounding with different batch sizes). In that case, run the greedy alternative on its own, which the spec allows ("greedy runs on its own; it is a cheap pass with this model"):
- keep Task 4's beam branch body (`let mut r = Rider::new(…); self.ride_until(…)`);
- call `self.beam_search(&encoded, frames, vocabulary, None)`;
- delete this test, and note it in the commit message.

Run: `cargo clippy --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 8: Commit**

```bash
git add src/asr.rs
git commit -m "$(cat <<'EOF'
asr: TDT beam search as the prototype, bonus 1.0, no emit bonus; greedy rides along

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 6: Ignored test: greedy equals the prototype on 3 of the user's clips

**Files:**
- Modify: `src/asr.rs` (`mod tests`)
- Create (outside the repo, not committed): `/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21/out/rust-greedy-fixture.tsv`

Threads, locks, callbacks: test only.

- [ ] **Step 1: Write the expected texts with the prototype (blank bias 0 = iApp's decoder)**

```bash
/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21/.venv/bin/python -I - /Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21/out/rust-greedy-fixture.tsv <<'PY'
import sys
L = "/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21"
sys.path[:0] = [L, L + "/iapp"]
from ot21 import Model
from edge_onnx import read_audio
m = Model("/Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.1-edge")
with open(sys.argv[1], "w", encoding="utf-8") as out:
    for clip in ("01", "05", "10"):
        x = read_audio(f"/Volumes/TEN-SSD/Mac-Offload/asr-eval/clips-mine/{clip}.wav")
        ids, _ = m.greedy(m.encode(x), blank_bias=0.0)
        out.write(f"{clip}\t{m.text(ids)}\n")
print(open(sys.argv[1], encoding="utf-8").read().count("\n"), "lines")
PY
```

Expected: `3 lines`.

- [ ] **Step 2: Write the test**

Add to `mod tests` in `src/asr.rs`:

```rust
    /// Pieces joined as SentencePiece decodes them: ▁ is a space, none at the ends.
    fn pieces_text(tokens: &[String], ids: &[usize]) -> String {
        ids.iter().map(|&i| tokens[i].as_str()).collect::<String>().replace('\u{2581}', " ").trim().to_string()
    }

    #[test]
    #[ignore = "needs the OpenThai2.1 model files, asr-eval's clips and its greedy fixture (plan Task 6)"]
    fn greedy_matches_the_prototype() {
        let fixture = "/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21/out/rust-greedy-fixture.tsv";
        let expected = std::fs::read_to_string(fixture).unwrap_or_else(|e| panic!("{fixture}: {e} (run the plan's Task 6 step 1)"));
        let mut asr = OpenThaiAsr::load_with(&ot21_dir(), false).unwrap();
        let mut n = 0;
        for line in expected.lines() {
            let (name, want) = line.split_once('\t').unwrap();
            let (enc, frames, _) = asr.encode(&clip(name)).unwrap();
            let (ids, _) = asr.greedy(&enc, frames, 0.0).unwrap();
            assert_eq!(pieces_text(&asr.tokens, &ids), want.trim(), "clip {name}");
            n += 1;
        }
        assert_eq!(n, 3);
    }
```

- [ ] **Step 3: Run it to see it fail against an altered expectation (proves it compares)**

Run: `sed -i '' '1s/\t/\tX/' /Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21/out/rust-greedy-fixture.tsv && cargo test --lib asr::tests::greedy_matches_the_prototype -- --ignored`
Expected: FAIL with `assertion left == right failed: clip 01`.

Then restore the fixture by running Step 1 again.

- [ ] **Step 4: Run it to see it pass**

Run: `cargo test --lib asr::tests::greedy_matches_the_prototype -- --ignored`
Expected: `test result: ok. 1 passed`.

If a clip differs, compare features first (`cargo test --lib features`), then the frame of the first differing piece. Do not change the expected text.

- [ ] **Step 5: Commit**

```bash
git add src/asr.rs
git commit -m "$(cat <<'EOF'
asr: ignored test, greedy equals the prototype on three of the user's clips

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 7: `model.rs`: the 2.1 files, the folder, and removing 2.0

**Files:**
- Modify: `src/model.rs` (whole file)
- Modify: `src/app.rs` (remove the fp32/int8 upgrade code; run the cleanup)
- Modify: `src/config.rs` (drop `model_upgrade_declined`)

Threads, locks, callbacks: two fewer threads. `fetch_decoder_int8` and `ModelUpgradeAnswer` each spawned one, and both go. The cleanup is file deletes only, run on the event loop: in the `ModelLoaded` handler, and at `Init` when `.remove-2.0` is there. It sends no events and takes no locks, so there is nothing to loop or deadlock. The download keeps its existing thread and events.

- [ ] **Step 1: Write the failing tests**

Append to `mod tests` in `src/model.rs`, and change its `use` line to `use super::{OLD_FOLDER, OLD_MARKER, OldModel, ensure_dir, has_old_model, is_ready, remove_old_model};`:

```rust
    /// A data folder whose OpenThai2.0 folder holds `files`.
    fn data_with_old(name: &str, files: &[&str]) -> PathBuf {
        let d = temp(name);
        std::fs::create_dir_all(d.join(OLD_FOLDER)).unwrap();
        for f in files {
            std::fs::write(d.join(OLD_FOLDER).join(f), b"x").unwrap();
        }
        d
    }

    fn new_dir(d: &std::path::Path) -> PathBuf {
        d.join("openthai2.1-asr-edge")
    }

    #[test]
    fn ready_needs_the_21_files() {
        let d = temp("ready");
        for f in ["decoder_joint.onnx", "tokens.txt", "encoder.int8.onnx"] {
            std::fs::write(d.join(f), b"x").unwrap();
        }
        assert!(!is_ready(&d), "OpenThai2.0's files are not 2.1");
        for f in [super::ENCODER, super::TOKENIZER] {
            std::fs::write(d.join(f), b"x").unwrap();
        }
        assert!(is_ready(&d));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn removes_only_old_model_files() {
        let d = data_with_old("known", &["encoder.int8.onnx", "encoder.int8.onnx.data", "tokens.txt", "decoder_joint.onnx.part", "my notes.txt"]);
        assert!(has_old_model(&d));
        assert_eq!(remove_old_model(&d, &new_dir(&d)), OldModel::Gone);
        let left: Vec<String> = std::fs::read_dir(d.join(OLD_FOLDER)).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(left, ["my notes.txt"], "an unknown file stays, and so does its folder");
        assert!(!has_old_model(&d));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn an_emptied_folder_goes_too() {
        let d = data_with_old("empty", &["encoder.int8.onnx", "decoder_joint.int8.onnx", "LICENSE"]);
        assert_eq!(remove_old_model(&d, &new_dir(&d)), OldModel::Gone);
        assert!(!d.join(OLD_FOLDER).exists() && !d.join(OLD_MARKER).exists());
        assert_eq!(remove_old_model(&d, &new_dir(&d)), OldModel::Gone, "nothing left: nothing to do");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn never_in_the_folder_in_use() {
        let d = data_with_old("current", &["decoder_joint.onnx", "LICENSE"]);
        assert_eq!(remove_old_model(&d, &d.join(OLD_FOLDER)), OldModel::Skipped);
        assert!(d.join(OLD_FOLDER).join("decoder_joint.onnx").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_is_removed_not_what_it_points_to() {
        let d = data_with_old("link", &[]);
        std::fs::write(d.join("precious.onnx"), b"x").unwrap();
        std::os::unix::fs::symlink(d.join("precious.onnx"), d.join(OLD_FOLDER).join("encoder.onnx")).unwrap();
        assert_eq!(remove_old_model(&d, &new_dir(&d)), OldModel::Gone);
        assert!(d.join("precious.onnx").exists(), "the link's target stays");
        assert!(std::fs::symlink_metadata(d.join(OLD_FOLDER).join("encoder.onnx")).is_err(), "the link is gone");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_folder_loses_the_files_inside_and_stays() {
        let d = temp("linked-folder");
        let target = d.join("elsewhere/openthai-asr");
        std::fs::create_dir_all(&target).unwrap();
        std::fs::write(target.join("tokens.txt"), b"x").unwrap();
        std::fs::write(target.join("keep.txt"), b"x").unwrap();
        std::os::unix::fs::symlink(&target, d.join(OLD_FOLDER)).unwrap();
        assert_eq!(remove_old_model(&d, &new_dir(&d)), OldModel::Gone);
        assert!(!target.join("tokens.txt").exists());
        assert!(target.join("keep.txt").exists());
        assert!(std::fs::symlink_metadata(d.join(OLD_FOLDER)).unwrap().file_type().is_symlink(), "the link stays");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_delete_is_tried_again_later() {
        use std::os::unix::fs::PermissionsExt;
        let d = data_with_old("retry", &["tokens.txt"]);
        let old = d.join(OLD_FOLDER);
        std::fs::set_permissions(&old, std::fs::Permissions::from_mode(0o555)).unwrap();
        assert_eq!(remove_old_model(&d, &new_dir(&d)), OldModel::Retry);
        assert!(d.join(OLD_MARKER).exists());
        std::fs::set_permissions(&old, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(remove_old_model(&d, &new_dir(&d)), OldModel::Gone);
        assert!(!d.join(OLD_MARKER).exists() && !old.exists());
        let _ = std::fs::remove_dir_all(&d);
    }
```

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test --lib model::tests`
Expected: FAIL to compile: `unresolved imports OLD_FOLDER, OLD_MARKER, OldModel, has_old_model, remove_old_model`.

- [ ] **Step 3: Replace `src/model.rs` above `#[cfg(test)]` with**

```rust
//! Where the speech model (OpenThai2.1 ASR Edge) lives, downloading it from Hugging Face, and
//! removing the model that versions up to 1.0.10 used (OpenThai2.0 ASR Streaming).

use std::path::{Path, PathBuf};

#[cfg(feature = "desktop")]
pub use download::{download, remote_sizes};

/// The model files the app loads (OpenThai2.1 ASR Edge).
pub const ENCODER: &str = "encoder.onnx";
pub const DECODER: &str = "decoder_joint.onnx";
pub const TOKENIZER: &str = "tokenizer.model";
/// The model's folder in the data folder.
pub const FOLDER: &str = "openthai2.1-asr-edge";
/// Where OpenThai2.0 was kept, in the data folder.
pub const OLD_FOLDER: &str = "openthai-asr";
/// In the data folder while some of OpenThai2.0's files couldn't be deleted (Windows: a file
/// still open); the next start tries again.
pub const OLD_MARKER: &str = ".remove-2.0";
/// OpenThai2.0's files as versions up to 1.0.10 downloaded them (the int8 build, the older
/// fp32 one, the int8 decoder from PoodPim's release, the zip they came in). A partial
/// download of each ends in `.part`.
const OLD_FILES: [&str; 9] = [
    "encoder.int8.onnx",
    "encoder.int8.onnx.data",
    "encoder.onnx",
    "encoder.onnx.data",
    "decoder_joint.onnx",
    "decoder_joint.int8.onnx",
    "tokens.txt",
    "LICENSE",
    "openthai2.0-asr-streaming-int8.asr.zip",
];

#[cfg_attr(not(feature = "desktop"), allow(dead_code))]
/// A fixed revision of iApp's repo: the files PoodPim was measured with (asr-eval lab/ot21),
/// whatever changes there later. download() checks each file's SHA-256.
const REPO_URL: &str = "https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205/resolve/783ff111a86527de0997a4ab9293a4b5fec84096";

/// `$POODPIM_MODEL_DIR`, else `<data dir>/poodpim/openthai2.1-asr-edge`
/// (macOS: ~/Library/Application Support, Windows: %APPDATA%).
pub fn model_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("POODPIM_MODEL_DIR") {
        return PathBuf::from(d);
    }
    app_dir(dirs::data_dir()).join(FOLDER)
}

/// `<base>/poodpim`. The app used to be called thocr: on first use, its old folder
/// (settings and the downloaded model) is renamed to the new name.
pub fn app_dir(base: Option<PathBuf>) -> PathBuf {
    let base = base.unwrap_or_else(|| PathBuf::from("."));
    let dir = base.join("poodpim");
    let old = base.join("thocr");
    if std::fs::symlink_metadata(&dir).is_err() && std::fs::symlink_metadata(&old).is_ok() {
        let _ = std::fs::rename(&old, &dir);
    }
    dir
}

/// Makes sure `dir` (a data folder from `app_dir`) exists. People move it to another drive
/// and leave a link in its place; if what the link points to was deleted, it is made again
/// (the model is then downloaded again). Not when the drive it is on isn't there (an
/// external drive not plugged in): that would make the folder on the internal disk instead.
/// The error says what is wrong, for the user. Ok(Some(where)): the linked folder was made again.
pub fn ensure_dir(dir: &Path) -> Result<Option<PathBuf>, String> {
    let made = std::fs::create_dir_all(dir);
    if dir.is_dir() {
        return Ok(None);
    }
    let is_link = std::fs::symlink_metadata(dir).is_ok_and(|m| m.file_type().is_symlink());
    let target = is_link.then(|| std::fs::read_link(dir).ok()).flatten().map(|t| dir.parent().unwrap_or(dir).join(t));
    let Some(target) = target else {
        let why = made.err().map_or_else(|| "it isn't a folder".to_string(), |e| e.to_string());
        return Err(format!("PoodPim ใช้โฟลเดอร์เก็บข้อมูล {} ไม่ได้ ({why})", dir.display()));
    };
    // The nearest folder on the way that is there. None (Windows: no D:\ at all) or /Volumes
    // (macOS: no /Volumes/<drive>) means the drive itself is missing.
    let present = target.ancestors().skip(1).find(|a| a.is_dir());
    let drive_missing = present.is_none_or(|a| a == Path::new("/Volumes"));
    if drive_missing {
        return Err(format!(
            "โฟลเดอร์เก็บข้อมูลของ PoodPim ({}) เป็นทางลัดไปที่\n{}\nซึ่งตอนนี้ไม่มีอยู่ (ไดรฟ์ไม่ได้เสียบอยู่?)\n\n\
             เสียบไดรฟ์นั้นแล้วเปิด PoodPim ใหม่ หรือลบทางลัดนี้ทิ้งเพื่อเริ่มใหม่ในเครื่อง (ต้องดาวน์โหลดโมเดลอีกครั้ง)",
            dir.display(),
            target.display()
        ));
    }
    std::fs::create_dir_all(&target).map_err(|e| {
        format!("โฟลเดอร์เก็บข้อมูลของ PoodPim ({}) เป็นทางลัดไปที่ {} ซึ่งถูกลบไป และสร้างใหม่ไม่ได้ ({e})", dir.display(), target.display())
    })?;
    Ok(Some(target))
}

/// The files the app loads are all in `dir` (meta.json, LICENSE and NOTICE are downloaded for
/// people, not loaded).
pub fn is_ready(dir: &Path) -> bool {
    [ENCODER, DECODER, TOKENIZER].iter().all(|f| dir.join(f).is_file())
}

/// Whether OpenThai2.0's files are in the data folder `data` (from a version up to 1.0.10).
pub fn has_old_model(data: &Path) -> bool {
    OLD_FILES.iter().any(|f| data.join(OLD_FOLDER).join(f).is_file())
}

/// What `remove_old_model` did.
#[derive(Debug, PartialEq, Eq)]
pub enum OldModel {
    /// None of OpenThai2.0's files are left.
    Gone,
    /// Some couldn't be deleted (Windows: still open). OLD_MARKER is set for the next start.
    Retry,
    /// Not done: the model in use (`current`) is in OpenThai2.0's folder.
    Skipped,
}

/// Deletes OpenThai2.0's files from `<data>/openthai-asr` by name, and the folder if that
/// leaves it empty. Anything else in the folder stays, and so does the folder then.
/// - A file that is a link is removed as a link; what it points to stays.
/// - If the folder itself is a link, the files go from the folder it points to, and the link
///   and that folder stay.
/// - Nothing is deleted when the model in use (`current`) is in that folder: 2.0 and 2.1
///   share file names (decoder_joint.onnx, LICENSE).
///
/// A failed delete leaves `<data>/.remove-2.0`, so that the next start tries again. Once
/// everything is gone, the marker goes too.
pub fn remove_old_model(data: &Path, current: &Path) -> OldModel {
    let old = data.join(OLD_FOLDER);
    let marker = data.join(OLD_MARKER);
    let same = match (old.canonicalize(), current.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => old == current,
    };
    if same {
        return OldModel::Skipped;
    }
    let mut failed = false;
    for name in OLD_FILES {
        for f in [name.to_string(), format!("{name}.part")] {
            let p = old.join(&f);
            let Ok(meta) = std::fs::symlink_metadata(&p) else { continue };
            if meta.is_dir() {
                continue; // a folder with that name isn't one of 2.0's files
            }
            match std::fs::remove_file(&p) {
                Ok(()) => eprintln!("removed OpenThai2.0's {}", p.display()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    eprintln!("can't remove {}: {e}", p.display());
                    failed = true;
                }
            }
        }
    }
    // The folder itself, if it is a real one (not a link) and now empty.
    if std::fs::symlink_metadata(&old).is_ok_and(|m| m.is_dir()) {
        let _ = std::fs::remove_dir(&old);
    }
    if failed {
        let _ = std::fs::write(&marker, b"");
        OldModel::Retry
    } else {
        let _ = std::fs::remove_file(&marker);
        OldModel::Gone
    }
}

#[cfg(feature = "desktop")]
mod download {
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use sha2::{Digest, Sha256};

use super::{DECODER, ENCODER, REPO_URL, TOKENIZER, is_ready};

/// The files to download from the pinned revision in `REPO_URL`: (name in the model folder,
/// path in the repo, size, SHA-256). Never ctc.onnx: the app uses the TDT head only.
pub(super) const FILES: [(&str, &str, u64, &str); 6] = [
    (ENCODER, "onnx/encoder.onnx", 115_283_854, "8a0ea0e3d1b840b69cbc2feeabbf00e11a7c15ca9acc5928b88788cdaa7917e1"),
    (DECODER, "onnx/decoder_joint.onnx", 25_941_828, "e6639872668e2707c9af28f59abca759940e5b5d308972df3fa077d25456c9e2"),
    (TOKENIZER, "onnx/tokenizer.model", 41_929, "c822212df292d1f21ed12733a45e5c6dc646e9cb566026f88f47ec7827b6f3a6"),
    ("meta.json", "onnx/meta.json", 441, "22a041ce7206149c640053c78f77f450bf4eea01fe0b26c244e3e8d884fa143c"),
    ("LICENSE", "LICENSE", 8_308, "ca77173c071044fa3b827c105e55da74207a28c4ff393795a1e5a908ee993462"),
    ("NOTICE", "NOTICE", 1_430, "259104b007d67cde08eba9b3a18472202083025eb6947d23f5f6f4c00d38d0b8"),
];
/// Tries per file. Each try carries on from the bytes already saved.
const ATTEMPTS: u32 = 6;
/// No bytes for this long: the connection is stuck, start a new one (resuming).
const STALL: Duration = Duration::from_secs(45);

/// Downloads the model (141 MB). `progress(done_bytes, total_bytes)` is called as it goes.
/// An interrupted download carries on where it stopped (also after quitting the app), and
/// every file is checked against its SHA-256 before it is used.
pub fn download(dir: &Path, progress: &dyn Fn(u64, u64)) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let total: u64 = FILES.iter().map(|f| f.2).sum();
    let mut done = 0u64;
    for (name, remote, size, sha) in FILES {
        let dest = dir.join(name);
        if !(dest.is_file() && dest.metadata()?.len() == size) {
            fetch(REPO_URL, remote, &dest, size, sha, &|n| progress(done + n, total))?;
        }
        done += size;
    }
    if !is_ready(dir) {
        return Err(anyhow!("model files missing after download in {}", dir.display()));
    }
    Ok(())
}

/// HTTP client using the OS TLS stack (Security.framework / SChannel): no C toolchain needed to cross-build.
fn agent() -> ureq::Agent {
    use ureq::tls::{TlsConfig, TlsProvider};
    ureq::Agent::config_builder()
        .tls_config(TlsConfig::builder().provider(TlsProvider::NativeTls).build())
        .timeout_resolve(Some(Duration::from_secs(30)))
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(STALL))
        .build()
        .new_agent()
}

/// Remote file sizes, without downloading (for `poodpim download --check`).
pub fn remote_sizes() -> Result<Vec<(&'static str, u64)>> {
    FILES.iter().map(|&(name, remote, _, _)| Ok((name, remote_size(REPO_URL, remote)?))).collect()
}

fn remote_size(base: &str, file: &str) -> Result<u64> {
    let resp = agent().head(&format!("{base}/{file}")).call()?;
    let h = resp.headers();
    let v = h.get("x-linked-size").or_else(|| h.get("content-length")).ok_or_else(|| anyhow!("no size"))?;
    Ok(v.to_str()?.parse()?)
}

/// Downloads `file` to `dest` through `<dest>.part`, retrying and resuming, then checks it.
fn fetch(base: &str, file: &str, dest: &Path, size: u64, sha256: &str, progress: &dyn Fn(u64)) -> Result<()> {
    let part = part_path(dest);
    let mut last_err = None;
    let mut attempt = 0;
    let mut damaged = 0;
    let saved = || part.metadata().map(|m| m.len()).unwrap_or(0);
    while attempt < ATTEMPTS && damaged < 2 {
        let before = saved();
        if attempt > 0 {
            let wait = Duration::from_secs(2u64 << attempt.min(4)); // 4, 8, 16, 32, 32 s
            eprintln!("download {file}: retrying in {} s ({:#})", wait.as_secs(), last_err.as_ref().unwrap());
            std::thread::sleep(wait);
        }
        match fetch_once(base, file, &part, size, progress) {
            Ok(()) => {
                let got = sha256_of(&part)?;
                if got == sha256 {
                    std::fs::rename(&part, dest)?;
                    return Ok(());
                }
                // Download it once more from the start; a second bad copy is an error.
                let _ = std::fs::remove_file(&part);
                damaged += 1;
                last_err = Some(anyhow!("{file} is damaged (SHA-256 {got}, expected {sha256})"));
                attempt += 1;
            }
            Err(e) => {
                last_err = Some(e);
                // Tries that got some of the file don't count: a connection that keeps
                // dropping still gets there.
                attempt = if saved() > before { 1 } else { attempt + 1 };
            }
        }
    }
    Err(last_err.unwrap().context(format!("downloading {file}")))
}

fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    dest.with_file_name(name)
}

/// One request: asks for the bytes after those already in `part` and appends them.
fn fetch_once(base: &str, file: &str, part: &Path, size: u64, progress: &dyn Fn(u64)) -> Result<()> {
    let mut have = part.metadata().map(|m| m.len()).unwrap_or(0);
    if have > size {
        std::fs::remove_file(part)?;
        have = 0;
    }
    if have == size {
        progress(have);
        return Ok(());
    }
    let mut req = agent().get(&format!("{base}/{file}"));
    if have > 0 {
        req = req.header("Range", format!("bytes={have}-"));
    }
    let resp = req.call()?;
    // 206 = the rest of the file, from where we asked (checked); anything else = all of it.
    let resumed = resp.status().as_u16() == 206
        && resp.headers().get("content-range").and_then(|v| v.to_str().ok()).is_some_and(|v| v.starts_with(&format!("bytes {have}-")));
    if !resumed {
        have = 0;
    }
    let mut out = OpenOptions::new().create(true).write(true).append(resumed).truncate(!resumed).open(part)?;
    let mut reader = resp.into_body().into_with_config().limit(size).reader();
    let mut buf = vec![0u8; 1 << 20];
    let mut n = have;
    progress(n);
    loop {
        let k = reader.read(&mut buf).context("connection lost")?;
        if k == 0 {
            break;
        }
        out.write_all(&buf[..k])?;
        n += k as u64;
        progress(n);
    }
    out.flush()?;
    if n != size {
        bail!("got {n} of {size} bytes");
    }
    Ok(())
}

fn sha256_of(path: &Path) -> Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let k = f.read(&mut buf)?;
        if k == 0 {
            break;
        }
        h.update(&buf[..k]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}
}
```

This removes `ZIP_NAME`, `DATA_NAME`, `REQUIRED`, `DECODER_INT8`, `RELEASE_URL`, `encoder_path`, `decoder_path`, `is_fp32_only`, `remove_fp32`, `download_decoder_int8` and the 2.0 `FILES`.

- [ ] **Step 4: Run the model tests to see them pass**

Run: `cargo test --lib model::tests`
Expected: `test result: ok. 11 passed; 0 failed` (4 existing, 7 new). The build of the whole crate still fails until Step 5: `app.rs` uses the removed items.

- [ ] **Step 5: Remove the fp32/int8 upgrade code from `src/app.rs`, and run the cleanup**

1. In `enum UserEvent`, delete:

```rust
    /// The int8 decoder was added to a model downloaded before it existed.
    DecoderInt8(Result<(), String>),
```

and:

```rust
    /// Answer to "replace the old model with the smaller one?".
    ModelUpgradeAnswer(bool),
    ModelUpgradeProgress(u64, u64),
    ModelUpgradeDone(Result<(), String>),
```

2. In `struct App`, delete:

```rust
    /// The smaller model is being downloaded / is ready to replace the loaded one.
    model_upgrading: bool,
    model_swap_pending: bool,
    remove_fp32_after_load: bool,
    /// Fetching the int8 decoder was started this session (tried again at the next launch).
    decoder_int8_started: bool,
```

and in the initialiser delete `model_upgrading: false,`, `model_swap_pending: false,`, `remove_fp32_after_load: false,` and `decoder_int8_started: false,`.

3. In the `Event::NewEvents(StartCause::Init)` arm, replace:

```rust
                if app.state == State::NeedsModel {
                    app.offer_download();
                } else if app.state == State::Idle || app.state == State::Loading {
                    if app.state == State::Idle {
                        app.announce_ready();
                    }
                    app.offer_model_upgrade();
                }
```

with:

```rust
                if app.state == State::NeedsModel {
                    app.offer_download();
                } else if app.state == State::Idle {
                    app.announce_ready();
                }
                // OpenThai2.0's files that couldn't be deleted last time (Windows: still open).
                app.remove_old_model(true);
```

4. In `UserEvent::ModelLoaded`, replace the block from `// The int8 model loaded fine:` to `self.fetch_decoder_int8();` with:

```rust
                        // 2.1 works on this computer: OpenThai2.0's files can go (spec §3).
                        self.remove_old_model(false);
```

5. In `fn handle`, delete the arms `UserEvent::ModelUpgradeAnswer(yes) => { … }`, `UserEvent::ModelUpgradeProgress(done, total) => { … }`, `UserEvent::ModelUpgradeDone(r) => { … }` and `UserEvent::DecoderInt8(r) => match r { … },`.

6. Replace `fn fetch_decoder_int8` and `fn offer_model_upgrade` (both whole, with their doc comments) with:

```rust
    /// Deletes OpenThai2.0's files (model::remove_old_model): after 2.1 has loaded, or at
    /// start (`retry`) only if an earlier try left some. Not with POODPIM_MODEL_DIR (a test or
    /// eval setup): then the data folder's 2.0 copy isn't this run's to delete. File deletes
    /// only, on the event loop: no thread, no event.
    fn remove_old_model(&self, retry: bool) {
        if std::env::var_os("POODPIM_MODEL_DIR").is_some() {
            return;
        }
        let data = model::app_dir(dirs::data_dir());
        if retry && !data.join(model::OLD_MARKER).exists() {
            return;
        }
        if model::remove_old_model(&data, &model::model_dir()) == model::OldModel::Retry {
            eprintln!("some of OpenThai2.0's files are in use: trying again at the next start");
        }
    }
```

7. In `fn offer_pending_update`, delete the block:

```rust
        if self.model_swap_pending && self.cfg.backend == Backend::Local {
            // Load the model again with the new files (int8 encoder or decoder) in place.
            self.model_swap_pending = false;
            if self.asleep {
                return; // freed when idle: the next recording loads the new files anyway
            }
            self.remove_fp32_after_load = true;
            self.asr = None;
            self.load_gen += 1;
            self.start_loading();
            return;
        }
```

- [ ] **Step 6: Drop `model_upgrade_declined` from `src/config.rs`**

Delete these lines (serde ignores the key in existing config files; `Config` has no `deny_unknown_fields`):

```rust
    /// Said "later" to replacing the old full-precision model with the smaller int8 one.
    pub model_upgrade_declined: bool,
```

and `model_upgrade_declined: false,` in `Default`.

- [ ] **Step 7: Build, test, clippy, and check nothing 2.0 is left in the code**

Run: `cargo build && cargo test && cargo clippy --all-targets -- -D warnings`
Expected: builds; all tests pass; no warnings.

Run: `git grep -n -E 'DECODER_INT8|decoder_int8|is_fp32_only|remove_fp32|offer_model_upgrade|ModelUpgrade|model_swap_pending|model_upgrade_declined|encoder_path|decoder_path|tokens\.txt' -- src`
Expected: matches only in `src/model.rs` (`OLD_FILES` and its tests).

- [ ] **Step 8: Commit**

```bash
git add src/model.rs src/app.rs src/config.rs
git commit -m "$(cat <<'EOF'
model: OpenThai2.1 files from iApp's pinned revision; remove 2.0's files after 2.1 loads

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 8: App text: download prompt with the licence line, sizes, uninstall, help, env defaults

**Files:**
- Modify: `src/model.rs` (`SIZE_TEXT`, `progress_text`, tests)
- Modify: `src/app.rs`, `src/main.rs`, `src/update.rs`, `src/config.rs`, `uninstall.sh`, `assets/settings.html`

Threads, locks, callbacks: none added. `offer_download` keeps its existing dialog thread and its single `DownloadAnswer` event. The uninstall dialogs are unchanged in shape.

- [ ] **Step 1: Write the failing tests**

Append to `mod tests` in `src/model.rs`:

```rust
    #[test]
    fn download_progress_for_people() {
        assert_eq!(super::progress_text(12_400_000, 141_277_790), "12 / 141 MB");
    }

    #[cfg(feature = "desktop")]
    #[test]
    fn the_size_people_see_is_the_download() {
        let total: u64 = super::download::FILES.iter().map(|f| f.2).sum();
        assert_eq!(format!("{} MB", (total as f64 / 1e6).round()), super::SIZE_TEXT);
    }
```

- [ ] **Step 2: Run them to see them fail, and list the old texts**

Run: `cargo test --lib model::tests`
Expected: FAIL to compile: `cannot find function progress_text`, `cannot find value SIZE_TEXT`.

Run: `git grep -n -E '1 GB|2\.4 GB|0\.75 GB|~3 GB|OpenThai 2\.0|ภาษาไทยอย่างเดียว' -- src assets uninstall.sh`
Expected: matches in `src/app.rs`, `src/main.rs`, `src/config.rs`, `assets/settings.html` and `uninstall.sh`. After this task the command prints nothing.

- [ ] **Step 3: Add `SIZE_TEXT` and `progress_text` to `src/model.rs` (after `FOLDER`)**

```rust
/// What the download weighs, for people (the sizes in `download::FILES` add up to it).
pub const SIZE_TEXT: &str = "141 MB";

/// Download progress for people: "12 / 141 MB".
pub fn progress_text(done: u64, total: u64) -> String {
    format!("{} / {} MB", (done as f64 / 1e6).round(), (total as f64 / 1e6).round())
}
```

Run: `cargo test --lib model::tests`
Expected: `test result: ok. 13 passed`.

- [ ] **Step 4: The download prompt with the licence line (`src/app.rs`)**

Add near the other constants at the top of `app.rs`:

```rust
/// The model's licence in one line (spec §3), shown before it is downloaded.
const MODEL_LICENCE: &str = "โมเดลใช้ OpenThai Community License 1.0: ใช้ฟรี ยกเว้นองค์กรรายได้เกิน 10 ล้านดอลลาร์ต่อปีที่ใช้เชิงพาณิชย์ ต้องขอ Enterprise License จาก iApp";
```

Replace `fn offer_download` with:

```rust
    /// Local backend without a model: offer to download it. Someone coming from a version with
    /// OpenThai2.0 is told why a model is wanted again.
    fn offer_download(&mut self) {
        if self.dialog_open {
            return;
        }
        self.dialog_open = true;
        let size = model::SIZE_TEXT;
        let first = if model::has_old_model(&model::app_dir(dirs::data_dir())) {
            format!(
                "PoodPim เปลี่ยนมาใช้โมเดลถอดเสียงรุ่นใหม่ OpenThai2.1 ASR Edge ซึ่งเล็กและเร็วกว่ารุ่นเดิม\n\n\
                 ต้องดาวน์โหลดก่อน ขนาด {size} (ครั้งเดียว) พอรุ่นใหม่ใช้งานได้ แอปจะลบรุ่นเดิมให้ (คืนพื้นที่ราว 1 GB)"
            )
        } else {
            format!("ยังไม่มีโมเดลถอดเสียงในเครื่องนี้\n\nโหมด Local ต้องดาวน์โหลดโมเดลก่อน ขนาด {size} (ครั้งเดียว)")
        };
        let text = format!(
            "{first}\n\nระหว่างดาวน์โหลดดูความคืบหน้าได้ในเมนู 🎙\n\n{MODEL_LICENCE}\n\n\
             หรือเลือก \"เซิร์ฟเวอร์ของทีม\" ในเมนู 🎙 › Settings… เพื่อถอดเสียงบนเซิร์ฟเวอร์แทน\n\nดาวน์โหลดเลยไหม?"
        );
        let p = self.proxy.clone();
        std::thread::spawn(move || {
            let yes = platform::confirm(&text, "ดาวน์โหลด", "ไว้ทีหลัง");
            let _ = p.send_event(UserEvent::DownloadAnswer(yes));
        });
    }
```

- [ ] **Step 5: Sizes, status and uninstall in `src/app.rs`**

- In `build_ui`: `let download = MenuItem::new("Download model (1 GB)", true, None);` → `let download = MenuItem::new(format!("Download model ({})", model::SIZE_TEXT), true, None);`
- In `ready_text`: `Backend::Local => "Ready · Local (OpenThai 2.0 ASR)".into(),` → `Backend::Local => "Ready · Local (OpenThai2.1 ASR Edge)".into(),`
- In `start_backend`: `self.asr = None; // free the ~3 GB local model` → `self.asr = None; // free the local model`
- In `UserEvent::Download(done, total)`: `self.status_text = format!("Downloading model… {:.1} / {:.1} GB", done as f64 / 1e9, total as f64 / 1e9);` → `self.status_text = format!("Downloading model… {}", model::progress_text(done, total));`
- In `ask_uninstall`, replace `let has_model = model::is_ready(&model::model_dir());` with:

```rust
        let has_model = model::is_ready(&model::model_dir()) || model::has_old_model(&model::app_dir(dirs::data_dir()));
        let question = format!("ลบโมเดลถอดเสียง ({}) ด้วยไหม?\n\nถ้าเก็บไว้ ติดตั้งใหม่ภายหลังจะไม่ต้องดาวน์โหลดซ้ำ", model::SIZE_TEXT);
```

  and in the same function, replace the literal `"ลบโมเดลถอดเสียง (2.4 GB) ด้วยไหม?\n\nถ้าเก็บไว้ ติดตั้งใหม่ภายหลังจะไม่ต้องดาวน์โหลดซ้ำ",` with `&question,`.
- In the file-job notice (`ซึ่งใช้หน่วยความจำเพิ่มราว 1 GB ระหว่างถอด`): `1 GB` → `0.5 GB`.
- In `file_model_check`: `ต้องมีโมเดลถอดเสียงในเครื่องก่อน (1 GB)` → `ต้องมีโมเดลถอดเสียงในเครื่องก่อน (141 MB)`.

- [ ] **Step 6: `src/main.rs` help, Windows uninstall, download progress**

- USAGE: `  poodpim download [--check]      download the OpenThai ASR model (~1 GB)` → `  poodpim download [--check]      download the OpenThai2.1 ASR Edge model (141 MB)`
- In `fn uninstall` (Windows), replace:

```rust
    let delete_model = model::is_ready(&model::model_dir())
        && platform::confirm(
            "ลบโมเดลถอดเสียง (2.4 GB) ด้วยไหม?\n\nกด OK = ลบ, Cancel = เก็บไว้ (ติดตั้งใหม่ภายหลังจะไม่ต้องดาวน์โหลดซ้ำ)",
            "OK",
            "Cancel",
        );
```

  with:

```rust
    let has_model = model::is_ready(&model::model_dir()) || model::has_old_model(&model::app_dir(dirs::data_dir()));
    let delete_model = has_model
        && platform::confirm(
            &format!(
                "ลบโมเดลถอดเสียง ({}) ด้วยไหม?\n\nกด OK = ลบ, Cancel = เก็บไว้ (ติดตั้งใหม่ภายหลังจะไม่ต้องดาวน์โหลดซ้ำ)",
                model::SIZE_TEXT
            ),
            "OK",
            "Cancel",
        );
```

- In `fn download`: `eprint!("\r{pct:3}%  {:.2} / {:.2} GB", done as f64 / 1e9, total as f64 / 1e9);` → `eprint!("\r{pct:3}%  {}", model::progress_text(done, total));`

- [ ] **Step 7: Windows uninstall keeps the 2.1 folder (`src/update.rs`)**

In `win::uninstall`, replace:

```rust
            for e in entries.flatten().filter(|e| e.file_name() != "openthai-asr") {
```

with:

```rust
            // Keep the model the user wants to keep; OpenThai2.0's folder is no use to any version now.
            for e in entries.flatten().filter(|e| e.file_name() != crate::model::FOLDER) {
```

- [ ] **Step 8: `uninstall.sh` (macOS)**

- Line 3: `# permissions, and, if you say so, the downloaded model (2.4 GB).` → `# permissions, and, if you say so, the downloaded model (141 MB).`
- Replace the `if [ "$MODEL" = ask ]; then … fi` block with:

```sh
if [ "$MODEL" = ask ]; then
  MODEL=no
  if [ -d "$DATA/openthai2.1-asr-edge" ] || [ -d "$DATA/openthai-asr" ]; then
    SIZE=$(du -shc "$DATA/openthai2.1-asr-edge" "$DATA/openthai-asr" 2>/dev/null | tail -1 | cut -f1)
    ask "ลบโมเดลถอดเสียง ($SIZE) ด้วยไหม? ถ้าเก็บไว้ ติดตั้งใหม่แล้วไม่ต้องดาวน์โหลดซ้ำ" && MODEL=yes
  fi
fi
```

- Replace the keep branch:

```sh
elif [ -d "$DATA" ]; then
  find "$DATA" -mindepth 1 -maxdepth 1 ! -name openthai-asr -exec rm -rf {} +
  echo "ลบการตั้งค่าแล้ว (เก็บโมเดลไว้ที่ $DATA/openthai-asr)"
fi
```

  with:

```sh
elif [ -d "$DATA" ]; then
  # OpenThai2.0's folder (openthai-asr) goes too: no version uses it any more.
  find "$DATA" -mindepth 1 -maxdepth 1 ! -name openthai2.1-asr-edge -exec rm -rf {} +
  echo "ลบการตั้งค่าแล้ว (เก็บโมเดลไว้ที่ $DATA/openthai2.1-asr-edge)"
fi
```

Run: `sh -n uninstall.sh`
Expected: no output.

- [ ] **Step 9: `assets/settings.html` and `src/config.rs`**

- `<div class="hint">ดาวน์โหลดครั้งเดียว ขนาด 1 GB</div></div>` → `<div class="hint">ดาวน์โหลดครั้งเดียว ขนาด 141 MB · โมเดลใช้ OpenThai Community License 1.0 (ใช้ฟรี ยกเว้นองค์กรรายได้เกิน 10 ล้านดอลลาร์ต่อปีที่ใช้เชิงพาณิชย์)</div></div>`
- `<div class="hint">พิมพ์คำอังกฤษเป็นตัวอักษรอังกฤษ เช่น deploy, server · ปิด = ภาษาไทยอย่างเดียว</div></div>` → `<div class="hint">ใช้คำศัพท์ของฉันช่วยถอดคำอังกฤษ เช่น deploy, server · ปิด = ถอดแบบไม่ใช้คำศัพท์</div></div>` (Finding 8: the user confirms the wording)
- `<div class="hint">คืนราว 0.75 GB · …` → `<div class="hint">คืนราว 0.5 GB · …` (the rest of the line unchanged)
- `config.rs`: `/// Thai + English prompt (63) instead of Thai only (32).` → `/// Thai + English: decode with the user's vocabulary (beam search); off: greedy decoding only.`
- `config.rs`: `/// Free the local model's memory (~0.75 GB) after a while without dictation; it loads` → `/// Free the local model's memory (~0.5 GB) after a while without dictation; it loads`

- [ ] **Step 10: Check the env defaults (set in Task 5)**

Run: `git grep -n -E 'POODPIM_(BONUS|BEAM_BLANK_BIAS|BEAM|BEAM_RESERVE)"' -- src/asr.rs`
Expected: `"POODPIM_BEAM", 6`, `"POODPIM_BONUS", 1.0`, `"POODPIM_BEAM_BLANK_BIAS", 0.0`, `"POODPIM_BEAM_RESERVE", 2`.

- [ ] **Step 11: Build, test, clippy (macOS and the Windows-only code)**

Run: `cargo test && cargo clippy --all-targets -- -D warnings`
Expected: all pass; no warnings.

Run: `cargo xwin clippy --target x86_64-pc-windows-msvc -- -D warnings`
Expected: `Finished` with no warnings. This compiles `main.rs`'s `uninstall` and `update.rs`'s `win::uninstall`, which the macOS build skips.

Run: `git grep -n -E '1 GB|2\.4 GB|0\.75 GB|~3 GB|OpenThai 2\.0|ภาษาไทยอย่างเดียว' -- src assets uninstall.sh`
Expected: one match only: the upgrader prompt's `(คืนพื้นที่ราว 1 GB)` in `src/app.rs`, which is right (2.0's size).

- [ ] **Step 12: Commit**

```bash
git add src/model.rs src/app.rs src/main.rs src/update.rs src/config.rs uninstall.sh assets/settings.html
git commit -m "$(cat <<'EOF'
app: download prompt with the model licence, 141 MB sizes, uninstall keeps the 2.1 folder

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 9: Licence and documents (spec §5)

**Files:**
- Modify: `README.md`, `README.th.md`, `docs/how-it-works.md`, `scripts/make-notices.sh`, `scripts/share/install-th.txt`, `scripts/share/install-th-windows.txt`
- Regenerate: `THIRD-PARTY-NOTICES.txt`

Threads, locks, callbacks: not applicable (documents).

- [ ] **Step 1: The failing check**

Run: `git grep -n -E 'OpenMDW|OpenThai2\.0-ASR-Streaming|openthai2p0|1 GB|1–2 GB' -- README.md README.th.md docs/how-it-works.md scripts THIRD-PARTY-NOTICES.txt`
Expected: matches in every file listed. After this task, matches remain only in the "Moving off OpenThai2.0" history line of `docs/how-it-works.md`.

- [ ] **Step 2: `README.md`**

- Badge (line 20): `https://openthai.ai/openthai2p0-asr-streaming?ref=powered-by` → `https://openthai.ai/openthai2p1-asr-edge?ref=powered-by` (the page exists: HTTP 200).
- Line 57: `offers to download the speech model (1 GB, once). The zips on the` → `offers to download the speech model (141 MB, once). The zips on the`
- Line 152: `(\`poodpim download\`). While it runs it uses 1–2 GB of memory on top of the app.` → `(\`poodpim download\`). While it runs it uses about 0.5 GB of memory on top of the app.`
- Line 161: `| \`poodpim download [--check]\` | download the model (~1 GB) |` → `| \`poodpim download [--check]\` | download the model (141 MB) |`
- Line 173: `| Needs | the model (1 GB) and ~1 GB of memory | internet, a server URL and API key |` → `| Needs | the model (141 MB) and ~0.5 GB of memory | internet, a server URL and API key |`
- Thanks section, replace the two lines with:

```markdown
Speech recognition by [OpenThai2.1 ASR Edge](https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205)
from iApp Technology, part of the OpenThai project.
```

- Licence section, replace the "The speech model" bullet with:

```markdown
- **The speech model**, [OpenThai2.1 ASR Edge](https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205)
  by iApp Technology, isn't in this repository or in the app: the app downloads it from Hugging
  Face, with its `LICENSE` and `NOTICE`, into the model folder. It is under the OpenThai
  Community License 1.0. It is free for personal use, research and testing, and for commercial
  use by organisations earning USD 10 million a year or less. A larger organisation needs an
  Enterprise License from iApp before commercial use (sale@iapp.co.th).
```

- [ ] **Step 3: `README.th.md`**

- Badge (line 20): the same URL change as in README.md.
- Line 56: `- เปิดแอปครั้งแรก แอปจะถามให้ดาวน์โหลดโมเดลถอดเสียง (1 GB ครั้งเดียว)` → `- เปิดแอปครั้งแรก แอปจะถามให้ดาวน์โหลดโมเดลถอดเสียง (141 MB ครั้งเดียว)`
- Line 145: `ระหว่างถอดใช้หน่วยความจำเพิ่มราว 1–2 GB นอกเหนือจากตัวแอป` → `ระหว่างถอดใช้หน่วยความจำเพิ่มราว 0.5 GB นอกเหนือจากตัวแอป`
- Line 152: `| \`poodpim download [--check]\` | ดาวน์โหลดโมเดล (~1 GB) |` → `| \`poodpim download [--check]\` | ดาวน์โหลดโมเดล (141 MB) |`
- Line 166: `| ต้องมี | โมเดล 1 GB และ RAM ราว 1 GB | …` → `| ต้องมี | โมเดล 141 MB และ RAM ราว 0.5 GB | …` (the rest of the row unchanged)
- Thanks section, replace the two lines with:

```markdown
ถอดเสียงด้วยโมเดล [OpenThai2.1 ASR Edge](https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205)
ของ iApp Technology ในโครงการ OpenThai
```

- Licence section, replace the "โมเดลถอดเสียง" bullet with:

```markdown
- **โมเดลถอดเสียง** [OpenThai2.1 ASR Edge](https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205) ของ iApp Technology ไม่ได้อยู่ใน repo นี้และไม่ได้ฝังอยู่ในแอป แอปดาวน์โหลดจาก Hugging Face พร้อมไฟล์ `LICENSE` และ `NOTICE` ของโมเดล ใช้สัญญาอนุญาต OpenThai Community License 1.0: ใช้ฟรีสำหรับงานส่วนตัว งานวิจัย และการทดลอง และใช้เชิงพาณิชย์ได้ฟรีถ้าองค์กรมีรายได้ไม่เกิน 10 ล้านดอลลาร์สหรัฐต่อปี องค์กรที่ใหญ่กว่านั้นต้องขอ Enterprise License จาก iApp ก่อนใช้เชิงพาณิชย์ (sale@iapp.co.th)
```

- [ ] **Step 4: `docs/how-it-works.md`**

- In the Pipeline block, replace the two middle lines:

```
  → cut at pauses → log-mel (80 bands, normalised per band, NeMo settings) → encoder.onnx
  → TDT beam search over decoder_joint.onnx (with the vocabulary as hotwords)
```

- Replace the paragraph `The model is [iapp/OpenThai2.0-ASR-Streaming-ONNX](…)` … `which is ~2× slower here.` with:

```markdown
The model is [iapp/OpenThai2.1-ASR-Edge-20261205](https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205),
a 33M-parameter FastConformer with a TDT decoder: each step also predicts how many 80 ms frames
to move on, so silence passes in a few steps. It runs with ONNX Runtime, linked statically into
one Rust binary (~22 MB). Sessions are pinned to the CPU: ort's default device policy sends the
model to CoreML on macOS, which was ~2× slower (measured with OpenThai2.0). Versions up to
1.0.10 used OpenThai2.0 ASR Streaming (640M parameters, RNN-T, ~1 GB).
```

- Replace the **Hotwords** bullet with:

```markdown
- **Hotwords.** Words in the user's vocabulary file are favoured while decoding. The file is
  created from [assets/vocabulary.txt](../assets/vocabulary.txt), ~340 tech terms and words
  Thai developers say in English. Decoding is a TDT beam search with 6 hypotheses. Each
  hypothesis is on its own frame, and those on the earliest frame go through the decoder in one
  batched call, with up to 10 pieces per 80 ms frame. The terms are kept in a character trie,
  so any way the model splits a word into pieces matches. Each matching piece earns a bonus of
  1.0, which is taken back if the match fails. The list is reloaded when the file changes and
  sent to the serverless backend in the `x-poodpim-vocabulary` header. An empty list means
  plain greedy decoding.
```

- In the **The model's own reading is kept too** bullet: `So besides the 6 best, the beam keeps the 2 best by the model's score alone. On both sets` → `So besides the 6 best, the beam keeps the 2 best by the model's score alone. With OpenThai2.0, on both sets`
- In the **Unsure words glow** bullet: `On the tech and BA clips this flagged about 7–8% of the text, and close to 60% of what it flagged was wrong (about 20% of all text is).` → `In the prototype (asr-eval lab/ot21) this flagged 10 / 6 / 6% of the text on the user's recordings / tech / BA clips, and 53 / 63 / 74% of what it flagged was wrong (11–25% of all text is).`
- Replace the two paragraphs from `Measured on [tools/asr-eval](../tools/asr-eval/eval.py)` to `from 28.1% to 26.2%.` with:

```markdown
Measured with asr-eval's prototype of this decoder (lab/ot21, RESULTS.md), as CER after the
app's clean-up on the user's own recordings / 60 tech clips / 36 BA clips:

| Decoding | CER (mine / tech / BA) |
|---|---|
| greedy | 13.71 / 23.86 / 24.71% |
| beam with the vocabulary | 10.73 / 23.65 / 24.69% |
| a bonus of 2.0 per piece (OpenThai2.0's setting) | 13.23 / 25.14 / 26.76% |

- With the vocabulary, the English words found on the user's recordings went from 67% to 78%.
- The bonus of 2.0 pulled in terms that weren't said.
- Short words that sound like Thai ones (LINE ~ "ไลน์") cause false matches, so the default
  list leaves them out. It also leaves out "Facebook", which turned "เฟส", phase, into Facebook.
- The BA clips' subtitles are partly machine-made, so their CER is only good for comparing
  conditions.
```

- In "Transcribing a file": `at 1.16 GB footprint for the whole app, against 0.65 GB idle with the model.` → `at 1.16 GB footprint for the whole app, against 0.65 GB idle with the model (measured with OpenThai2.0).`
- Replace the whole `## The model` section (up to `## Serverless backend`) with:

```markdown
## The model

OpenThai2.1 ASR Edge is downloaded once (141 MB: `encoder.onnx` 115 MB, `decoder_joint.onnx`
26 MB, `tokenizer.model`, `meta.json`, `LICENSE`, `NOTICE`). It comes from a fixed revision of
iApp's Hugging Face repo and goes into `$POODPIM_MODEL_DIR` or the per-user data folder:

- macOS: `~/Library/Application Support/poodpim/openthai2.1-asr-edge`
- Windows: `%APPDATA%\poodpim\openthai2.1-asr-edge`

The download carries on where it stopped after a dropped connection or a restart, and each
file is checked against its SHA-256 before use.

- **fp32.** An int8 build halves the download and decodes ~25% faster. In the prototype,
  though, its greedy CER on the user's recordings was 1.55 points worse (13.23 → 14.78%), so
  fp32 ships. The fp32 files also come straight from iApp's repo, unchanged.
- **Tokens** are read from `tokenizer.model` when the model loads, by a small protobuf reader
  ([src/tokenizer.rs](../src/tokenizer.rs)). So no part of the model is built into the app.
- **Moving off OpenThai2.0.** Versions up to 1.0.10 kept OpenThai2.0 ASR Streaming (int8,
  ~1 GB) in `poodpim/openthai-asr`.
  - A newer version that finds only that folder offers the 2.1 download.
  - Once 2.1 has loaded, the app deletes 2.0's files there by name, and then the folder if it
    is empty. A link is removed, never what it points to, and anything else in the folder stays.
  - Windows won't delete a file that is still open. Such a file is tried again at the next
    start; `.remove-2.0` in the data folder marks that.
- **Licence.** The model is under the OpenThai Community License 1.0. It is free for personal
  use, research and testing, and for commercial use by organisations earning USD 10 million a
  year or less. A larger organisation needs iApp's Enterprise License (sale@iapp.co.th) before
  commercial use. The download prompt says so in one line.

```

- In the Serverless table: `| Where | this computer (int8 model, ~1 GB RAM) | Lambda in ap-southeast-7 (int8 model) |` → `| Where | this computer (~0.5 GB RAM) | Lambda in ap-southeast-7 (the same model) |`, and `| Needs | model download (1 GB) | internet, server URL + API key |` → `| Needs | model download (141 MB) | internet, server URL + API key |`
- `"Free memory when idle" (off by default) frees the local model (~0.75 GB)` → `"Free memory when idle" (off by default) frees the local model (~0.5 GB)`
- Source map: `| [src/asr.rs](../src/asr.rs) | ONNX sessions, warm-up, beam search with hotwords |` → `| [src/asr.rs](../src/asr.rs) | ONNX sessions, warm-up, greedy TDT, TDT beam search with hotwords |`. After the `src/features.rs` row add `| [src/tokenizer.rs](../src/tokenizer.rs) | the pieces of tokenizer.model (minimal protobuf reader) |`. Change `| [src/model.rs](../src/model.rs) | model download and data folder |` → `| [src/model.rs](../src/model.rs) | model download, data folder, removing OpenThai2.0 |`.

- [ ] **Step 5: Install guides (shipped in the zips)**

In both `scripts/share/install-th.txt` and `scripts/share/install-th-windows.txt`:
- `ถอดเสียงในเครื่อง ไม่ต้องต่ออินเทอร์เน็ต (ยกเว้นตอนดาวน์โหลดโมเดลครั้งแรก 1 GB)` → `ถอดเสียงในเครื่อง ไม่ต้องต่ออินเทอร์เน็ต (ยกเว้นตอนดาวน์โหลดโมเดลครั้งแรก 141 MB)`
- `ใช้ RAM ราว 1 GB: เครื่อง RAM 8 GB ขึ้นไปใช้ได้สบาย` → `ใช้ RAM ราว 0.5 GB: เครื่อง RAM 8 GB ขึ้นไปใช้ได้สบาย`
- `ดาวน์โหลดโมเดลถอดเสียง (ครั้งเดียว 1 GB)` → `ดาวน์โหลดโมเดลถอดเสียง (ครั้งเดียว 141 MB)`

- [ ] **Step 6: Notices: the generator's text, then regenerate**

In `scripts/make-notices.sh`, replace:

```
comes with its own licence (LICENSE-DirectML.txt). The speech model is downloaded by the app
separately, under its own licence (OpenMDW-1.1, in the model folder).
```

with:

```
comes with its own licence (LICENSE-DirectML.txt). The speech model, OpenThai2.1 ASR Edge by
iApp Technology, is not part of the app: the app downloads it separately, under the OpenThai
Community License 1.0 (its LICENSE and NOTICE are in the model folder).
```

Run: `./scripts/make-notices.sh`
Expected: `wrote THIRD-PARTY-NOTICES.txt (N crate entries)`.

Run: `git diff --stat THIRD-PARTY-NOTICES.txt && git diff THIRD-PARTY-NOTICES.txt | head -30`
Expected: the header lines change. If crate entries change too, `Cargo.lock` has moved since the last regeneration (7a1840c). That is also correct to commit, because the notices must match the lock. This plan adds no crate.

- [ ] **Step 7: Run the check again**

Run: `git grep -n -E 'OpenMDW|OpenThai2\.0-ASR-Streaming|openthai2p0|1 GB|1–2 GB' -- README.md README.th.md docs/how-it-works.md scripts THIRD-PARTY-NOTICES.txt`
Expected: only `docs/how-it-works.md` lines that describe 2.0 as history ("~1 GB" in the model paragraph and in "Moving off OpenThai2.0").

- [ ] **Step 8: Commit**

```bash
git add README.md README.th.md docs/how-it-works.md scripts/make-notices.sh scripts/share/install-th.txt scripts/share/install-th-windows.txt THIRD-PARTY-NOTICES.txt
git commit -m "$(cat <<'EOF'
docs: OpenThai2.1 ASR Edge, 141 MB, OpenThai Community License 1.0 for the model

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 10: Lambda: S3 prefix `openthai21-edge/` (spec §6)

**Files:**
- Create: `deploy/lambda/upload-model.sh`
- Delete: `deploy/lambda/add-int8-decoder.sh`
- Modify: `deploy/lambda/setup.sh`, `deploy/lambda/deploy.sh`, `deploy/lambda/teardown.sh`, `deploy/lambda/README.md`, `src/bin/poodpim-lambda.rs`

Threads, locks, callbacks: the server code is unchanged (`asr.rs` is shared). It still has its one `OnceLock<Mutex<OpenThaiAsr>>`, and Lambda serves one request per instance.

- [ ] **Step 1: The failing check: fetch the model the way the server will**

Run: `./deploy/lambda/upload-model.sh --fetch-only`
Expected: FAIL: `No such file or directory`.

- [ ] **Step 2: Create `deploy/lambda/upload-model.sh` and make it executable**

```sh
#!/bin/sh
# Puts OpenThai2.1 ASR Edge in S3, where the Lambda downloads it on a cold start: iApp's files
# at the revision the app pins (src/model.rs), each checked against its SHA-256 first. Does
# nothing if the model is already there. setup.sh and deploy.sh run it.
#   ./deploy/lambda/upload-model.sh s3://bucket/openthai21-edge/ [region]
#   ./deploy/lambda/upload-model.sh --fetch-only    only download to target/hf-model/openthai21-edge
set -eu
cd "$(dirname "$0")/../.."

HF=https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205/resolve/783ff111a86527de0997a4ab9293a4b5fec84096
M=target/hf-model/openthai21-edge
# name in the model folder, path in the repo, SHA-256 (as in src/model.rs)
FILES="encoder.onnx onnx/encoder.onnx 8a0ea0e3d1b840b69cbc2feeabbf00e11a7c15ca9acc5928b88788cdaa7917e1
decoder_joint.onnx onnx/decoder_joint.onnx e6639872668e2707c9af28f59abca759940e5b5d308972df3fa077d25456c9e2
tokenizer.model onnx/tokenizer.model c822212df292d1f21ed12733a45e5c6dc646e9cb566026f88f47ec7827b6f3a6
meta.json onnx/meta.json 22a041ce7206149c640053c78f77f450bf4eea01fe0b26c244e3e8d884fa143c
LICENSE LICENSE ca77173c071044fa3b827c105e55da74207a28c4ff393795a1e5a908ee993462
NOTICE NOTICE 259104b007d67cde08eba9b3a18472202083025eb6947d23f5f6f4c00d38d0b8"

sha() { python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1"; }

if [ "${1:-}" != --fetch-only ]; then
  S3=${1%/}
  REGION=${2:-ap-southeast-7}
  # NOTICE goes up last: if it is there, the rest is too.
  if aws s3 ls --region "$REGION" "$S3/NOTICE" >/dev/null 2>&1; then
    echo "model already in $S3/"
    exit 0
  fi
fi
mkdir -p "$M"
echo "$FILES" | while read -r name path sum; do
  if [ ! -f "$M/$name" ] || [ "$(sha "$M/$name")" != "$sum" ]; then
    curl -fL --progress-bar -o "$M/$name" "$HF/$path"
  fi
  [ "$(sha "$M/$name")" = "$sum" ] || { echo "$name: SHA-256 does not match the pinned revision" >&2; exit 1; }
done
if [ "${1:-}" = --fetch-only ]; then
  echo "model in $M"
  exit 0
fi
for name in encoder.onnx decoder_joint.onnx tokenizer.model meta.json LICENSE NOTICE; do
  aws s3 cp --region "$REGION" --only-show-errors "$M/$name" "$S3/$name"
done
echo "uploaded the model to $S3/"
```

Run: `chmod +x deploy/lambda/upload-model.sh && git rm -q deploy/lambda/add-int8-decoder.sh`

- [ ] **Step 3: Run the check to see it pass**

Run: `./deploy/lambda/upload-model.sh --fetch-only && ls target/hf-model/openthai21-edge`
Expected: `model in target/hf-model/openthai21-edge`, then the six files.

Run: `POODPIM_MODEL_DIR=target/hf-model/openthai21-edge cargo run --release -- transcribe --no-vocabulary tests/audio/th1.wav`
Expected: one line with Thai text. This is the same folder layout the Lambda gets from S3.

- [ ] **Step 4: `setup.sh`**

- Header line 3: `#   S3 bucket with the int8 model (downloaded from Hugging Face), ECR repo + image,` → `#   S3 bucket with the model (OpenThai2.1 ASR Edge from Hugging Face), ECR repo + image,`
- Line 11: `# API key is kept. Needs: aws CLI (logged in), docker (with buildx), curl, unzip, python3.` → `# API key is kept. Needs: aws CLI (logged in), docker (with buildx), curl, python3.`
- `for tool in aws docker curl unzip python3; do` → `for tool in aws docker curl python3; do`
- `PREFIX=openthai-asr-int8` → `PREFIX=openthai21-edge`; delete the `HF=…` line.
- Replace everything from `step "Model (OpenThai2.0-ASR-Streaming, int8) in s3://$BUCKET/$PREFIX/"` through `./deploy/lambda/add-int8-decoder.sh "s3://$BUCKET/$PREFIX/" "$REGION"` with:

```sh
step "Model (OpenThai2.1 ASR Edge) in s3://$BUCKET/$PREFIX/"
./deploy/lambda/upload-model.sh "s3://$BUCKET/$PREFIX/" "$REGION"
```

- In the existing-function branch, after the `KEY=$(python3 -c …)` line and before `echo "code updated"`, add:

```sh
  # Point the function at this model (one set up for OpenThai2.0 used another prefix).
  python3 - "$TMP/env.json" "s3://$BUCKET/$PREFIX/" > "$TMP/env-new.json" <<'PY'
import json, sys
v = json.load(open(sys.argv[1])) or {}
v["POODPIM_MODEL_S3"] = sys.argv[2]
print(json.dumps({"Variables": v}))
PY
  aws lambda update-function-configuration --region "$REGION" --function-name "$NAME" \
    --description "PoodPim Thai dictation: OpenThai2.1 ASR Edge (ONNX)" \
    --environment "file://$TMP/env-new.json" >/dev/null
  aws lambda wait function-updated-v2 --region "$REGION" --function-name "$NAME"
  rm -f "$TMP/env.json" "$TMP/env-new.json"
```

- In the create branch's JSON: `"Description": "PoodPim Thai dictation: OpenThai2.0-ASR-Streaming (ONNX, int8)",` → `"Description": "PoodPim Thai dictation: OpenThai2.1 ASR Edge (ONNX)",`

- [ ] **Step 5: `deploy.sh` (moves a 2.0 function on the way)**

Replace the whole file with:

```sh
#!/bin/sh
# Rebuild the Lambda image and roll it out to an existing function made by setup.sh.
#   NAME=poodpim-asr REGION=ap-southeast-7 ./deploy/lambda/deploy.sh
# (The original deployment is named thocr-asr: NAME=thocr-asr ./deploy/lambda/deploy.sh)
# A function still set up for OpenThai2.0 is moved to OpenThai2.1 on the way:
#   - the model goes into the same bucket, under openthai21-edge/;
#   - the function's role is allowed to read it;
#   - the function is pointed at it once the new code is in place.
set -eu
cd "$(dirname "$0")/../.."

REGION=${REGION:-ap-southeast-7}
NAME=${NAME:-${FUNCTION:-poodpim-asr}}
PREFIX=openthai21-edge
ACCT=$(aws sts get-caller-identity --query Account --output text)
REG=$ACCT.dkr.ecr.$REGION.amazonaws.com
TAG=v$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)-$(date +%Y%m%d%H%M%S)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
umask 077

MODEL_S3=$(aws lambda get-function-configuration --region "$REGION" --function-name "$NAME" \
  --query 'Environment.Variables.POODPIM_MODEL_S3 || Environment.Variables.THOCR_MODEL_S3' --output text)
NEW_S3=
case $MODEL_S3 in
  None | "" | */$PREFIX/) ;;
  s3://*)
    BUCKET=$(printf '%s' "$MODEL_S3" | sed 's#^s3://\([^/]*\).*#\1#')
    NEW_S3=s3://$BUCKET/$PREFIX/
    ./deploy/lambda/upload-model.sh "$NEW_S3" "$REGION"
    ROLE=$(aws lambda get-function-configuration --region "$REGION" --function-name "$NAME" --query Role --output text | sed 's#.*/##')
    aws iam put-role-policy --role-name "$ROLE" --policy-name model-read-openthai21 --policy-document \
      "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":\"s3:GetObject\",\"Resource\":\"arn:aws:s3:::$BUCKET/$PREFIX/*\"},{\"Effect\":\"Allow\",\"Action\":\"s3:ListBucket\",\"Resource\":\"arn:aws:s3:::$BUCKET\",\"Condition\":{\"StringLike\":{\"s3:prefix\":[\"$PREFIX/*\"]}}}]}"
    ;;
esac

docker buildx build --platform linux/arm64 --provenance=false --load -f deploy/lambda/Dockerfile -t "$NAME:build" .
# Fetch first: in a pipe, sh would hide an aws failure behind a vague docker error.
ECR_PASS=$(aws ecr get-login-password --region "$REGION")
printf '%s' "$ECR_PASS" | docker login --username AWS --password-stdin "$REG" >/dev/null
docker tag "$NAME:build" "$REG/$NAME:$TAG"
docker push --quiet "$REG/$NAME:$TAG" >/dev/null
aws lambda update-function-code --region "$REGION" --function-name "$NAME" --image-uri "$REG/$NAME:$TAG" >/dev/null
aws lambda wait function-updated-v2 --region "$REGION" --function-name "$NAME"

if [ -n "$NEW_S3" ]; then
  aws lambda get-function-configuration --region "$REGION" --function-name "$NAME" \
    --query 'Environment.Variables' --output json > "$TMP/env.json"
  python3 - "$TMP/env.json" "$NEW_S3" > "$TMP/env-new.json" <<'PY'
import json, sys
v = json.load(open(sys.argv[1])) or {}
v["POODPIM_MODEL_S3"] = sys.argv[2]
print(json.dumps({"Variables": v}))
PY
  aws lambda update-function-configuration --region "$REGION" --function-name "$NAME" \
    --description "PoodPim Thai dictation: OpenThai2.1 ASR Edge (ONNX)" \
    --environment "file://$TMP/env-new.json" >/dev/null
  aws lambda wait function-updated-v2 --region "$REGION" --function-name "$NAME"
  echo "moved $NAME to the OpenThai2.1 model in $NEW_S3"
fi
echo "deployed $NAME:$TAG ($REGION)"
```

- [ ] **Step 6: `teardown.sh`**

Before `aws iam detach-role-policy …`, add:

```sh
aws iam delete-role-policy --role-name "$ROLE" --policy-name model-read-openthai21 2>/dev/null
```

- [ ] **Step 7: `deploy/lambda/README.md` and the server's doc comment**

- Replace the paragraph `It downloads the int8 model from Hugging Face (and the int8 decoder …) into a private S3 bucket, builds and pushes` with `It downloads OpenThai2.1 ASR Edge from Hugging Face (iApp's files at the revision the app pins, checked against their SHA-256) into a private S3 bucket, builds and pushes`. Keep the rest of that paragraph.
- Replace `# (also puts the int8 decoder next to the model of a deployment made before it existed)` with `# (a deployment made for OpenThai2.0 is moved to OpenThai2.1 on the way: model, role, setting)`.
- In the diagram: `cold start: s5cmd pulls the int8 model` → `cold start: s5cmd pulls the model (141 MB)`, and `…/openthai-asr-int8/` → `…/openthai21-edge/`.
- Above "## Measured (2026-11-15, from Bangkok)", add:

```markdown
## The model's licence

The server runs OpenThai2.1 ASR Edge under the OpenThai Community License 1.0. Under its §4.5,
a server run for one organisation is that organisation's use, so an organisation earning more
than USD 10 million a year needs iApp's Enterprise License (sale@iapp.co.th) to run it.
```

- Rename the heading to `## Measured with OpenThai2.0 (2026-11-15, from Bangkok; not yet measured with 2.1)`.
- Replace the paragraph `Why int8 here: …` (to the end of that paragraph) with: `With OpenThai2.0 the fp32 model (2.5 GB) took 32 s to fetch from S3, so the server used int8. OpenThai2.1's fp32 model is 141 MB, so the server uses the same fp32 files as the app.`
- In the resources table: `prefix \`openthai-asr-int8/\` (private)` → `prefix \`openthai21-edge/\` (private)`, and in the IAM row `(basic logs + read that S3 prefix)` → `(basic logs + read that S3 prefix; \`model-read-openthai21\` on functions moved from 2.0)`.
- In "Local test (no AWS)", replace the `docker run` block's model mount with:

```sh
./deploy/lambda/upload-model.sh --fetch-only     # the model into target/hf-model/openthai21-edge
docker run --rm -p 9000:8080 -e POODPIM_API_KEY=test -e POODPIM_MODEL_DIR=/model \
  -v "$PWD/target/hf-model/openthai21-edge:/model:ro" thocr-asr:dev
```

- `src/bin/poodpim-lambda.rs` line 7: `(e.g. \`s3://bucket/openthai-asr/\`)` → `(e.g. \`s3://bucket/openthai21-edge/\`)`.

- [ ] **Step 8: Check the scripts and the Lambda build**

Run: `sh -n deploy/lambda/setup.sh && sh -n deploy/lambda/deploy.sh && sh -n deploy/lambda/teardown.sh && sh -n deploy/lambda/upload-model.sh`
Expected: no output.

Run: `cargo check --no-default-features --features lambda --bin poodpim-lambda`
Expected: `Finished` with no warnings.

Run: `git grep -n -E 'openthai-asr|int8|OpenThai2\.0' -- deploy src/bin`
Expected: only the "Measured with OpenThai2.0" history in `deploy/lambda/README.md`.

- [ ] **Step 9: Commit**

```bash
git add deploy/lambda src/bin/poodpim-lambda.rs
git commit -m "$(cat <<'EOF'
lambda: OpenThai2.1 under openthai21-edge/; deploy.sh moves a 2.0 function on the way

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
)"
```

- [ ] **Step 10 (for the user, only when they say so; not run by the agent): move the team server**

`thocr-asr` is the live team server. Running `NAME=thocr-asr REGION=ap-southeast-7 ./deploy/lambda/deploy.sh` uploads the model to `s3://thocr-models-<account>-ap-southeast-7/openthai21-edge/`, gives `thocr-lambda-role` the `model-read-openthai21` policy, deploys, and sets `POODPIM_MODEL_S3`. That setting wins over the function's `THOCR_MODEL_S3`. Requests during the few seconds between the code update and the setting update fail once and can be retried. Then check it:

```sh
aws lambda get-function-configuration --region ap-southeast-7 --function-name thocr-asr \
  --query 'Environment.Variables.POODPIM_MODEL_S3' --output text
```

Expected: `s3://thocr-models-<account>-ap-southeast-7/openthai21-edge/`. Then, in the app, choose Settings › เซิร์ฟเวอร์ของทีม and dictate one sentence: Thai text comes back (the first request after the deploy is a cold start, about 10 s).

---

### Task 11: Windows packaging (spec §7)

**Files:** none changed, if the checks pass.

What `scripts/package-windows.sh` ships, and whether it changes:

| File in the zip | Model-specific? | Change |
|---|---|---|
| `PoodPim.exe` | no; the model is downloaded at run time | rebuilt with Tasks 1–8 |
| `DirectML.dll`, `LICENSE-DirectML.txt` | no: the prebuilt ONNX Runtime for Windows always links DirectML | none |
| `README-TH.txt` (`scripts/share/install-th-windows.txt`) | sizes | Task 9 |
| `THIRD-PARTY-NOTICES.txt` | the model licence line | Task 9 |
| `PoodPim.ico`, `preset.json` | no | none |

The only Windows-specific code paths are the delayed delete (`.remove-2.0`, Task 7) and the uninstall (Task 8). Both were checked by `cargo xwin clippy` in Task 8.

Threads, locks, callbacks: not applicable.

- [ ] **Step 1: Build the Windows package**

Run: `./scripts/package-windows.sh`
Expected: `Built dist/PoodPim-1.0.10-windows.zip (… ) and dist/PoodPim-1.0.10-windows.zip.sha256`

- [ ] **Step 2: Check the contents**

Run: `unzip -l dist/PoodPim-1.0.10-windows.zip`
Expected: `PoodPim/PoodPim.exe`, `PoodPim/DirectML.dll`, `PoodPim/LICENSE-DirectML.txt`, `PoodPim/README-TH.txt`, `PoodPim/THIRD-PARTY-NOTICES.txt`, `PoodPim/PoodPim.ico`, `PoodPim/preset.json`, and no `.onnx` or `tokenizer.model`.

Run: `unzip -p dist/PoodPim-1.0.10-windows.zip PoodPim/README-TH.txt | grep -c "141 MB"; unzip -p dist/PoodPim-1.0.10-windows.zip PoodPim/THIRD-PARTY-NOTICES.txt | grep -c "OpenThai Community License"`
Expected: `2` and `1`.

- [ ] **Step 3: Nothing to commit** (`dist/` is ignored). If a check fails, fix the file named in the table and commit it as `docs: …` or `app: …`.

The dictation test on a Windows PC is the user's, after an RC they approve (Task 13).

---

### Task 12: Measurement on this Mac

**Files:**
- Create (outside the repo): `/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21/rust_batch.py`
- Modify (outside the repo): `/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21/RESULTS.md` (results section)
- Possibly modify: `src/asr.rs` (decoder threads), and the docs' "0.5 GB" (Step 7)

Threads, locks, callbacks: measuring only. The app is launched once for idle CPU, and only with the user's go-ahead.

- [ ] **Step 1: Build and write the adapter**

Run: `cargo build --release`
Expected: `Finished release`.

Create `/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21/rust_batch.py`:

```python
"""Run PoodPim's `batch` (or `glow`) on mine / tech / BA as eval.py runs the prototype, and
write out/NAME.json for score.py ({set: {clip: {"text", "alternatives", "seconds"}}}). The model
loads once per run; the time of an empty run (load + warm-up) is taken off before dividing by
the clips. POODPIM_* settings come from the environment.
  .venv/bin/python -I rust_batch.py NAME [--cmd batch|glow]"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
L = Path("/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21")
E = Path("/Volumes/TEN-SSD/Mac-Offload/asr-eval")
sys.path[:0] = [str(L), str(L / "iapp"), str(E / "lab")]
from ot21 import SETS
import score2

BIN = "/Volumes/TEN-SSD/Mac-Offload/work/my/thocr/target/release/poodpim"
ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--cmd", default="batch", choices=["batch", "glow"])
a = ap.parse_args()
USER_VOCAB = [l.strip() for l in open("/Users/apple/Library/Application Support/poodpim/vocabulary.txt", encoding="utf-8")
              if l.strip() and not l.startswith("#")]
VOCAB = {"mine": USER_VOCAB, "tech": score2.VOCAB, "ba": score2.VOCAB}
env = dict(os.environ, POODPIM_MODEL_DIR=str(E / "models/openthai2.1-edge"))


def run(lines):
    t0 = time.perf_counter()
    p = subprocess.run([BIN, a.cmd], input="".join(l + "\n" for l in lines), capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr[-500:]
    return p.stdout.splitlines(), time.perf_counter() - t0


_, load = run([])
out = {}
for name, clips in SETS().items():
    jobs = [json.dumps({"id": k, "audio": str(wav), "vocab": VOCAB[name]}, ensure_ascii=False) for k, (wav, _) in clips.items()]
    (L / "out" / f"jobs-{name}.jsonl").write_text("".join(j + "\n" for j in jobs), encoding="utf-8")
    lines, secs = run(jobs)
    per = max(secs - load, 0.0) / len(jobs)
    out[name] = {}
    for line in lines:
        r = json.loads(line)
        out[name][r["id"]] = {"text": r["text"], "alternatives": [], "seconds": round(per, 4)}
    print(name, len(jobs), "clips", round(secs - load, 1), "s after a", round(load, 1), "s load", flush=True)
json.dump(out, open(L / "out" / f"{a.name}.json", "w"), ensure_ascii=False, indent=0)
```

`score.py` runs `poodpim postprocess` with the user's vocabulary and corrections on these texts, as it did on the prototype's. `batch` already applied the same clean-up, and it is idempotent. `score2` drops spaces, so the pause spacing doesn't count.

- [ ] **Step 2: Beam CER (the app's setting) against the prototype's 10.73 / 23.65 / 24.69**

```bash
cd /Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21
.venv/bin/python -I rust_batch.py rust_beam6
python3 score.py rust_beam6
```

Expected: three lines `rust_beam6  mine CER …`, `tech CER …`, `ba CER …`, with |CER − 10.73| ≤ 0.30 on mine, |CER − 23.65| ≤ 0.30 on tech, and |CER − 24.69| ≤ 0.30 on BA.

Then greedy (blank bias −1.5) against the prototype's 13.23 / 24.85 / 25.51:

```bash
POODPIM_BEAM=0 .venv/bin/python -I rust_batch.py rust_greedy
python3 score.py rust_greedy
```

Expected: each set within 0.30 of those numbers.

If a set is out of range, list the clips whose text differs from the prototype's (spaces ignored), and debug from the first one. Start with Task 6's test, then the features:

```bash
python3 -c "
import json
a = json.load(open('out/rust_beam6.json')); b = json.load(open('out/beam6_b1.json'))
for s in a:
    for k in a[s]:
        x, y = a[s][k]['text'].replace(' ', ''), b[s][k]['text'].replace(' ', '')
        if x != y: print(s, k, '\n  rust:', a[s][k]['text'], '\n  py:  ', b[s][k]['text'])
" | head -40
```

(Some differences are only the app's clean-up, for example acronyms or letter case, which the prototype's raw text doesn't have.)

- [ ] **Step 3: Time per clip, the readings budget, decoder threads**

From the printed lines, note seconds per set and divide by the clips.

```bash
.venv/bin/python -I rust_batch.py rust_glow --cmd glow
POODPIM_DEC_THREADS=4 .venv/bin/python -I rust_batch.py rust_beam6_dec4
python3 score.py rust_beam6_dec4
```

Expected:
- `glow` (text plus readings, as the app dictates) takes at most 5% more time on tech than `batch` (spec §4).
- `rust_beam6_dec4` has the same CER as `rust_beam6`.

If 4 decoder threads are ≥ 10% faster on tech, change the default in `src/asr.rs`:

```rust
        // The decoder: measured on the tech clips (plan Task 12), 4 threads beat 1.
        let dec_threads = env_n("POODPIM_DEC_THREADS", cores.min(4));
```

and commit it (`asr: four decoder threads, measured on the tech clips`), with the trailer line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

- [ ] **Step 4: Peak RAM**

```bash
cd /Volumes/TEN-SSD/Mac-Offload/work/my/thocr
/usr/bin/time -l env POODPIM_MODEL_DIR=/Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.1-edge \
  target/release/poodpim batch < /Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21/out/jobs-tech.jsonl > /dev/null
```

Expected: `maximum resident set size` and `peak memory footprint` are printed. The spec expects about 0.5 GB.

- [ ] **Step 5: Idle CPU, three times with `ps` (ask the user first)**

The installed PoodPim holds the single-instance lock, so this needs the user to quit it. Ask before doing so. The bare binary has no Accessibility permission, so Task 13 repeats this check with the installed app.

```bash
POODPIM_MODEL_DIR=/Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.1-edge target/release/poodpim &
sleep 20
for i in 1 2 3; do ps -o %cpu=,time=,rss= -p $(pgrep -x poodpim); sleep 10; done
kill %1
```

Expected: `%cpu` is 0.0 each time, after the model has loaded. `POODPIM_MODEL_DIR` keeps this run from deleting the installed app's 2.0 folder (Task 7).

- [ ] **Step 6: Record the results**

Append to `/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21/RESULTS.md`:

```markdown
## The app (Rust), <date>

| Configuration | mine | tech | BA | prototype |
|---|---|---|---|---|
| beam 6, bonus 1.0 | … | … | … | 10.73 / 23.65 / 24.69 |
| greedy −1.5 | … | … | … | 13.23 / 24.85 / 25.51 |

Time per clip (tech): batch … s, glow … s (+…%), 4 decoder threads … s. Peak RSS (tech batch): … GB.
Idle CPU (ps ×3): …
```

Fill in the measured numbers.

- [ ] **Step 7: Bring the docs to the measured memory**

If the memory measured with the model loaded (Step 5's `rss`, or Step 4's peak if Step 5 was deferred) differs from 0.5 GB by 0.1 GB or more, replace "0.5 GB" with the measured value, rounded to 0.1 GB, in the files from:

Run: `git grep -n "0\.5 GB" -- README.md README.th.md docs assets src scripts`

Then commit: `docs: memory as measured with OpenThai2.1`, with the trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

---

### Task 13: Local install on this Mac (manual; only when the user says so)

This is a note for the user. The agent does not do it unprompted (memory: test locally before any RC, and publish an RC only when the user says it's ready).

- [ ] **Step 1: Check the 2.0 backup**

```bash
ls -l "/Users/apple/Library/Application Support/poodpim/openthai-asr/" /Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.0-int8/
cmp "/Users/apple/Library/Application Support/poodpim/openthai-asr/encoder.int8.onnx.data" \
    /Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.0-int8/encoder.int8.onnx.data && echo same
```

Expected: the same six files and sizes, and `same`. The data folder here is a link to `/Volumes/TEN-SSD/Mac-Offload/model-cache/poodpim`, so the cleanup deletes the 2.0 files on that drive. That is intended, and the backup is what the eval tools use afterwards. Point `asr-eval/lab/loop/make_loop.py` at `asr-eval/models/openthai2.0-int8` if it is still used.

- [ ] **Step 2: Build and install the local package**

```bash
cd /Volumes/TEN-SSD/Mac-Offload/work/my/thocr
./scripts/package-macos.sh
POODPIM_ZIP=dist/PoodPim-1.0.10-mac.zip sh install.sh
```

- [ ] **Step 3: Moving off 2.0**

On launch, the prompt reads "PoodPim เปลี่ยนมาใช้โมเดลถอดเสียงรุ่นใหม่ …", followed by the licence line. Press ดาวน์โหลด.

The menu shows `Downloading model… N / 141 MB`, then `Ready · Local (OpenThai2.1 ASR Edge)`.

Then: `ls "/Users/apple/Library/Application Support/poodpim/"` lists `openthai2.1-asr-edge` and no `openthai-asr`, and there is no `.remove-2.0`.

- [ ] **Step 4: Idle CPU with the installed app**

```bash
sleep 20; for i in 1 2 3; do ps -o %cpu=,time=,rss= -p $(pgrep -x poodpim); sleep 10; done
```

Expected: 0.0% each time. Also compare L0 key latency with PoodPim not running (memory: idle CPU check).

- [ ] **Step 5: The end-to-end run from 2026-12-05**

- dictation into TextEdit;
- the pill, and unsure words glowing;
- a Recent pick, and the remember dialog;
- Secure Input;
- one sentence with a clear pause between two clauses: it should get a space (Finding 12).

- [ ] **Step 6: The first-run download from a clean folder**

Quit PoodPim, then:

```bash
POODPIM_MODEL_DIR=$(mktemp -d) /Applications/PoodPim.app/Contents/MacOS/poodpim
```

Expected: "ยังไม่มีโมเดลถอดเสียงในเครื่องนี้ …" with the licence line. Download, dictate once, quit.

- [ ] **Step 7: Windows (the user's PC)**

Only after the user approves an RC (release flow). On the PC that had 2.0:
- install the RC and dictate once;
- check that `%APPDATA%\poodpim\openthai-asr` is gone;
- or, if `.remove-2.0` is there, check that both are gone after the next start.

---

## Self-review

- **Spec coverage.** Each spec section maps to tasks:
  - §1 → Task 1;
  - §2: I/O → Task 3; tokens → Task 2; greedy → Task 4; beam and readings → Task 5;
  - §2 settings and "Unchanged" (`transcribe`/`transcribe_readings` signatures, `nbest`, `batch`, `glow`) → Tasks 3–5;
  - §3 → Tasks 7 and 8; §4 budget → Task 12 step 3; §5 → Task 9; §6 → Task 10; §7 → Task 11; §8 → per-task notes;
  - Testing → Tasks 1, 2, 5, 6, 7, 12 and 13;
  - Decisions → Tasks 5 (settings), 4 (greedy bias), 7 (fp32 from iApp, no release, no ctc.onnx).
- **Types and names** are the same across tasks: `Step { out, states_1, states_2, vocab }` with `tokens/durations/s1/s2`; `run_step`; `frames_major`; `Rider { …, t, added }` with `take(tokens, durations, blank, s1, s2)`; `ride_until`; `greedy`; `Hyp { …, t, sym, … }`; `merge(hyps, by_frame)`; `prune(hyps, beam, reserve)`; `beam_search(enc, frames, hw, rider)`; `GREEDY_BLANK_BIAS`, `SHORT_BLANK_BIAS`; `model::{ENCODER, DECODER, TOKENIZER, FOLDER, OLD_FOLDER, OLD_MARKER, SIZE_TEXT, OldModel, remove_old_model, has_old_model, progress_text}`.
