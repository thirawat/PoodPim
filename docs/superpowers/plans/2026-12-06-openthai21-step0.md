# OpenThai2.1 Edge, Step 0 (prototype and measurements) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure, in Python, what the Rust switch to OpenThai2.1 ASR Edge should include:
- vocabulary boosting with TDT beam search, or greedy only;
- int8 or fp32;
- whether to add the CTC reading to the glow readings;
- the greedy blank bias.

**Architecture:** A prototype lives in `/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21/`. It reuses iApp's `edge_onnx.py` (features, ONNX sessions) unchanged, ports `src/hotwords.rs` to Python, and implements greedy and beam TDT decoding exactly as spec §2 describes. `eval.py` runs each configuration on three sets:
- the user's 10 recordings;
- the 60 tech clips;
- the 36 BA clips.

It passes the output through the app's own postprocessing (`poodpim postprocess`) and scores it with `lab/score2.py`.

**Tech Stack:** Python 3.12 (uv venv), onnxruntime, onnx, sentencepiece, numpy, soundfile, librosa. The scorer `lab/score2.py` runs under the system `python3` (it needs no packages).

**Spec:** `docs/superpowers/specs/2026-12-06-openthai21-edge-design.md` (Step 0 and §2).

**Rules for every task:**
- `asr-eval` is not a git repository. Its files are not committed.
- Only `docs/` changes in the app repo, and only in Task 8.
- Never write to `~/Library/Application Support/poodpim/`. Reading `vocabulary.txt` and `corrections.txt` there is fine.
- Run heavy jobs (anything that decodes a whole set) one at a time, never in parallel.
- No network except the Hugging Face downloads in Task 1.
- Use no API keys.

Paths used below:
- `E=/Volumes/TEN-SSD/Mac-Offload/asr-eval`
- `L=$E/lab/ot21`
- `M=$E/models/openthai2.1-edge` (fp32 and int8 ONNX files)
- `APP=/Volumes/TEN-SSD/Mac-Offload/work/my/thocr`
- `PY=$L/.venv/bin/python`

---

### Task 1: Workspace, model files, backups

**Files:**
- Create: `$L/` (folder), `$L/.venv`, `$L/iapp/edge_onnx.py` (a copy of iApp's file, unchanged), `$M/` (model files), `$E/clips-mine/01.wav … 10.wav`, `$E/models/openthai2.0-int8/` (copy of the app's current model)

- [ ] **Step 1: Create the folders and the venv**

```bash
E=/Volumes/TEN-SSD/Mac-Offload/asr-eval; L=$E/lab/ot21; M=$E/models/openthai2.1-edge
mkdir -p $L/iapp $L/out $M $E/clips-mine
uv venv -q --python 3.12 $L/.venv
VIRTUAL_ENV=$L/.venv uv pip install -q onnxruntime onnx sentencepiece numpy soundfile librosa
$L/.venv/bin/python -c "import onnxruntime, onnx, sentencepiece, soundfile, librosa; print('ok', onnxruntime.__version__)"
```
Expected: `ok 1.32.0` (or newer).

- [ ] **Step 2: Download the model files, pinned to one revision**

```bash
E=/Volumes/TEN-SSD/Mac-Offload/asr-eval; M=$E/models/openthai2.1-edge; L=$E/lab/ot21
REV=$(curl -sL https://huggingface.co/api/models/iapp/OpenThai2.1-ASR-Edge-20261205 | python3 -c "import json,sys; print(json.load(sys.stdin)['sha'])")
echo "$REV" > $M/REVISION
for f in onnx/encoder.onnx onnx/decoder_joint.onnx onnx/ctc.onnx onnx/tokenizer.model onnx/meta.json onnx/frontend.npz onnx/edge_onnx.py LICENSE NOTICE; do
  curl -sfL -o $M/$(basename $f) "https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205/resolve/$REV/$f" || echo "FAILED $f"
done
cp $M/edge_onnx.py $L/iapp/edge_onnx.py
(cd $M && shasum -a 256 encoder.onnx decoder_joint.onnx ctc.onnx tokenizer.model meta.json frontend.npz LICENSE NOTICE > SHA256SUMS)
cat $M/REVISION; cat $M/SHA256SUMS; ls -la $M
```
Expected: no `FAILED` line. The sizes are encoder about 115 MB, decoder_joint about 26 MB and ctc about 117 MB. `REVISION` holds a 40-hex commit id.

- [ ] **Step 3: Read iApp's script before using it**

Read `$L/iapp/edge_onnx.py` in full. Confirm that it only:
- imports numpy, onnxruntime, sentencepiece, soundfile and librosa;
- reads local files;
- has no network calls and no subprocess calls.

If anything else is there, stop and report.

- [ ] **Step 4: The user's recordings as 16 kHz wav**

```bash
E=/Volumes/TEN-SSD/Mac-Offload/asr-eval; APP=/Volumes/TEN-SSD/Mac-Offload/work/my/thocr
for i in 01 02 03 04 05 06 07 08 09 10; do afconvert -f WAVE -d LEI16@16000 -c 1 $APP/tests/audio/$i.m4a $E/clips-mine/$i.wav; done
ls $E/clips-mine | wc -l
```
Expected: `10`.

- [ ] **Step 5: Back up the app's 2.0 model (read only on the source)**

```bash
SRC="$HOME/Library/Application Support/poodpim/openthai-asr"; DST=/Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.0-int8
mkdir -p "$DST" && cp -p "$SRC"/* "$DST"/ && du -sh "$DST" && ls "$DST"
```
Expected: about 972 MB, the same file names as the source. The source is only read.

---

### Task 2: Hotword trie in Python (port of `src/hotwords.rs`)

**Files:**
- Create: `$L/hotwords.py`
- Test: `$L/test_hotwords.py`

- [ ] **Step 1: Write the failing test** (the same cases as `src/hotwords.rs`'s test `matches_any_split_and_takes_back_failed_matches`)

```python
# $L/test_hotwords.py
from hotwords import Hotwords, State

def test_matches_any_split_and_takes_back_failed_matches():
    h = Hotwords(["Nvidia", "GPU"])
    s, d1 = h.advance(State(), "▁N", 2.0)
    s, d2 = h.advance(s, "vid", 2.0)
    s, d3 = h.advance(s, "ia", 2.0)
    assert (d1, d2, d3) == (2.0, 2.0, 2.0)
    assert h.pending(s) == 0.0, "a finished hotword keeps its bonus"
    s, _ = h.advance(State(), "G", 2.0)
    s, d = h.advance(s, "อา", 2.0)
    assert d == -2.0, "a broken match gives the bonus back"
    assert h.pending(s) == 0.0

def test_comments_blank_lines_and_empty_pieces():
    h = Hotwords(["# comment", "", "  GPU  "])
    assert h.words == ["GPU"]
    s, d = h.advance(State(), "▁", 2.0)
    assert (s, d) == (State(), 0.0)

def test_empty_list_gives_nothing():
    h = Hotwords([])
    assert h.advance(State(), "G", 2.0) == (State(), 0.0)

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
```

- [ ] **Step 2: Run it to see it fail**

Run: `cd $L && $PY -I -c "import sys; sys.path.insert(0, '.'); exec(open('test_hotwords.py').read())"`
Expected: `ModuleNotFoundError: No module named 'hotwords'`

- [ ] **Step 3: Write the implementation**

```python
# $L/hotwords.py
"""Port of src/hotwords.rs (Hotwords::new, advance, pending): a trie of the user's terms,
lower case, spaces and the SentencePiece word mark removed. Each piece that continues a term
earns `bonus`; a match that breaks gives back what it earned."""
from dataclasses import dataclass


def key(s):
    return [ch for c in s if not c.isspace() and c != "▁" for ch in c.lower()]


@dataclass(frozen=True)
class State:
    node: int = 0
    pending: float = 0.0


class Hotwords:
    def __init__(self, terms):
        self.children, self.end, self.words = [{}], [False], []
        for w in terms:
            w = w.strip()
            if not w or w.startswith("#"):
                continue
            node = 0
            for c in key(w):
                if c not in self.children[node]:
                    self.children.append({})
                    self.end.append(False)
                    self.children[node][c] = len(self.children) - 1
                node = self.children[node][c]
            if node:
                self.end[node] = True
                self.words.append(w)

    def _walk(self, frm, piece):
        n = frm
        for c in key(piece):
            n = self.children[n].get(c)
            if n is None:
                return None
        return n

    def advance(self, s, piece, bonus):
        if not self.words or not key(piece):
            return s, 0.0

        def step(n, pending):
            if self.end[n]:
                return State(n, 0.0), bonus          # a whole term: the bonus is kept for good
            return State(n, pending + bonus), bonus

        n = self._walk(s.node, piece)
        if n is not None:
            return step(n, s.pending)
        n = self._walk(0, piece)                     # the match broke: does this piece start another?
        if n is not None:
            st, d = step(n, 0.0)
            return st, d - s.pending
        return State(), -s.pending

    def pending(self, s):
        return s.pending
```

- [ ] **Step 4: Run the tests**

Run: `cd $L && $PY -I -c "import sys; sys.path.insert(0, '.'); exec(open('test_hotwords.py').read())"`
Expected: three `ok test_…` lines.

---

### Task 3: Greedy TDT, checked against iApp's decoder

**Files:**
- Create: `$L/ot21.py`
- Test: `$L/check_greedy.py`

- [ ] **Step 1: Write the check first** (it imports `ot21`, which does not exist yet)

```python
# $L/check_greedy.py
"""ot21.Model.greedy with blank_bias 0 must give iApp's EdgeASR text on every clip of every set."""
import json, sys
from pathlib import Path
L = Path(__file__).parent
sys.path.insert(0, str(L)); sys.path.insert(0, str(L / "iapp"))
from edge_onnx import EdgeASR, read_audio
from ot21 import Model, SETS

M = "/Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.1-edge"
ref, mine = EdgeASR(M, head="tdt", threads=4), Model(M, threads=4)
bad = n = 0
for name, clips in SETS().items():
    for cid, (wav, _) in clips.items():
        x = read_audio(str(wav))
        a = ref.transcribe(x)
        ids, _ = mine.greedy(mine.encode(x), blank_bias=0.0)
        b = mine.text(ids)
        n += 1
        if a != b:
            bad += 1
            print("DIFF", name, cid, "\n  iapp:", a, "\n  ours:", b)
print(f"{n - bad}/{n} identical")
sys.exit(1 if bad else 0)
```

- [ ] **Step 2: Run it to see it fail**

Run: `cd $L && $PY -I check_greedy.py`
Expected: `ModuleNotFoundError: No module named 'ot21'`

- [ ] **Step 3: Write `ot21.py` with sets, model, greedy and text**

```python
# $L/ot21.py
"""OpenThai2.1 ASR Edge prototype, mirroring what src/asr.rs will do (spec §2):
greedy TDT with a blank bias, TDT beam search with hotword boosting, the CTC head's reading."""
import json, math, os, sys
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
import onnxruntime as ort
import sentencepiece as spm

L = Path(__file__).parent
sys.path.insert(0, str(L / "iapp"))
from edge_onnx import Frontend          # iApp's NeMo-equivalent log-mel features, unchanged
from hotwords import Hotwords, State

E = Path("/Volumes/TEN-SSD/Mac-Offload/asr-eval")
APP = Path("/Volumes/TEN-SSD/Mac-Offload/work/my/thocr")
MAX_SYMBOLS = 10


def SETS():
    """{set: {clip: (wav path, reference text)}} for the user's recordings, tech and BA."""
    mine = {}
    for l in open(APP / "tests/audio/refs.txt", encoding="utf-8"):
        if l.strip() and not l.startswith("#"):
            k, t = l.rstrip("\n").split("\t", 1)
            mine[k] = (E / "clips-mine" / f"{k}.wav", t)
    out = {"mine": mine}
    for name, cands, folder in (("tech", "out", "clips"), ("ba", "out-ba", "clips-ba")):
        c = json.load(open(E / f"lab/cands-{cands}.json"))
        out[name] = {k: (E / folder / f"{k}.wav", v["ref"]) for k, v in c.items()}
    return out


def log_softmax(v):
    m = v.max()
    return v - (m + math.log(float(np.exp(v - m).sum())))


def log_add(a, b):
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


@dataclass
class Hyp:
    tokens: tuple
    frames: tuple
    t: int            # the encoder frame this hypothesis is on
    sym: int          # pieces emitted on frame t so far
    tok: int          # last piece (blank at the start)
    h: np.ndarray
    c: np.ndarray
    score: float
    plain: float      # score without hotword bonuses
    ctx: State


class Model:
    def __init__(self, d, int8=False, threads=4):
        self.meta = json.load(open(os.path.join(d, "meta.json")))
        self.fe = Frontend(d, self.meta)
        self.sp = spm.SentencePieceProcessor(model_file=os.path.join(d, "tokenizer.model"))
        self.pieces = [self.sp.id_to_piece(i) for i in range(self.sp.get_piece_size())]
        sfx = ".int8.onnx" if int8 else ".onnx"

        def mk(name, th):
            so = ort.SessionOptions()
            so.intra_op_num_threads, so.inter_op_num_threads = th, 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            return ort.InferenceSession(os.path.join(d, name + sfx), sess_options=so, providers=["CPUExecutionProvider"])

        self.enc, self.dec = mk("encoder", threads), mk("decoder_joint", 1)
        self.blank, self.durations, self.H = self.meta["blank_id"], self.meta["durations"], self.meta["pred_hidden"]
        head = os.path.join(d, "ctc_head.npz")
        self.ctc = dict(np.load(head)) if os.path.exists(head) else None

    def encode(self, audio):
        """[256, T] encoder frames of one utterance."""
        feats = self.fe(audio)
        enc, n = self.enc.run(None, {"audio_signal": feats, "length": np.array([feats.shape[2]], dtype=np.int64)})
        return enc[0, :, : int(n[0])]

    def step(self, frames, toks, h, c):
        """One batched decoder call: frames [B, 256], toks [B], h, c [B, 640] ->
        token logits [B, 2049], duration logits [B, 5], new h, new c [B, 640]."""
        B = len(toks)
        out, _, h2, c2 = self.dec.run(None, {
            "encoder_outputs": np.ascontiguousarray(frames[:, :, None], dtype=np.float32),
            "targets": np.asarray(toks, dtype=np.int32)[:, None],
            "target_length": np.ones(B, dtype=np.int32),
            "input_states_1": np.ascontiguousarray(h[None], dtype=np.float32),
            "input_states_2": np.ascontiguousarray(c[None], dtype=np.float32)})
        v, nd = out[:, 0, 0, :], len(self.durations)
        return v[:, :-nd], v[:, -nd:], h2[0], c2[0]

    def text(self, ids):
        return self.sp.decode([int(i) for i in ids])

    def greedy(self, enc, blank_bias=0.0):
        """NeMo's GreedyTDTInfer step by step (as iApp's edge_onnx.py), with `blank_bias` added
        to the blank's logit. Returns (piece ids, frame of each)."""
        T = enc.shape[1]
        h = np.zeros((1, self.H), np.float32); c = h.copy(); tok = self.blank
        out, at, t = [], [], 0
        while t < T:
            added = 0
            while added < MAX_SYMBOLS:
                tl, dl, h2, c2 = self.step(enc[:, t][None], [tok], h, c)
                v = tl[0].copy(); v[self.blank] += blank_bias
                k = int(v.argmax()); skip = self.durations[int(dl[0].argmax())]
                if k != self.blank:
                    out.append(k); at.append(t); h, c, tok = h2, c2, k
                elif skip == 0:
                    added = MAX_SYMBOLS
                    break
                added += 1
                t += skip
                if skip != 0:
                    break
            if added == MAX_SYMBOLS:
                t += 1
        return out, at
```

- [ ] **Step 4: Run the check**

Run: `cd $L && $PY -I check_greedy.py`
Expected: `106/106 identical`, exit code 0. If any clip differs, compare the per-step logits and fix `ot21.py`. Do not change the check.

---

### Task 4: TDT beam search with hotwords

**Files:**
- Modify: `$L/ot21.py` (append `merge`, `prune`, `Model.beam`)
- Test: `$L/test_beam.py`

- [ ] **Step 1: Write the failing tests**

```python
# $L/test_beam.py
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from ot21 import Hyp, merge, prune, Model, SETS
from hotwords import State
from edge_onnx import read_audio

Z = np.zeros(640, np.float32)

def hyp(tokens, t, score, plain):
    return Hyp(tuple(tokens), tuple([0] * len(tokens)), t, 0, 0, Z, Z, score, plain, State())

def test_same_text_on_the_same_frame_is_merged_by_log_add():
    out = merge([hyp([1], 3, -1.0, -1.0), hyp([1], 3, -1.0, -1.0), hyp([1], 4, -0.5, -0.5)], key=lambda h: (h.tokens, h.t))
    assert len(out) == 2
    m = [h for h in out if h.t == 3][0]
    assert abs(m.score - (-1.0 + np.log(2))) < 1e-9

def test_prune_keeps_the_best_and_the_reserve_by_plain_score():
    hs = [hyp([1], 0, -1.0, -9.0), hyp([2], 0, -2.0, -8.0), hyp([3], 0, -3.0, -0.5), hyp([4], 0, -4.0, -0.6)]
    out = prune(sorted(hs, key=lambda h: -h.score), beam=2, reserve=1)
    assert [h.tokens for h in out] == [(1,), (2,), (3,)], "the best by plain score joins the beam"

def test_beam_without_vocabulary_matches_greedy_on_most_of_a_clip():
    m = Model("/Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.1-edge")
    from hotwords import Hotwords
    wav, _ = SETS()["mine"]["10"]
    enc = m.encode(read_audio(str(wav)))
    g = m.text(m.greedy(enc)[0])
    hyps = m.beam(enc, Hotwords([]), beam=4, reserve=0, bonus=0.0, emit_bonus=0.0)
    assert hyps and m.text(hyps[0].tokens) == g, (m.text(hyps[0].tokens), g)

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
```

- [ ] **Step 2: Run them to see them fail**

Run: `cd $L && $PY -I test_beam.py`
Expected: `ImportError: cannot import name 'merge'`

- [ ] **Step 3: Append the implementation to `ot21.py`**

```python
def merge(hyps, key):
    """Hypotheses with the same key are one: scores log-added. Best score first."""
    best = {}
    for h in sorted(hyps, key=lambda h: -h.score):
        k = key(h)
        if k in best:
            m = best[k]
            best[k] = replace(m, score=log_add(m.score, h.score), plain=log_add(m.plain, h.plain))
        else:
            best[k] = h
    return sorted(best.values(), key=lambda h: -h.score)


def prune(hyps, beam, reserve):
    """`hyps` best first. The best `beam` by score, plus any of the best `reserve` by plain
    score that missed the cut (src/asr.rs merge_and_prune)."""
    if len(hyps) <= beam:
        return hyps
    keep, rest = hyps[:beam], hyps[beam:]
    if reserve:
        cut = sorted((h.plain for h in hyps), reverse=True)[min(reserve, len(hyps)) - 1]
        kept = sum(h.plain >= cut for h in keep)
        extra = sorted((h for h in rest if h.plain >= cut), key=lambda h: -h.plain)[: max(0, reserve - kept)]
        keep = sorted(keep + extra, key=lambda h: -h.score)
    return keep


def _beam(self, enc, hw, beam=6, reserve=2, bonus=2.0, emit_bonus=0.5):
    """TDT beam search with hotword boosting (spec §2). Every hypothesis carries its frame t;
    each step expands all live hypotheses on the smallest t in one batched decoder call.
    Blank moves a hypothesis on by its best duration >= 1; each of the `beam` best pieces is
    emitted with its best duration (0 keeps it on t, at most MAX_SYMBOLS pieces per frame).
    Scores: log-softmax of the token part plus log-softmax of the duration part; each emitted
    piece also earns `emit_bonus` (the beam's preference for emitting, as the 2.0 beam's
    negative blank bias did). Same pieces on the same frame merge; each frame keeps `beam`
    plus `reserve`. Returns the finished hypotheses, best first, unfinished hotwords removed."""
    T = enc.shape[1]
    z = np.zeros(self.H, np.float32)
    live = [Hyp((), (), 0, 0, self.blank, z, z, 0.0, 0.0, State())]
    done = []
    while live:
        t = min(h.t for h in live)
        group = [h for h in live if h.t == t]
        rest = [h for h in live if h.t != t]
        tl, dl, h2, c2 = self.step(np.repeat(enc[:, t][None], len(group), 0), [h.tok for h in group],
                                   np.stack([h.h for h in group]), np.stack([h.c for h in group]))
        new = []
        for i, h in enumerate(group):
            lt, ld = log_softmax(tl[i]), log_softmax(dl[i])
            j = 1 + int(ld[1:].argmax())
            s = float(lt[self.blank] + ld[j])
            new.append(replace(h, t=t + self.durations[j], sym=0, score=h.score + s, plain=h.plain + s))
            if h.sym >= MAX_SYMBOLS:
                continue
            jt = int(ld.argmax()); dt = self.durations[jt]
            for k in np.argpartition(-lt[: self.blank], beam)[:beam]:
                k = int(k)
                ctx, delta = hw.advance(h.ctx, self.pieces[k], bonus)
                s = float(lt[k] + ld[jt]) + emit_bonus
                new.append(Hyp(h.tokens + (k,), h.frames + (t,), t + dt, h.sym + 1 if dt == 0 else 0, k,
                               h2[i], c2[i], h.score + s + delta, h.plain + s, ctx))
        pool = rest + new
        done += [h for h in pool if h.t >= T]
        by_t = {}
        for h in merge([h for h in pool if h.t < T], key=lambda h: (h.tokens, h.t)):
            by_t.setdefault(h.t, []).append(h)
        live = [h for hs in by_t.values() for h in prune(hs, beam, reserve)]
        done = prune(merge(done, key=lambda h: h.tokens), beam, reserve)
    done = [replace(h, score=h.score - hw.pending(h.ctx)) for h in done]
    return sorted(done, key=lambda h: -h.score)


Model.beam = _beam
```

- [ ] **Step 4: Run the tests**

Run: `cd $L && $PY -I test_beam.py`
Expected: three `ok test_…` lines.

If `test_beam_without_vocabulary_matches_greedy_on_most_of_a_clip` fails, print both texts and the first frame where they part. A beam that finds a better-scoring text than greedy on that clip is allowed only if its score is higher than the greedy path's score under the same scoring. In that case, change the test to assert that. Do not weaken the search.

---

### Task 5: The CTC head on the encoder output

**Files:**
- Create: `$L/ctc_head.py`; output `$M/ctc_head.npz`
- Modify: `$L/ot21.py` (append `Model.ctc_reading`)

- [ ] **Step 1: Write the extraction script with its own check**

```python
# $L/ctc_head.py
"""Cut the CTC head (the last layer before LogSoftmax in ctc.onnx) into ctc_head.npz {W [2049, 256], b [2049]},
then check it: log_softmax(W @ encoder.onnx output + b) must equal ctc.onnx's logprobs on 3 clips."""
import sys
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort
from onnx import numpy_helper
L = Path(__file__).parent
sys.path.insert(0, str(L)); sys.path.insert(0, str(L / "iapp"))
from edge_onnx import read_audio
from ot21 import Model, SETS, log_softmax

M = "/Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.1-edge"
g = onnx.load(f"{M}/ctc.onnx", load_external_data=True).graph
inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
prod = {o: n for n in g.node for o in n.output}
ls = [n for n in g.node if n.op_type == "LogSoftmax"][-1]
n = prod[ls.input[0]]
while n.op_type in ("Transpose", "Reshape", "Squeeze", "Identity"):
    n = prod[n.input[0]]
if n.op_type == "Conv":
    W = inits[n.input[1]][:, :, 0]; b = inits[n.input[2]] if len(n.input) > 2 else np.zeros(W.shape[0], np.float32)
elif n.op_type == "Add":
    mm = prod.get(n.input[0]) or prod.get(n.input[1])
    assert mm.op_type == "MatMul", mm.op_type
    W = inits[[i for i in mm.input if i in inits][0]].T; b = inits[[i for i in n.input if i in inits][0]]
else:
    sys.exit(f"unexpected head op {n.op_type}: inspect ctc.onnx and extend this script")
assert W.shape == (2049, 256), W.shape
np.savez(f"{M}/ctc_head.npz", W=W.astype(np.float32), b=b.astype(np.float32))

m = Model(M)
full = ort.InferenceSession(f"{M}/ctc.onnx", providers=["CPUExecutionProvider"])
worst = 0.0
for cid in ("01", "05", "09"):
    x = read_audio(str(SETS()["mine"][cid][0]))
    feats = m.fe(x)
    want = full.run(None, {"audio_signal": feats, "length": np.array([feats.shape[2]], dtype=np.int64)})[0][0]
    enc = m.encode(x)
    got = np.stack([log_softmax(v) for v in (W @ enc + b[:, None]).T])
    worst = max(worst, float(np.abs(got - want[: len(got)]).max()))
    assert (got.argmax(1) == want[: len(got)].argmax(1)).all(), cid
print(f"ctc_head.npz written; max |diff| {worst:.2e}; arg-max identical")
```

- [ ] **Step 2: Run it**

Run: `cd $L && $PY -I ctc_head.py`
Expected: `ctc_head.npz written; max |diff| …e-0x; arg-max identical`, with the difference below 1e-3.

- [ ] **Step 3: Append the CTC reading to `ot21.py`**

```python
def _ctc_reading(self, enc):
    """Greedy CTC on the CTC head over the same encoder frames: arg-max per frame, repeats
    collapsed, blanks dropped. Returns piece ids."""
    assert self.ctc is not None, "run ctc_head.py first"
    ids = (self.ctc["W"] @ enc + self.ctc["b"][:, None]).argmax(0)
    keep = ids[np.concatenate([[True], ids[1:] != ids[:-1]])]
    return [int(i) for i in keep if i != self.blank]


Model.ctc_reading = _ctc_reading
```

- [ ] **Step 4: Check it against iApp's CTC decode on one clip**

Run:
```bash
cd $L && $PY -I -c "
import sys; sys.path.insert(0,'.'); sys.path.insert(0,'iapp')
from edge_onnx import EdgeASR, read_audio; from ot21 import Model, SETS
M='/Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.1-edge'
x=read_audio(str(SETS()['mine']['09'][0])); m=Model(M)
a=EdgeASR(M, head='ctc', threads=4).transcribe(x); b=m.text(m.ctc_reading(m.encode(x)))
print(a==b); print(a); print(b)"
```
Expected: `True` followed by the same text twice.

---

### Task 6: int8 files

**Files:**
- Create: `$M/encoder.int8.onnx`, `$M/decoder_joint.int8.onnx` (and `$M/ctc.int8.onnx`, which iApp's script also writes and is unused)

- [ ] **Step 1: Quantize with iApp's own command**

```bash
cd /Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21 && .venv/bin/python -I iapp/edge_onnx.py quantize /Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.1-edge
ls -la /Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.1-edge/*.int8.onnx
```
Expected: three lines like `encoder: 115.3 MB -> 3x.x MB`, and the files are listed.

- [ ] **Step 2: Smoke test**

```bash
cd /Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21 && .venv/bin/python -I -c "
import sys; sys.path.insert(0,'.')
from ot21 import Model, SETS; from edge_onnx import read_audio
m=Model('/Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.1-edge', int8=True)
x=read_audio(str(SETS()['mine']['01'][0])); print(m.text(m.greedy(m.encode(x))[0]))"
```
Expected: one sensible Thai and English line, close to `เมื่อวานผม deploy … hotfix ด่วน`.

---

### Task 7: The measurement run

**Files:**
- Create: `$L/eval.py`; outputs `$L/out/<config>.json` and `$L/out/table.txt`

- [ ] **Step 1: Write `eval.py`**

```python
# $L/eval.py
"""Run one configuration on the three sets, postprocess as the app does, score with lab/score2.py.
  .venv/bin/python -I eval.py NAME [--int8] [--greedy BIAS | --beam B --reserve R --bonus X --emit Y] [--ctc]
Writes out/NAME.json: {set: {clip: {"text", "alternatives", "seconds"}}}. Scoring: score.py (system python3)."""
import argparse, json, sys, time
from pathlib import Path
L = Path(__file__).parent
sys.path.insert(0, str(L)); sys.path.insert(0, str(L / "iapp"))
from edge_onnx import read_audio
from ot21 import Model, SETS
from hotwords import Hotwords

ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("--int8", action="store_true"); ap.add_argument("--ctc", action="store_true")
ap.add_argument("--greedy", type=float); ap.add_argument("--beam", type=int); ap.add_argument("--reserve", type=int, default=2)
ap.add_argument("--bonus", type=float, default=2.0); ap.add_argument("--emit", type=float, default=0.5)
ap.add_argument("--greedy-bias", type=float, default=-1.0, help="blank bias of the greedy reading among the alternatives")
a = ap.parse_args()

USER_VOCAB = [l.strip() for l in open("/Users/apple/Library/Application Support/poodpim/vocabulary.txt", encoding="utf-8") if l.strip() and not l.startswith("#")]
sys.path.insert(0, "/Volumes/TEN-SSD/Mac-Offload/asr-eval/lab")
import score2
VOCAB = {"mine": USER_VOCAB, "tech": score2.VOCAB, "ba": score2.VOCAB}

m = Model("/Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.1-edge", int8=a.int8, threads=4)
out = {}
for name, clips in SETS().items():
    hw = Hotwords(VOCAB[name]); out[name] = {}
    for cid, (wav, _) in clips.items():
        x = read_audio(str(wav))
        t0 = time.perf_counter()
        enc = m.encode(x)
        alts = []
        if a.beam and len(x) >= 2 * 16000:
            hyps = m.beam(enc, hw, beam=a.beam, reserve=a.reserve, bonus=a.bonus, emit_bonus=a.emit)
            text = m.text(hyps[0].tokens)
            plain = max(hyps, key=lambda h: h.plain)
            alts = [m.text(plain.tokens)] + [m.text(h.tokens) for h in hyps[1:3]]
            alts.append(m.text(m.greedy(enc, a.greedy_bias)[0]))
        else:
            bias = a.greedy if a.greedy is not None else (-2.5 if len(x) < 2 * 16000 else -1.0)
            text = m.text(m.greedy(enc, bias)[0])
        if a.ctc:
            alts.append(m.text(m.ctc_reading(enc)))
        out[name][cid] = {"text": text, "alternatives": alts, "seconds": round(time.perf_counter() - t0, 4)}
    print(name, len(clips), "clips", round(sum(v["seconds"] for v in out[name].values()), 1), "s", flush=True)
json.dump(out, open(L / "out" / f"{a.name}.json", "w"), ensure_ascii=False, indent=0)
```

- [ ] **Step 2: Write `score.py`** (system `python3`, because `score2` imports nothing extra)

```python
# $L/score.py
"""Score out/NAME.json files: the app's postprocess (poodpim postprocess, the user's vocabulary
and corrections, read only), then lab/score2.py. Also a glow proxy when alternatives exist:
units where any alternative disagrees with the text (lab/magi.py), against the reference.
  python3 score.py NAME [NAME ...]      appends to out/table.txt"""
import json, subprocess, sys
from pathlib import Path
L = Path(__file__).parent; E = Path("/Volumes/TEN-SSD/Mac-Offload/asr-eval")
sys.path.insert(0, str(E / "lab")); sys.path.insert(0, str(L))
import score2
from magi import units, align
BIN = "/Volumes/TEN-SSD/Mac-Offload/work/my/thocr/target/release/poodpim"
VF = "/Users/apple/Library/Application Support/poodpim/vocabulary.txt"
CF = "/Users/apple/Library/Application Support/poodpim/corrections.txt"


def refs():
    r = {"mine": {}}
    for l in open("/Volumes/TEN-SSD/Mac-Offload/work/my/thocr/tests/audio/refs.txt", encoding="utf-8"):
        if l.strip() and not l.startswith("#"):
            k, t = l.rstrip("\n").split("\t", 1); r["mine"][k] = t
    for name, cands in (("tech", "out"), ("ba", "out-ba")):
        r[name] = {k: v["ref"] for k, v in json.load(open(E / f"lab/cands-{cands}.json")).items()}
    return r


def post(texts):
    if not texts:
        return []
    p = subprocess.run([BIN, "postprocess", "--vocabulary", VF, "--corrections", CF],
                       input="\n".join(t.replace("\n", " ") for t in texts) + "\n", capture_output=True, text=True)
    lines = p.stdout.splitlines(); assert len(lines) == len(texts), p.stderr[-300:]
    return lines


def glow(text, alts, ref):
    """(flagged, wrong, wrong and flagged, total) over non-space units of `text`."""
    tu = units(text)
    al = [align(tu, units(x)) for x in alts]
    sub, _ = align(tu, units(ref))
    f = w = wf = n = 0
    for i, u in enumerate(tu):
        if u.isspace():
            continue
        flag = any(s[i] != u for s, _ in al) or any(g[i] for _, g in al)
        bad = sub[i] != u
        n += 1; f += flag; w += bad; wf += bad and flag
    return f, w, wf, n


R = refs()
with open(L / "out/table.txt", "a") as tab:
    for name in sys.argv[1:]:
        o = json.load(open(L / "out" / f"{name}.json"))
        for s in ("mine", "tech", "ba"):
            keys = list(o[s])
            hyp = dict(zip(keys, post([o[s][k]["text"] for k in keys])))
            t, _ = score2.score(R[s], hyp)
            secs = sum(o[s][k]["seconds"] for k in keys)
            line = (f"{name:<28}{s:<5} CER {t['err'] / t['len']:6.2%}  B-CER {t['b'] / max(1, t['blen']):6.1%}  "
                    f"English {t['en_ok'] / max(1, t['en']):6.1%}  {secs:6.1f}s")
            if any(o[s][k]["alternatives"] for k in keys):
                F = W = WF = N = 0
                for k in keys:
                    alts = post(o[s][k]["alternatives"])
                    f, w, wf, n = glow(hyp[k], alts, R[s][k]); F += f; W += w; WF += wf; N += n
                line += f"  glow: flags {F / N:.0%} precision {WF / max(1, F):.0%} catches {WF / max(1, W):.0%}"
            print(line); tab.write(line + "\n")
```

- [ ] **Step 3: Run the configurations, one at a time**

Every command is run from `$L`. Each decode line is a heavy job: wait for it to finish before starting the next.
```bash
cd /Volumes/TEN-SSD/Mac-Offload/asr-eval/lab/ot21
for b in 0 -0.5 -1.0 -1.5; do .venv/bin/python -I eval.py greedy_b$b --greedy $b; done
python3 score.py greedy_b0 greedy_b-0.5 greedy_b-1.0 greedy_b-1.5
```
Pick the greedy bias `G` with the lowest CER on `mine`. Break a tie by the lower tech plus BA total. Then:
```bash
.venv/bin/python -I eval.py beam6_e0.5 --beam 6 --reserve 2 --bonus 2.0 --emit 0.5 --greedy-bias $G
.venv/bin/python -I eval.py beam6_e0 --beam 6 --reserve 2 --bonus 2.0 --emit 0 --greedy-bias $G
python3 score.py beam6_e0.5 beam6_e0
```
Take the better emit bonus `X`, judged on `mine` CER and then on tech plus BA. Then:
```bash
.venv/bin/python -I eval.py beam6_x_b1.5 --beam 6 --bonus 1.5 --emit $X --greedy-bias $G
.venv/bin/python -I eval.py beam6_x_b3 --beam 6 --bonus 3.0 --emit $X --greedy-bias $G
.venv/bin/python -I eval.py beam4_x --beam 4 --bonus 2.0 --emit $X --greedy-bias $G
.venv/bin/python -I eval.py beam8_x --beam 8 --bonus 2.0 --emit $X --greedy-bias $G
python3 score.py beam6_x_b1.5 beam6_x_b3 beam4_x beam8_x
```
With the best beam configuration (call its flags `BEST`) and the best greedy:
```bash
.venv/bin/python -I eval.py best_ctc $BEST --ctc
.venv/bin/python -I eval.py best_int8 $BEST --int8
.venv/bin/python -I eval.py greedy_int8 --greedy $G --int8
python3 score.py best_ctc best_int8 greedy_int8
```
Expected: `out/table.txt` holds one line per configuration and set. Each line has CER, B-CER, English, seconds, and the glow proxy for beam runs.

- [ ] **Step 4: Time against the app as it is today**

The app's own timing, for the same sets, from the 2.0 binary. Run from `$APP`:
```bash
cd /Volumes/TEN-SSD/Mac-Offload/asr-eval && python3 /private/tmp/claude-501/-Volumes-TEN-SSD-Mac-Offload-work-my-thocr/6a1dbd65-8fba-4b12-bc84-63f65dce6506/scratchpad/glowcost.py /Volumes/TEN-SSD/Mac-Offload/work/my/thocr/target/release/poodpim 1
```
Note the `batch` and `glow` totals for tech. Python timings are slower than Rust's will be: compare them only between configurations of the prototype.

---

### Task 8: Results and decisions

**Files:**
- Create: `$L/RESULTS.md`
- Modify: `APP/docs/superpowers/specs/2026-12-06-openthai21-edge-design.md` (the "Decisions" section)

- [ ] **Step 1: Write `RESULTS.md`**

It has these parts:
- the table from `out/table.txt`, with the 2.0 rows from 2026-12-06 for comparison: mine 15.9 / 24.3; tech 20.2 / 21.6; BA 23.2 / 25.0;
- the greedy bias chosen, the beam configuration chosen, int8 against fp32, and the CTC glow proxy against without it;
- for each spec rule (boosting ≥ 1 point on mine and ≤ +0.3 on tech and BA; int8 within 0.5 on every set; CTC raises catches without losing more than 3 points of precision), the numbers and whether it passes;
- any surprise, for example a set where beam loses to greedy.

- [ ] **Step 2: Fill the spec's "Decisions"**

Replace the four bullet lines under `## Decisions` in the spec with the decided values and one line of numbers each. For example: `- Boosting: kept. mine 13.7 → 11.2, tech 23.9 → 23.5, BA 24.7 → 24.6 (beam 6, reserve 2, bonus 2.0, emit 0.5).`

- [ ] **Step 3: Commit the spec**

```bash
cd /Volumes/TEN-SSD/Mac-Offload/work/my/thocr && git add docs/superpowers/specs/2026-12-06-openthai21-edge-design.md && git commit -m "spec: step 0 decisions for OpenThai2.1 Edge

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

After this plan: the Rust plan (`docs/superpowers/plans/2026-12-06-openthai21-rust.md`) is written from the decisions.
