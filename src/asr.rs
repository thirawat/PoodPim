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
/// Blank bias of greedy decoding: the lowest CER on the user's recordings in the prototype
/// (asr-eval lab/ot21 RESULTS.md: 13.23% against 13.71% at 0). Also used for the greedy
/// reading among glow's alternatives. Clips under 2 s keep the bias they had with OpenThai2.0.
const GREEDY_BLANK_BIAS: f32 = -1.5;
const SHORT_BLANK_BIAS: f32 = -2.5;
/// Default for `pause_frames` (80 ms each), tuned on tools/asr-eval (see docs/how-it-works.md).
const PAUSE_FRAMES: u32 = 8;

/// The shortest silence (ms) that makes a pause between two words. On the BA clips: 300 ms
/// also spaced thinking pauses inside phrases ("มีการ มีประสบการณ์"); 500 ms kept mostly the
/// breaks between clauses; 700 ms left almost none. POODPIM_PAUSE_MS overrides it for tuning.
const PAUSE_MS: usize = 500;

/// Whether the audio between encoder frames `a` and `b` (80 ms each) holds a silence of
/// PAUSE_MS or more. The model emits a piece a little after it is heard, so the window starts
/// 160 ms before `a`.
fn silence_between(quiet: &[bool], a: u32, b: u32) -> bool {
    let q = crate::segment::QUIET_FRAME_MS;
    let from = ((a as usize * 80).saturating_sub(160) / q).min(quiet.len());
    let to = ((b as usize * 80) / q).min(quiet.len());
    let ms = std::env::var("POODPIM_PAUSE_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(PAUSE_MS);
    let need = ms.div_ceil(q);
    let mut run = 0;
    for &s in &quiet[from..to] {
        run = if s { run + 1 } else { 0 };
        if run >= need {
            return true;
        }
    }
    false
}

/// Marks a pause in the text while it is put together (see `pause_spaces`).
const PAUSE: char = '\u{1F}';

/// Ending particles: a pause before them is the speaker trailing off, not a new clause
/// ("ยังไง นะครับ" reads wrong), so no space goes there.
const PARTICLES: &[&str] = &[
    "ครับ", "ค่ะ", "คะ", "ค่า", "นะ", "น่ะ", "ฮะ", "ฮับ", "เนี่ย", "อะ", "อ่ะ", "จ้ะ", "จ้า", "แหละ", "ล่ะ", "มั้ย", "ไหม", "เหรอ", "หรอ",
];

/// Whether `text` starts with an ending particle as a word of its own, not the start of a
/// longer word: "อะไร", "คะแนน", "ค่าใช้จ่าย", "ไหม้" don't count.
pub fn starts_with_particle(text: &str) -> bool {
    PARTICLES.iter().any(|p| {
        let Some(after) = text.strip_prefix(p) else { return false };
        let next = after.chars().next();
        // A vowel sign or tone mark next belongs to the same syllable ("ไหม้").
        let same_syllable = next.is_some_and(|c| matches!(c, '\u{0E31}' | '\u{0E33}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}'));
        let longer_word = match *p {
            "อะ" => after.starts_with("ไร"),
            "คะ" => after.starts_with("แนน"),
            // ค่า at the start of a clause is nearly always the noun (ค่าไฟ, ค่าเฉลี่ย).
            "ค่า" => next.is_some_and(starts_thai_word),
            _ => false,
        };
        !same_syllable && !longer_word
    })
}

/// Turns pause marks into spaces, except before an ending particle.
fn pause_spaces(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find(PAUSE) {
        out.push_str(&rest[..i]);
        rest = &rest[i + PAUSE.len_utf8()..];
        if !starts_with_particle(rest) {
            out.push(' ');
        }
    }
    out.push_str(rest);
    out
}

/// A Thai character a word can start with: not a vowel sign or tone mark that belongs to the
/// letter before it, and not ๆ (it repeats the word before).
fn starts_thai_word(c: char) -> bool {
    ('\u{0E01}'..='\u{0E30}').contains(&c) && c != '\u{0E30}' || ('\u{0E40}'..='\u{0E44}').contains(&c)
}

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

    fn durations(&self, i: usize) -> &[f32] {
        let w = self.width();
        &self.out[i * w + self.vocab..(i + 1) * w]
    }

    fn s1(&self, i: usize) -> &[f32] {
        &self.states_1[i * STATE_LEN..(i + 1) * STATE_LEN]
    }

    fn s2(&self, i: usize) -> &[f32] {
        &self.states_2[i * STATE_LEN..(i + 1) * STATE_LEN]
    }
}

/// A decoder row: the encoder frame it is on (ENC_DIM values), its last piece, state 1, state 2.
type Row<'a> = (&'a [f32], i32, &'a [f32], &'a [f32]);

/// One decoder call for `rows` hypotheses, each on its own encoder frame. In: encoder_outputs
/// [B, 256, 1] f32, targets [B, 1] i32, target_length [B] i32, input_states_1/2 [1, B, 640]
/// f32. Out: outputs [B, 1, 1, vocab + 5], prednet_lengths, output_states_1/2 [1, B, 640].
/// A row's outputs don't depend on the other rows: with the fp32 decoder they are the same, bit
/// for bit, in any batch (checked on batches of 1 to 9). With the int8 one they weren't.
fn run_step(decoder: &mut Session, rows: &[Row], vocab: usize) -> Result<Step> {
    let b = rows.len();
    let enc: Vec<f32> = rows.iter().flat_map(|r| r.0.iter().copied()).collect();
    let targets: Vec<i32> = rows.iter().map(|r| r.1).collect();
    let lengths = vec![1i32; b];
    let s1: Vec<f32> = rows.iter().flat_map(|r| r.2.iter().copied()).collect();
    let s2: Vec<f32> = rows.iter().flat_map(|r| r.3.iter().copied()).collect();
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

/// Frame `t` of `frames_major`'s output.
fn frame(enc: &[f32], t: u32) -> &[f32] {
    let t = t as usize;
    &enc[t * ENC_DIM..(t + 1) * ENC_DIM]
}

/// What `transcribe` gives (`text`) and other readings of the same speech, for showing where
/// the text is unsure (`crate::glow`). No alternatives where only greedy decoding ran.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Readings {
    pub text: String,
    /// The best by the model alone, beam #2, beam #3, greedy: in that order, may repeat `text`.
    pub alternatives: Vec<String>,
}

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

/// Greedy TDT decoding (NeMo's GreedyTDTInfer, as iApp's edge_onnx.py and asr-eval's
/// lab/ot21 `Model.greedy`), one decoder step at a time. The piece is the arg-max of the token
/// logits (with `blank_bias` added to the blank's), and the jump is the arg-max of the duration
/// logits. A blank that stays on its frame ends the frame, and so do MAX_SYMBOLS_PER_FRAME
/// steps on one frame.
///
/// It is a state machine so that it can ride along with the beam search (`beam_search`).
/// When the beam expands a hypothesis with the same pieces on the frame the rider is on, that
/// row's scores are also the rider's next step, at no cost. Otherwise the rider's step is one
/// extra row, on its own frame, in the beam's call: far cheaper than a call of its own, and
/// it changes no other row (`run_step`). `ride_until` runs the steps left when the beam is
/// done.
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

fn log_add(a: f32, b: f32) -> f32 {
    let (hi, lo) = (a.max(b), a.min(b));
    hi + (1.0 + (lo - hi).exp()).ln()
}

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
/// Moves the hypotheses at or past the last frame `end` from `pool` to `done` and returns the
/// others. An unfinished hotword match doesn't count: its bonus is withdrawn as the hypothesis
/// finishes, before `done` is merged and pruned (to `beam` + `reserve`) on the scores they end with.
fn finish(pool: Vec<Hyp>, done: &mut Vec<Hyp>, end: u32, hw: &Hotwords, beam: usize, reserve: usize) -> Vec<Hyp> {
    let (finished, going): (Vec<Hyp>, Vec<Hyp>) = pool.into_iter().partition(|h| h.t >= end);
    done.extend(finished.into_iter().map(|mut h| {
        h.score -= hw.pending(h.ctx);
        h
    }));
    *done = prune(merge(std::mem::take(done), false), beam, reserve);
    going
}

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

/// ONNX Runtime allows one environment per process, so every load shares this one. (Building
/// a second failed with "only one environment is allowed per process", which broke loading
/// the model again: switching back to Local mode, or to the int8 model.)
fn environment() -> Result<std::sync::Arc<ort::environment::Environment>> {
    static ENV: std::sync::Mutex<Option<std::sync::Arc<ort::environment::Environment>>> = std::sync::Mutex::new(None);
    let mut env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = env.as_ref() {
        return Ok(e.clone());
    }
    let e = std::sync::Arc::new(ort::init().with_name("poodpim").build()?);
    *env = Some(e.clone());
    Ok(e)
}

pub struct OpenThaiAsr {
    _env: std::sync::Arc<ort::environment::Environment>,
    encoder: Session,
    decoder: Session,
    tokens: Vec<String>,
    blank: usize,
    /// Beam search settings (see load_with; env overrides for tuning only). Each emitted piece
    /// earns -`beam_blank_bias`.
    beam: usize,
    reserve: usize,
    bonus: f32,
    beam_blank_bias: f32,
    /// Silence between two tokens, in 80 ms frames, that becomes a space (0 = off).
    pause_frames: u32,
}

impl OpenThaiAsr {
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_with(dir, true)
    }

    /// `warm_up`: run the model twice on noise so the first real dictation is fast. Not worth
    /// it when real speech follows straight away (loading again after being freed when idle).
    #[allow(clippy::result_large_err)] // ort's builder error, mapped to anyhow straight away
    pub fn load_with(dir: &Path, warm_up: bool) -> Result<Self> {
        let env = environment()?;
        let env_n = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let threads = env_n("POODPIM_ENC_THREADS", cores.min(4));
        // The decoder: measured on the tech clips (plan Task 12), 4 threads beat 1.
        let dec_threads = env_n("POODPIM_DEC_THREADS", cores.min(4));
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
        let check = run_step(&mut decoder, &[(&[0.0; ENC_DIM], blank as i32, &zeros[..], &zeros[..])], blank + 1)?;
        if check.out.iter().any(|v| !v.is_finite()) {
            return Err(anyhow!("{} gave non-finite scores", crate::model::DECODER));
        }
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

    /// One decoder call for `rows` (see `run_step`).
    fn step(&mut self, rows: &[Row]) -> Result<Step> {
        run_step(&mut self.decoder, rows, self.blank + 1)
    }

    /// Speech (16 kHz mono) to text. With `mixed_english` and a non-empty `vocabulary`, beam
    /// search favours the vocabulary's words; otherwise greedy decoding.
    pub fn transcribe(&mut self, audio: &[f32], mixed_english: bool, vocabulary: &Hotwords) -> Result<String> {
        Ok(self.decode(audio, mixed_english, vocabulary, false)?.text)
    }

    /// As `transcribe`, with the other readings beam search leaves (none for greedy decoding).
    pub fn transcribe_readings(&mut self, audio: &[f32], mixed_english: bool, vocabulary: &Hotwords) -> Result<Readings> {
        self.decode(audio, mixed_english, vocabulary, true)
    }

    /// `transcribe_readings`, but alternatives only `with_alternatives` (they cost an extra
    /// greedy pass, wasted where only the text is wanted).
    fn decode(&mut self, audio: &[f32], mixed_english: bool, vocabulary: &Hotwords, with_alternatives: bool) -> Result<Readings> {
        if audio.len() < (SAMPLE_RATE as usize) / 5 {
            return Ok(Readings::default());
        }
        let t_start = std::time::Instant::now();
        let (encoded, frames, t_mel) = self.encode(audio)?;
        let t_enc = t_start.elapsed();

        let short = audio.len() < 2 * SAMPLE_RATE as usize;
        let quiet = if self.pause_frames > 0 { crate::segment::quiet_frames(audio, SAMPLE_RATE as usize) } else { Vec::new() };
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
        } else {
            let (ids, at) = self.greedy(&encoded, frames, if short { SHORT_BLANK_BIAS } else { GREEDY_BLANK_BIAS })?;
            (ids, at, Vec::new())
        };
        if std::env::var_os("POODPIM_TIMING").is_some() {
            eprintln!("mel {:?} enc {:?} dec {:?} frames {frames} tokens {}", t_mel, t_enc - t_mel, t_start.elapsed() - t_enc, ids.len());
        }
        Ok(Readings { text: self.detokenize(&ids, &at, &quiet, vocabulary), alternatives })
    }

    /// The readings glow compares the text with (asr-eval lab/magi.py measured these four):
    /// the best hypothesis by the model alone, beam #2 and #3, and greedy decoding of the same
    /// encoder frames (`greedy`, with the blank bias of the plain greedy path).
    fn alternatives(&self, hyps: &[Hyp], greedy: Rider, quiet: &[bool], vocabulary: &Hotwords) -> Vec<String> {
        let mut out: Vec<String> = hyps
            .iter()
            .max_by(|a, b| a.plain.total_cmp(&b.plain))
            .into_iter()
            .chain(hyps.iter().skip(1).take(2))
            .map(|h| self.detokenize(&h.tokens, &h.frames, quiet, vocabulary))
            .collect();
        out.push(self.detokenize(&greedy.tokens, &greedy.frames, quiet, vocabulary));
        out
    }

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

    /// For evaluation (`poodpim nbest`): every hypothesis the beam search ends with, best first,
    /// as (text, score with hotword bonus, score of the model alone). Text as `transcribe` gives.
    pub fn nbest(&mut self, audio: &[f32], vocabulary: &Hotwords) -> Result<Vec<(String, f32, f32)>> {
        let (encoded, frames, _) = self.encode(audio)?;
        let hyps = self.beam_search(&encoded, frames, vocabulary, None)?;
        let quiet = if self.pause_frames > 0 { crate::segment::quiet_frames(audio, SAMPLE_RATE as usize) } else { Vec::new() };
        Ok(hyps.into_iter().map(|h| (self.detokenize(&h.tokens, &h.frames, &quiet, vocabulary), h.score, h.plain)).collect())
    }

    fn greedy(&mut self, enc: &[f32], frames: usize, blank_bias: f32) -> Result<(Vec<usize>, Vec<u32>)> {
        let mut r = Rider::new(self.blank, blank_bias);
        self.ride_until(enc, frames, &mut r, frames)?;
        Ok((r.tokens, r.frames))
    }

    /// `r`'s steps, in decoder calls of its own, until it reaches frame `until` (or the end).
    fn ride_until(&mut self, enc: &[f32], frames: usize, r: &mut Rider, until: usize) -> Result<()> {
        while (r.t as usize) < until.min(frames) {
            let s = self.step(&[(frame(enc, r.t), r.last, &r.s1[..], &r.s2[..])])?;
            r.take(s.tokens(0), s.durations(0), self.blank, s.s1(0), s.s2(0));
        }
        Ok(())
    }

    /// TDT beam search with hotword boosting, as asr-eval's prototype (lab/ot21/ot21.py
    /// `_beam`) but for one thing: an unfinished hotword match's bonus is withdrawn as soon as
    /// a hypothesis finishes, so finished ones are pruned on the scores they end with (the
    /// prototype withdraws it only at the end, after pruning). Every hypothesis carries its
    /// frame. Each step expands all live hypotheses on the earliest frame in one batched
    /// decoder call. Scores are the log-softmax of the token logits plus the log-softmax of the
    /// duration logits:
    /// - a blank moves a hypothesis on by its best duration of 1 or more;
    /// - each of the `beam` best pieces is emitted with its best duration, 0 included; 0 keeps
    ///   it on the frame, with at most MAX_SYMBOLS_PER_FRAME pieces there.
    ///
    /// Each piece that continues a hotword earns `bonus` (withdrawn if the match fails), and
    /// each emitted piece earns −`beam_blank_bias`. The same pieces on the same frame merge,
    /// and each frame keeps `beam` + `reserve` (`prune`). A hypothesis at or past the last
    /// frame is finished.
    ///
    /// Returns the finished hypotheses that survive pruning, best first. If `rider` is given,
    /// it is decoded greedily over the same frames along the way, one step in each call that
    /// finds it on or behind the beam's frame: from the beam's row where the pieces match, else
    /// as an extra row. It never waits on the beam, nor the beam on it, so both loops end as
    /// they would alone: each step moves a hypothesis (or the rider) on a frame or adds a
    /// piece, at most MAX_SYMBOLS_PER_FRAME per frame.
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
            let (group, rest): (Vec<Hyp>, Vec<Hyp>) = live.into_iter().partition(|h| h.t == t);
            // A rider on or behind this frame takes one step in this call: on a row with its
            // pieces if there is one, else on an extra row of its own (row `group.len()`).
            let ride = rider.as_deref_mut().filter(|r| r.t <= t).map(|r| {
                let i = group.iter().position(|h| r.t == t && h.tokens == r.tokens).unwrap_or(group.len());
                (r, i)
            });
            let s = {
                let mut rows: Vec<Row> = group.iter().map(|h| (frame(enc, t), h.last, &h.s1[..], &h.s2[..])).collect();
                if let Some((r, i)) = &ride
                    && *i == group.len()
                {
                    rows.push((frame(enc, r.t), r.last, &r.s1[..], &r.s2[..]));
                }
                self.step(&rows)?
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
            let going = finish(pool, &mut done, end, hw, beam, reserve);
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
        }
        if let Some(r) = rider {
            self.ride_until(enc, frames, r, frames)?;
        }
        done.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(done)
    }

    /// Token pieces to text. A pause between two Thai pieces becomes a space (Thai marks the end
    /// of a clause with a space, not punctuation): the model waited `pause_frames` or more
    /// between them, and the audio in between has a silence of PAUSE_MS or more (a long wait
    /// alone is sometimes just the model emitting late). `quiet`: silent 20 ms frames.
    fn detokenize(&self, ids: &[usize], at: &[u32], quiet: &[bool], vocabulary: &Hotwords) -> String {
        let mut text = String::new();
        for (k, piece) in ids.iter().filter_map(|&i| self.tokens.get(i)).enumerate() {
            if k > 0 && self.pause_frames > 0 && at[k].saturating_sub(at[k - 1]) >= self.pause_frames && silence_between(quiet, at[k - 1], at[k]) {
                let next = piece.chars().next();
                let prev = text.chars().next_back();
                if next.is_some_and(starts_thai_word) && prev.is_some_and(|c| ('\u{0E01}'..='\u{0E5B}').contains(&c)) {
                    text.push(PAUSE);
                }
            }
            text.push_str(piece);
        }
        let text = pause_spaces(&text);
        // The vocabulary spells sara am as nikhahit + sara aa (U+0E4D U+0E32); use the
        // single code point U+0E33 (ำ) so search and spell-check work on the result.
        let text = text.replace('\u{2581}', " ").replace("\u{0E4D}\u{0E32}", "\u{0E33}");
        let text = crate::hotwords::thai_acronyms_to_latin(&text);
        vocabulary.canonical_case(&vocabulary.fix_doubled_letters(&text)).trim().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn a_hotword_half_matched_at_the_last_frame_loses_its_bonus_before_pruning() {
        let (hw, bonus, end) = (Hotwords::new("Nvidia"), 1.5, 10);
        // Hypothesis 1 ends on "▁Nv", half of Nvidia: its score carries a bonus not yet earned.
        let (ctx, delta) = hw.advance(Default::default(), "▁Nv", bonus);
        assert!(delta == bonus && hw.pending(ctx) == bonus);
        let mut half = hyp(&[1], end, -1.0 + delta, -1.0);
        half.ctx = ctx;
        let plain = hyp(&[2], end, -0.8, -0.8);
        let going = hyp(&[3], end - 1, -0.1, -0.1);

        let mut done = Vec::new();
        let live = finish(vec![half, plain, going], &mut done, end, &hw, 1, 0);
        assert_eq!(firsts(&live), [3], "one not at the last frame goes on");
        assert_eq!(firsts(&done), [2], "with its bonus (0.5) the half match would have beaten -0.8 and been kept");

        // Kept (beam 2), it ends on the model's score alone.
        let mut half = hyp(&[1], end + 2, -1.0 + delta, -1.0);
        half.ctx = ctx;
        let mut done = Vec::new();
        finish(vec![half, hyp(&[2], end, -0.8, -0.8)], &mut done, end, &hw, 2, 0);
        assert_eq!(firsts(&done), [2, 1]);
        assert!((done[1].score - -1.0).abs() < 1e-6, "{}", done[1].score);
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

    #[test]
    fn pauses_become_spaces_but_not_before_particles() {
        let p = PAUSE;
        assert_eq!(pause_spaces(&format!("ข้อสามคือ{p}ยอดขาย")), "ข้อสามคือ ยอดขาย");
        assert_eq!(pause_spaces(&format!("ยังไง{p}นะครับ{p}แน่นอน")), "ยังไงนะครับ แน่นอน");
        // Words that only start like a particle still get their space.
        assert_eq!(pause_spaces(&format!("ทำแบบนี้{p}อะไรก็ได้")), "ทำแบบนี้ อะไรก็ได้");
        assert_eq!(pause_spaces(&format!("ข้อสอบ{p}คะแนนดี{p}ค่าใช้จ่ายต่ำ{p}ไหม้หมด")), "ข้อสอบ คะแนนดี ค่าใช้จ่ายต่ำ ไหม้หมด");
        assert_eq!(pause_spaces(&format!("ได้{p}ค่ะ{p}ดีไหม{p}คะ")), "ได้ค่ะ ดีไหมคะ");
    }

    #[test]
    fn a_pause_needs_real_silence() {
        // 20 ms frames: speech for 1 s, silence for 0.6 s, speech again.
        let quiet: Vec<bool> = (0..130).map(|i| (50..80).contains(&i)).collect();
        assert!(silence_between(&quiet, 10, 20), "0.6 s of silence between 0.8 s and 1.6 s");
        assert!(!silence_between(&quiet, 2, 8), "speech only");
        let short: Vec<bool> = (0..130).map(|i| (50..60).contains(&i)).collect();
        assert!(!silence_between(&short, 10, 20), "0.2 s is a breath, not a pause");
    }
}
