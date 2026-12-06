//! iapp/OpenThai2.0-ASR-Streaming (ONNX): FastConformer encoder + greedy RNN-T decode.
//! The whole utterance is encoded at once, which suits push-to-talk dictation.

use std::path::Path;

use anyhow::{Context, Result, anyhow};
use ort::session::Session;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use ort::value::{Tensor, TensorRef};

use crate::features::{N_MELS, SAMPLE_RATE, log_mel};
use crate::hotwords::Hotwords;

const PROMPT_THAI: i64 = 32;
const PROMPT_THAI_ENGLISH: i64 = 63;
const ENC_DIM: usize = 1024;
const STATE_LEN: usize = 2 * 640; // [2, 1, 640]
const MAX_SYMBOLS_PER_FRAME: usize = 10;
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

/// One decoder step on silence, to check that the decoder runs on this machine.
fn decoder_step(decoder: &mut Session) -> Result<()> {
    let frame = vec![0.0f32; ENC_DIM];
    let state = vec![0.0f32; STATE_LEN];
    let res = decoder.run(ort::inputs![
        "encoder_outputs" => TensorRef::from_array_view(([1usize, ENC_DIM, 1], &frame[..]))?,
        "targets" => TensorRef::from_array_view(([1usize, 1], &[0i32][..]))?,
        "target_length" => TensorRef::from_array_view(([1usize], &[1i32][..]))?,
        "input_states_1" => TensorRef::from_array_view(([2usize, 1, 640], &state[..]))?,
        "input_states_2" => TensorRef::from_array_view(([2usize, 1, 640], &state[..]))?,
    ])?;
    let (_, scores) = res["outputs"].try_extract_tensor::<f32>()?;
    if scores.is_empty() || scores.iter().any(|v| !v.is_finite()) {
        return Err(anyhow!("decoder gave no scores or non-finite ones"));
    }
    Ok(())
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
    last: i32,
    s1: Vec<f32>,
    s2: Vec<f32>,
    score: f32,
    /// `score` without any hotword bonus: what the model alone thinks of this text.
    plain: f32,
    ctx: crate::hotwords::State,
}

/// Greedy decoding, one decoder step at a time. During beam search it rides along: while its
/// pieces so far are a hypothesis the beam is expanding on the same frame, the decoder already
/// gave that step's scores (`expand`), so it needs no call of its own. `Recognizer::ride_alone`
/// runs the steps the beam doesn't. (It can't be one more row of the beam's call: the int8
/// decoder quantizes the whole batch at once, so an extra row changes the beam's scores.)
struct Rider {
    s1: Vec<f32>,
    s2: Vec<f32>,
    last: i32,
    tokens: Vec<usize>,
    frames: Vec<u32>,
    blank_bias: f32,
    /// Pieces emitted on the current frame.
    symbols: usize,
    /// Wants another decoder step on the current frame.
    waiting: bool,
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
            symbols: 0,
            waiting: false,
        }
    }

    fn start_frame(&mut self) {
        self.symbols = 0;
        self.waiting = true;
    }

    /// One decoder step's result for this row (`logits`, new states): emit the best piece, or
    /// end the frame on a blank or at `MAX_SYMBOLS_PER_FRAME`.
    fn take(&mut self, logits: &[f32], blank: usize, t: u32, s1: &[f32], s2: &[f32]) {
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            let v = if i == blank { v + self.blank_bias } else { v };
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        if best == blank {
            self.waiting = false;
            return;
        }
        self.tokens.push(best);
        self.frames.push(t);
        self.last = best as i32;
        self.s1.copy_from_slice(s1);
        self.s2.copy_from_slice(s2);
        self.symbols += 1;
        self.waiting = self.symbols < MAX_SYMBOLS_PER_FRAME;
    }
}

fn log_add(a: f32, b: f32) -> f32 {
    let (hi, lo) = (a.max(b), a.min(b));
    hi + (1.0 + (lo - hi).exp()).ln()
}

/// The `n`th best plain score among `hyps`: -inf if there are fewer, +inf if `n` is 0 (no
/// reserve, so no hypothesis is kept for its plain score).
fn nth_best_plain(hyps: &[Hyp], n: usize) -> f32 {
    if n == 0 || hyps.len() < n {
        return if n == 0 { f32::INFINITY } else { f32::NEG_INFINITY };
    }
    let mut p: Vec<f32> = hyps.iter().map(|h| h.plain).collect();
    p.sort_by(|a, b| b.total_cmp(a));
    p[n - 1]
}

/// Hypotheses with the same text are one (scores log-added). Keeps the best `beam` by score,
/// plus any of the best `reserve` by `plain` score that missed the cut; best score first.
///
/// The reserve is there because the hotword bonus is earned piece by piece and only taken back
/// when a match fails: by then, hypotheses chasing English words could have pushed every
/// other one out of a small beam, and the speech they replaced was lost ("…ดูก่อนแล้วค่อยเขียน
/// โค้ด…" decoded as "Cwindows"). The reserve keeps the model's own best reading alive.
fn merge_and_prune(mut hyps: Vec<Hyp>, beam: usize, reserve: usize) -> Vec<Hyp> {
    hyps.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut all: Vec<Hyp> = Vec::with_capacity(hyps.len());
    for h in hyps {
        if let Some(m) = all.iter_mut().find(|m| m.tokens == h.tokens) {
            m.score = log_add(m.score, h.score);
            m.plain = log_add(m.plain, h.plain);
        } else {
            all.push(h);
        }
    }
    if all.len() <= beam {
        return all;
    }
    let mut rest = all.split_off(beam);
    if reserve > 0 {
        // The best `reserve` by plain score overall: those not in the beam already join it.
        let mut plains: Vec<f32> = all.iter().chain(rest.iter()).map(|h| h.plain).collect();
        plains.sort_by(|a, b| b.total_cmp(a));
        let cut = plains[reserve.min(plains.len()) - 1];
        let kept = all.iter().filter(|h| h.plain >= cut).count();
        rest.sort_by(|a, b| b.plain.total_cmp(&a.plain));
        rest.truncate(reserve.saturating_sub(kept));
        rest.retain(|h| h.plain >= cut);
        rest.sort_by(|a, b| b.score.total_cmp(&a.score));
        all.append(&mut rest);
    }
    all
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
    /// Beam search settings (tuned on tools/asr-eval; env overrides for tuning only).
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
        // The int8 decoder: 2.36 s with 4 threads vs 2.80 s with 2 (M3, 11 clips).
        let dec_threads = env_n("POODPIM_DEC_THREADS", cores.min(4));
        let build = |path: std::path::PathBuf, threads: usize| -> Result<Session> {
            Session::builder(&env)?
                // ort defaults to MaxEfficiency, which on macOS routes the model through CoreML;
                // for this model that is ~2x slower than plain CPU, so pin it to the CPU.
                .with_auto_device(AutoDevicePolicy::PreferCPU)
                .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::All))
                .and_then(|b| b.with_intra_threads(threads))
                .map_err(|e| anyhow!("{e}"))?
                .commit_from_file(&path)
                .with_context(|| format!("loading {}", path.display()))
        };
        let enc_path = crate::model::encoder_path(dir).ok_or_else(|| anyhow!("no encoder in {}", dir.display()))?;
        let dec_path = crate::model::decoder_path(dir);
        let name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        eprintln!("loading {} + {} ({threads}/{dec_threads} threads)", name(&enc_path), name(&dec_path));
        let encoder = build(enc_path, threads)?;
        let fp32 = dir.join("decoder_joint.onnx");
        let decoder = if dec_path == fp32 {
            build(dec_path, dec_threads)?
        } else {
            // The int8 decoder was only measured on Apple silicon: if this machine's ONNX
            // Runtime can't load or run it, carry on with the fp32 one.
            match build(dec_path, dec_threads).and_then(|mut d| decoder_step(&mut d).map(|()| d)) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("int8 decoder failed ({e:#}): using {}", name(&fp32));
                    build(fp32, dec_threads)?
                }
            }
        };
        let tokens: Vec<String> = std::fs::read_to_string(dir.join("tokens.txt"))
            .context("reading tokens.txt")?
            .lines()
            .map(str::to_owned)
            .collect();
        let blank = tokens.len();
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
        let (encoded, frames, t_mel) = self.encode(audio, mixed_english)?;
        let t_enc = t_start.elapsed();

        let short = audio.len() < 2 * SAMPLE_RATE as usize;
        let quiet = if self.pause_frames > 0 { crate::segment::quiet_frames(audio, SAMPLE_RATE as usize) } else { Vec::new() };
        let (ids, at, alternatives) = if self.beam > 0 && !short && mixed_english && !vocabulary.is_empty() {
            // The greedy reading among the alternatives rides along in the beam's decoder calls.
            let mut rider = with_alternatives.then(|| Rider::new(self.blank, -1.0));
            let hyps = self.beam_search_all(&encoded, frames, self.beam, self.beam_blank_bias, vocabulary, rider.as_mut())?;
            let alternatives = match rider {
                Some(r) => self.alternatives(&hyps, r, &quiet, vocabulary),
                None => Vec::new(),
            };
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

    /// Log-mel features through the encoder: (encoded frames [frames * ENC_DIM], frames, time
    /// the features took).
    fn encode(&mut self, audio: &[f32], mixed_english: bool) -> Result<(Vec<f32>, usize, std::time::Duration)> {
        let t_start = std::time::Instant::now();
        let (feats, t) = log_mel(audio);
        let t_mel = t_start.elapsed();
        let prompt = if mixed_english { PROMPT_THAI_ENGLISH } else { PROMPT_THAI };
        let enc_out = self.encoder.run(ort::inputs![
            "audio_signal" => Tensor::from_array(([1usize, N_MELS, t], feats))?,
            "length" => Tensor::from_array(([1usize], vec![t as i64]))?,
            "prompt_index" => Tensor::from_array(([1usize], vec![prompt]))?,
        ])?;
        let (shape, data) = enc_out["encoded"].try_extract_tensor::<f32>()?;
        let frames = (shape[1] as usize).min(enc_out["encoded_length"].try_extract_tensor::<i64>()?.1[0] as usize);
        Ok((data[..frames * ENC_DIM].to_vec(), frames, t_mel))
    }

    /// For evaluation (`poodpim nbest`): every hypothesis the beam search ends with, best first,
    /// as (text, score with hotword bonus, score of the model alone). Text as `transcribe` gives.
    pub fn nbest(&mut self, audio: &[f32], vocabulary: &Hotwords) -> Result<Vec<(String, f32, f32)>> {
        let (encoded, frames, _) = self.encode(audio, true)?;
        let hyps = self.beam_search_all(&encoded, frames, self.beam, self.beam_blank_bias, vocabulary, None)?;
        let quiet = if self.pause_frames > 0 { crate::segment::quiet_frames(audio, SAMPLE_RATE as usize) } else { Vec::new() };
        Ok(hyps.into_iter().map(|h| (self.detokenize(&h.tokens, &h.frames, &quiet, vocabulary), h.score, h.plain)).collect())
    }

    fn greedy(&mut self, enc: &[f32], frames: usize, blank_bias: f32) -> Result<(Vec<usize>, Vec<u32>)> {
        let mut r = Rider::new(self.blank, blank_bias);
        for t in 0..frames {
            r.start_frame();
            self.ride_alone(&enc[t * ENC_DIM..(t + 1) * ENC_DIM], t as u32, &mut r)?;
        }
        Ok((r.tokens, r.frames))
    }

    /// The rest of `r`'s steps on `frame`, in decoder calls of its own.
    fn ride_alone(&mut self, frame: &[f32], t: u32, r: &mut Rider) -> Result<()> {
        let one = [1i32];
        while r.waiting {
            let last = [r.last];
            let res = self.decoder.run(ort::inputs![
                "encoder_outputs" => TensorRef::from_array_view(([1usize, ENC_DIM, 1], frame))?, // [1, 1024, 1]
                "targets" => TensorRef::from_array_view(([1usize, 1], &last[..]))?,
                "target_length" => TensorRef::from_array_view(([1usize], &one[..]))?,
                "input_states_1" => TensorRef::from_array_view(([2usize, 1, 640], &r.s1[..]))?,
                "input_states_2" => TensorRef::from_array_view(([2usize, 1, 640], &r.s2[..]))?,
            ])?;
            let (_, scores) = res["outputs"].try_extract_tensor::<f32>()?;
            let (_, o1) = res["output_states_1"].try_extract_tensor::<f32>()?;
            let (_, o2) = res["output_states_2"].try_extract_tensor::<f32>()?;
            r.take(scores, self.blank, t, o1, o2);
        }
        Ok(())
    }

    /// Beam search over the RNN-T, with hotword biasing: each piece that continues a hotword
    /// earns `bonus`, withdrawn if the match fails. All hypotheses of a step go through the
    /// decoder in one batched call; scores are log-softmax. A hypothesis may emit up to
    /// `BEAM_SYMBOLS_PER_FRAME` pieces in one 80 ms frame (fast speech needs more than one;
    /// with a single one, letters went missing), but only while it can still make the beam.
    ///
    /// Every hypothesis left at the end, best first (an unfinished hotword match doesn't count).
    /// `rider`, if given, is decoded greedily over the same frames along the way.
    fn beam_search_all(&mut self, enc: &[f32], frames: usize, beam: usize, blank_bias: f32, hw: &Hotwords, mut rider: Option<&mut Rider>) -> Result<Vec<Hyp>> {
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
            if let Some(r) = rider.as_deref_mut() {
                r.start_frame();
            }
            // Hypotheses that have ended this frame (with a blank), and ones that may go on.
            let mut ended: Vec<Hyp> = Vec::with_capacity(beam * 2);
            let mut active = std::mem::take(&mut hyps);
            for step in 0..BEAM_SYMBOLS_PER_FRAME {
                if active.is_empty() {
                    break;
                }
                let expanded = self.expand(frame, t as u32, &active, beam, blank_bias, hw, rider.as_deref_mut())?;
                let mut going_on = Vec::new();
                for (h, emitted) in expanded {
                    if emitted { going_on.push(h) } else { ended.push(h) }
                }
                ended = merge_and_prune(ended, beam, self.reserve);
                // Only pursue a longer emission if it could still beat the beam's last place.
                // (or the reserve's last place, by plain score).
                let floor = if ended.len() >= beam { ended[beam - 1].score } else { f32::NEG_INFINITY };
                let plain_floor = nth_best_plain(&ended, self.reserve);
                going_on.retain(|h| h.score > floor || h.plain > plain_floor);
                active = merge_and_prune(going_on, beam, self.reserve);
                if step + 1 == BEAM_SYMBOLS_PER_FRAME {
                    ended.append(&mut active); // out of symbols: move on without a blank
                }
            }
            hyps = merge_and_prune(ended, beam, self.reserve);
            if let Some(r) = rider.as_deref_mut() {
                self.ride_alone(frame, t as u32, r)?;
            }
        }
        // An unfinished hotword match doesn't count.
        for h in &mut hyps {
            h.score -= hw.pending(h.ctx);
        }
        hyps.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(hyps)
    }

    /// One decoder call for all `hyps` on `frame`: for each, the blank extension (emitted =
    /// false, same state) and the `beam` best pieces (emitted = true, new state). A `rider` still
    /// waiting on this frame, with the same pieces as one of `hyps`, takes its step from that row.
    #[allow(clippy::too_many_arguments)]
    fn expand(&mut self, frame: &[f32], t: u32, hyps: &[Hyp], beam: usize, blank_bias: f32, hw: &Hotwords, rider: Option<&mut Rider>) -> Result<Vec<(Hyp, bool)>> {
        let rider = rider.filter(|r| r.waiting).and_then(|r| {
            let row = hyps.iter().position(|h| h.last == r.last && h.tokens == r.tokens)?;
            Some((r, row))
        });
        let b = hyps.len();
        let half = STATE_LEN / 2;
        let vocab = self.blank + 1;
        // encoder_outputs [B, 1024, 1], targets [B, 1], states [2, B, 640]
        let enc_b: Vec<f32> = (0..b).flat_map(|_| frame.iter().copied()).collect();
        let targets: Vec<i32> = hyps.iter().map(|h| h.last).collect();
        let lens = vec![1i32; b];
        let pack = |f: &dyn Fn(&Hyp) -> &Vec<f32>| -> Vec<f32> {
            let mut v = Vec::with_capacity(STATE_LEN * b);
            for layer in 0..2 {
                for h in hyps {
                    v.extend_from_slice(&f(h)[layer * half..(layer + 1) * half]);
                }
            }
            v
        };
        let (s1, s2) = (pack(&|h| &h.s1), pack(&|h| &h.s2));
        let res = self.decoder.run(ort::inputs![
            "encoder_outputs" => TensorRef::from_array_view(([b, ENC_DIM, 1], &enc_b[..]))?,
            "targets" => TensorRef::from_array_view(([b, 1], &targets[..]))?,
            "target_length" => TensorRef::from_array_view(([b], &lens[..]))?,
            "input_states_1" => TensorRef::from_array_view(([2usize, b, 640], &s1[..]))?,
            "input_states_2" => TensorRef::from_array_view(([2usize, b, 640], &s2[..]))?,
        ])?;
        let (_, scores) = res["outputs"].try_extract_tensor::<f32>()?;
        let (_, o1) = res["output_states_1"].try_extract_tensor::<f32>()?;
        let (_, o2) = res["output_states_2"].try_extract_tensor::<f32>()?;
        let unpack = |o: &[f32], i: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(STATE_LEN);
            for layer in 0..2 {
                let base = layer * b * half + i * half;
                v.extend_from_slice(&o[base..base + half]);
            }
            v
        };
        if let Some((r, i)) = rider {
            r.take(&scores[i * vocab..(i + 1) * vocab], self.blank, t, &unpack(o1, i), &unpack(o2, i));
        }
        let mut out = Vec::with_capacity(b * (beam + 1));
        for (i, h) in hyps.iter().enumerate() {
            let logits = &scores[i * vocab..(i + 1) * vocab];
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = max + logits.iter().map(|&v| (v - max).exp()).sum::<f32>().ln();
            // Every hypothesis ends each frame with one blank, so a bias on the blank would cancel
            // out; the same preference for emitting is given as a bonus per emitted piece.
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
            let (n1, n2) = (unpack(o1, i), unpack(o2, i));
            for (k, v) in top {
                let (ctx, delta) = hw.advance(h.ctx, &self.tokens[k], self.bonus);
                let mut tokens = h.tokens.clone();
                tokens.push(k);
                let mut frames = h.frames.clone();
                frames.push(t);
                let plain = h.plain + v - lse - blank_bias;
                let score = h.score + v - lse - blank_bias + delta;
                out.push((Hyp { tokens, frames, last: k as i32, s1: n1.clone(), s2: n2.clone(), score, plain, ctx }, true));
            }
        }
        Ok(out)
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

    fn hyp(tokens: &[usize], score: f32, plain: f32) -> Hyp {
        Hyp { tokens: tokens.to_vec(), frames: vec![0; tokens.len()], last: 0, s1: Vec::new(), s2: Vec::new(), score, plain, ctx: Default::default() }
    }

    #[test]
    fn the_reserve_keeps_the_best_reading_without_hotwords() {
        // Three hypotheses inflated by unfinished hotword matches, and the model's own best.
        let hyps = || vec![hyp(&[1], -1.0, -9.0), hyp(&[2], -2.0, -9.0), hyp(&[3], -3.0, -9.0), hyp(&[4], -4.0, -2.0)];
        let ids = |v: Vec<Hyp>| v.into_iter().map(|h| h.tokens[0]).collect::<Vec<_>>();
        assert_eq!(ids(merge_and_prune(hyps(), 2, 0)), [1, 2]);
        assert_eq!(ids(merge_and_prune(hyps(), 2, 1)), [1, 2, 4]);
        // The model's best already in the beam: nothing added.
        let plain_best_first = vec![hyp(&[1], -1.0, -1.0), hyp(&[2], -2.0, -9.0), hyp(&[3], -3.0, -3.0)];
        assert_eq!(ids(merge_and_prune(plain_best_first, 2, 1)), [1, 2]);
    }

    #[test]
    fn same_text_is_merged_before_pruning() {
        let v = merge_and_prune(vec![hyp(&[1], -1.0, -1.0), hyp(&[1], -1.0, -1.0), hyp(&[2], -1.5, -1.5)], 1, 0);
        assert_eq!(v.len(), 1);
        assert!((v[0].score - (-1.0 + 2f32.ln())).abs() < 1e-5 && (v[0].plain - v[0].score).abs() < 1e-5);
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
