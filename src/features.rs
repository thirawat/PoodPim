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
