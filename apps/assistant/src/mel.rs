//! Whisper's input: the log-mel spectrogram of 30 s of audio, as its
//! feature extractor computes it.

use std::f64::consts::PI;

const FFT: usize = 400;
const HOP: usize = 160;
const BINS: usize = FFT / 2 + 1;

pub struct Mel {
    bands: usize,
    /// Weights of each band over the frequency bins, `[bands, BINS]`.
    filters: Vec<f32>,
    window: Vec<f32>,
    /// Cosines and sines of the bins over a window, `[BINS, FFT]` each.
    cos: Vec<f32>,
    sin: Vec<f32>,
}

/// Mels of a frequency, on the Slaney scale: linear to 1 kHz, logarithmic
/// past.
fn mel(hz: f64) -> f64 {
    let step = 6.4f64.ln() / 27.0;
    match hz < 1000.0 {
        true => hz * 3.0 / 200.0,
        false => 15.0 + (hz / 1000.0).ln() / step,
    }
}

fn hz(mel: f64) -> f64 {
    let step = 6.4f64.ln() / 27.0;
    match mel < 15.0 {
        true => mel * 200.0 / 3.0,
        false => 1000.0 * ((mel - 15.0) * step).exp(),
    }
}

impl Mel {
    pub fn new(bands: usize) -> Self {
        let rate = super::wav::RATE as f64;
        // Triangles between band edges evenly spaced in mels, of unit area.
        let top = mel(rate / 2.0);
        let edges: Vec<f64> = (0..bands + 2)
            .map(|i| hz(top * i as f64 / (bands + 1) as f64))
            .collect();
        let mut filters = vec![0.0; bands * BINS];
        for band in 0..bands {
            let (low, mid, high) = (edges[band], edges[band + 1], edges[band + 2]);
            for bin in 0..BINS {
                let f = bin as f64 * rate / FFT as f64;
                let weight = ((f - low) / (mid - low)).min((high - f) / (high - mid));
                filters[band * BINS + bin] = (weight.max(0.0) * 2.0 / (high - low)) as f32;
            }
        }
        let window = (0..FFT)
            .map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / FFT as f64).cos()) as f32)
            .collect();
        let angle = |k: usize, n: usize| 2.0 * PI * ((k * n) % FFT) as f64 / FFT as f64;
        let table = |f: fn(f64) -> f64| {
            (0..BINS * FFT)
                .map(|i| f(angle(i / FFT, i % FFT)) as f32)
                .collect()
        };
        Self {
            bands,
            filters,
            window,
            cos: table(f64::cos),
            sin: table(f64::sin),
        }
    }

    /// The spectrogram of `audio` at 16 kHz, padded with silence to
    /// `frames` frames of 10 ms, time-major: `[frames, bands]`.
    pub fn compute(&self, audio: &[f32], frames: usize) -> Vec<f32> {
        let samples = frames * HOP;
        let audio = &audio[..audio.len().min(samples)];
        // Centered windows: the audio is padded by reflection, then zeros.
        let sample = |i: isize| -> f32 {
            let i = if i < 0 { -i } else { i } as usize;
            audio.get(i).copied().unwrap_or(0.0)
        };
        let mut out = vec![0.0f32; frames * self.bands];
        let mut frame = vec![0.0f32; FFT];
        let mut power = vec![0.0f32; BINS];
        let silent = audio.len().div_ceil(HOP) + 2;
        for t in 0..frames {
            let row = &mut out[t * self.bands..][..self.bands];
            if t > silent {
                row.fill(1e-10);
                continue;
            }
            for (n, x) in frame.iter_mut().enumerate() {
                *x = sample((t * HOP + n) as isize - (FFT / 2) as isize) * self.window[n];
            }
            for (k, p) in power.iter_mut().enumerate() {
                let (cos, sin) = (&self.cos[k * FFT..][..FFT], &self.sin[k * FFT..][..FFT]);
                let (mut re, mut im) = (0.0f32, 0.0f32);
                for n in 0..FFT {
                    re += frame[n] * cos[n];
                    im += frame[n] * sin[n];
                }
                *p = re * re + im * im;
            }
            for (band, value) in row.iter_mut().enumerate() {
                let weights = &self.filters[band * BINS..][..BINS];
                let sum: f32 = weights.iter().zip(&power).map(|(w, p)| w * p).sum();
                *value = sum.max(1e-10);
            }
        }
        // Logarithms, at most 8 below the loudest, scaled near [-1, 1].
        out.iter_mut().for_each(|v| *v = v.log10());
        let top = out.iter().copied().fold(f32::MIN, f32::max);
        out.iter_mut()
            .for_each(|v| *v = (v.max(top - 8.0) + 4.0) / 4.0);
        out
    }
}
