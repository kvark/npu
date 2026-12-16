//! Audio of WAV files: 16-bit PCM, as recorders write it, at 16 kHz mono
//! for Whisper.

/// The sample rate Whisper hears at.
pub const RATE: usize = 16000;

/// Samples of a WAV file of 16-bit PCM, mixed to mono and resampled to
/// [`RATE`].
pub fn read(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let (mut channels, mut rate, mut bits) = (0, 0, 0);
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let size = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        let body = &bytes[at + 8..(at + 8 + size).min(bytes.len())];
        match id {
            b"fmt " => {
                if body.len() < 16 {
                    return Err("its format is cut short".into());
                }
                let format = u16::from_le_bytes([body[0], body[1]]);
                if format != 1 {
                    return Err(format!("format {format}, not PCM"));
                }
                channels = u16::from_le_bytes([body[2], body[3]]) as usize;
                rate = u32::from_le_bytes(body[4..8].try_into().unwrap()) as usize;
                bits = u16::from_le_bytes([body[14], body[15]]);
            }
            b"data" => {
                if bits != 16 || channels == 0 || rate == 0 {
                    return Err(format!(
                        "{bits}-bit audio of {channels} channels at {rate} Hz"
                    ));
                }
                let mono: Vec<f32> = (body.as_chunks::<2>().0.chunks_exact(channels))
                    .map(|frame| {
                        let sum: f32 = frame.iter().map(|&s| i16::from_le_bytes(s) as f32).sum();
                        sum / (channels as f32 * 32768.0)
                    })
                    .collect();
                return Ok(resample(&mono, rate));
            }
            _ => {}
        }
        at += 8 + size + size % 2;
    }
    Err("no audio in the WAV file".into())
}

/// `samples` at `rate`, at [`RATE`] instead, by linear interpolation.
pub fn resample(samples: &[f32], rate: usize) -> Vec<f32> {
    if rate == RATE || samples.is_empty() {
        return samples.to_vec();
    }
    // Microphones at 48 kHz: the mean of every 3, which filters too.
    if rate.is_multiple_of(RATE) {
        let n = rate / RATE;
        return (samples.chunks_exact(n))
            .map(|c| c.iter().sum::<f32>() / n as f32)
            .collect();
    }
    let count = samples.len() * RATE / rate;
    (0..count)
        .map(|i| {
            let x = i as f64 * rate as f64 / RATE as f64;
            let j = x as usize;
            let f = (x - j as f64) as f32;
            let next = samples[(j + 1).min(samples.len() - 1)];
            samples[j] * (1.0 - f) + next * f
        })
        .collect()
}
