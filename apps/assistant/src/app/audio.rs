//! The microphone, through cpal: what it hears while a button is held.

use cpal::traits::{DeviceTrait as _, HostTrait as _, StreamTrait as _};
use std::sync::{Arc, Mutex};

/// The most it keeps: what Whisper hears.
const SECONDS: usize = 10;

pub struct Recording {
    _stream: cpal::Stream,
    samples: Arc<Mutex<Vec<f32>>>,
    rate: usize,
}

impl Recording {
    /// Starts recording from the default input.
    pub fn start() -> Result<Self, String> {
        let device = (cpal::default_host().default_input_device()).ok_or("no microphone")?;
        let config = device.default_input_config().map_err(|e| e.to_string())?;
        let rate = config.sample_rate() as usize;
        let channels = config.channels() as usize;
        let samples = Arc::new(Mutex::new(Vec::with_capacity(rate * SECONDS)));
        let most = rate * SECONDS;
        let error = |e| log::error!("Recording: {e}");
        let stream = {
            let samples = samples.clone();
            // Frames mixed to mono, as floats.
            let push = move |frames: &mut dyn Iterator<Item = f32>| {
                let mut samples = samples.lock().unwrap();
                let room = most.saturating_sub(samples.len());
                samples.extend(frames.take(room));
            };
            let config = config.config();
            match device
                .default_input_config()
                .map_err(|e| e.to_string())?
                .sample_format()
            {
                cpal::SampleFormat::F32 => device.build_input_stream(
                    config,
                    move |data: &[f32], _: &_| {
                        push(
                            &mut data
                                .chunks(channels)
                                .map(|f| f.iter().sum::<f32>() / channels as f32),
                        )
                    },
                    error,
                    None,
                ),
                cpal::SampleFormat::I16 => device.build_input_stream(
                    config,
                    move |data: &[i16], _: &_| {
                        push(&mut data.chunks(channels).map(|f| {
                            f.iter().map(|&s| s as f32).sum::<f32>() / (channels as f32 * 32768.0)
                        }))
                    },
                    error,
                    None,
                ),
                format => return Err(format!("samples of {format}")),
            }
            .map_err(|e| e.to_string())?
        };
        stream.play().map_err(|e| e.to_string())?;
        Ok(Self {
            _stream: stream,
            samples,
            rate,
        })
    }

    /// Seconds heard so far.
    pub fn seconds(&self) -> f32 {
        self.samples.lock().unwrap().len() as f32 / self.rate as f32
    }

    /// What it heard so far, at 16 kHz.
    pub fn heard(&self) -> Vec<f32> {
        let samples = self.samples.lock().unwrap().clone();
        crate::wav::resample(&samples, self.rate)
    }

    /// Stops, with what it heard at 16 kHz.
    pub fn stop(self) -> Vec<f32> {
        let samples = std::mem::take(&mut *self.samples.lock().unwrap());
        crate::wav::resample(&samples, self.rate)
    }
}
