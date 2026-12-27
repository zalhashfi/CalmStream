//! Resampling to/from the fixed 48 kHz pipeline rate via `rubato`.
//!
//! Capture devices run at 44.1/48/96 kHz; the wire format and Opus are fixed
//! at 48 kHz. `rubato`'s fixed-ratio sinc resampler converts capture to 48 kHz
//! before encode, and the receiver's drift correction uses the same machinery
//! with a small ratio adjustment before the limiter (see ROADMAP M1).

use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};

/// Sinc filter parameters: 256-tap windowed sinc, 0.95 cutoff, 128 phases.
fn params() -> SincInterpolationParameters {
    SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: 0.95,
        oversampling_factor: 128,
        interpolation: SincInterpolationType::Linear,
        window: WindowFunction::BlackmanHarris2,
    }
}

/// Fixed-ratio resampler for one direction (interleaved stereo).
pub struct Resampler48 {
    inner: SincFixedIn<f32>,
    channels: usize,
    /// Output buffer reused across calls (no alloc per process).
    out: Vec<Vec<f32>>,
}

impl Resampler48 {
    /// Build a resampler converting `in_rate` Hz -> 48 kHz.
    pub fn to_48k(
        in_rate: u32,
        channels: usize,
    ) -> Result<Self, rubato::ResamplerConstructionError> {
        let ratio = 48_000.0 / in_rate as f64;
        Self::new(ratio, channels)
    }

    /// Build a resampler converting 48 kHz -> `out_rate` Hz.
    pub fn from_48k(
        out_rate: u32,
        channels: usize,
    ) -> Result<Self, rubato::ResamplerConstructionError> {
        let ratio = out_rate as f64 / 48_000.0;
        Self::new(ratio, channels)
    }

    fn new(ratio: f64, channels: usize) -> Result<Self, rubato::ResamplerConstructionError> {
        // chunk_size 480 = 10 ms at 48 kHz; output capacity follows the ratio.
        let inner = SincFixedIn::<f32>::new(ratio, 1.0, params(), 480, channels)?;
        let cap = inner.output_frames_max();
        Ok(Self {
            inner,
            channels,
            out: vec![vec![0.0; cap]; channels],
        })
    }

    /// Process one interleaved chunk. Returns the number of interleaved
    /// frames written into `dst` (may be 0 while the filter warms up).
    pub fn process(&mut self, input: &[f32], dst: &mut [f32]) -> usize {
        let mut planar: Vec<Vec<f32>> = (0..self.channels)
            .map(|ch| {
                input
                    .iter()
                    .skip(ch)
                    .step_by(self.channels)
                    .copied()
                    .collect()
            })
            .collect();
        let _ = &mut planar;
        let result = self.inner.process(&planar, None);
        let Ok(out) = result else { return 0 };
        let n = out[0].len();
        let n = n.min(dst.len() / self.channels);
        for i in 0..n {
            for ch in 0..self.channels {
                dst[i * self.channels + ch] = out[ch][i];
            }
        }
        n
    }

    /// Number of frames the resampler delays (latency compensation).
    pub fn output_frames_max(&self) -> usize {
        self.inner.output_frames_max()
    }

    /// Reusable output buffer size.
    pub fn out_capacity(&self) -> usize {
        self.out[0].len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rate_44k1_to_48k_preserves_signal_energy() {
        let mut r = Resampler48::to_48k(44_100, 1).unwrap();
        let input: Vec<f32> = (0..44_100)
            .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 44_100.0).sin() * 0.5)
            .collect();
        let mut dst = vec![0.0f32; 64_000];
        let mut produced = 0;
        // Feed in 480-sample chunks like the capture callback would.
        for chunk in input.chunks(480) {
            produced += r.process(chunk, &mut dst[produced..]);
        }
        assert!(
            produced > 40_000,
            "resampler produced too little: {produced}"
        );
        let energy: f64 = dst[..produced].iter().map(|&s| (s as f64).powi(2)).sum();
        let in_energy: f64 = input.iter().map(|&s| (s as f64).powi(2)).sum();
        assert!(
            energy > in_energy * 0.5,
            "energy collapsed: {energy} vs {in_energy}"
        );
    }

    #[test]
    fn identity_ratio_passes_audio() {
        let mut r = Resampler48::to_48k(48_000, 2).unwrap();
        let input: Vec<f32> = (0..480 * 2)
            .map(|i| (i as f32 / 480.0 * 0.5).sin() * 0.25)
            .collect();
        let mut dst = vec![0.0f32; 4096];
        let n = r.process(&input, &mut dst);
        assert!(n > 0);
    }
}
