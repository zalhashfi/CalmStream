//! Resampling to/from the fixed 48 kHz pipeline rate via `rubato`.
//!
//! Capture devices run at 44.1/48/96 kHz; the wire format and Opus are fixed
//! at 48 kHz. `rubato`'s fixed-ratio sinc resampler converts capture to 48 kHz
//! before encode, and the receiver's drift correction uses the same machinery
//! with a small ratio adjustment before the limiter (see ROADMAP M1).
//!
//! All working buffers are preallocated at construction: `process` never
//! allocates, so the resampler can run on the audio thread.

use rubato::{
    Resampler as RubatoResampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};

/// Maximum relative ratio deviation the drift controller may request (±2%).
pub const MAX_DRIFT: f64 = 0.02;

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

/// Fixed-ratio resampler for one direction (interleaved audio), 10 ms chunks.
pub struct Resampler {
    inner: SincFixedIn<f32>,
    channels: usize,
    /// Input frames per chunk (10 ms at `in_rate`).
    chunk_in: usize,
    /// Preallocated planar input (channels × chunk_in).
    planar_in: Vec<Vec<f32>>,
    /// Preallocated planar output (channels × output_frames_max).
    planar_out: Vec<Vec<f32>>,
}

impl Resampler {
    /// Build a resampler converting `in_rate` Hz -> `out_rate` Hz.
    pub fn new(
        in_rate: u32,
        out_rate: u32,
        channels: usize,
    ) -> Result<Self, rubato::ResamplerConstructionError> {
        let chunk_in = (in_rate / 100).max(1) as usize;
        let ratio = out_rate as f64 / in_rate as f64;
        // rubato expects the maximum *relative* ratio (>= 1.0), so ±2 % is 1.02.
        let inner = SincFixedIn::<f32>::new(ratio, 1.0 + MAX_DRIFT, params(), chunk_in, channels)?;
        let cap = inner.output_frames_max();
        Ok(Self {
            inner,
            channels,
            chunk_in,
            planar_in: vec![vec![0.0; chunk_in]; channels],
            planar_out: vec![vec![0.0; cap]; channels],
        })
    }

    /// Build a resampler converting `in_rate` Hz -> 48 kHz.
    pub fn to_48k(
        in_rate: u32,
        channels: usize,
    ) -> Result<Self, rubato::ResamplerConstructionError> {
        Self::new(in_rate, 48_000, channels)
    }

    /// Build a resampler converting 48 kHz -> `out_rate` Hz.
    pub fn from_48k(
        out_rate: u32,
        channels: usize,
    ) -> Result<Self, rubato::ResamplerConstructionError> {
        Self::new(48_000, out_rate, channels)
    }

    /// Input frames per 10 ms chunk.
    pub fn chunk_in(&self) -> usize {
        self.chunk_in
    }

    /// Process one interleaved chunk (`chunk_in` frames) and write the
    /// interleaved result into `dst`. Returns the number of frames written
    /// (may be 0 while the filter warms up).
    ///
    /// If `input` is shorter than a full chunk the tail is zero-padded (used
    /// for the last chunk of a file).
    pub fn process(&mut self, input: &[f32], dst: &mut [f32]) -> usize {
        let ch = self.channels;
        let frames = input.len() / ch;
        if frames == 0 {
            return 0;
        }
        let n = frames.min(self.chunk_in);
        for c in 0..ch {
            let plane = &mut self.planar_in[c];
            for i in 0..n {
                plane[i] = input[i * ch + c];
            }
            plane[n..].fill(0.0);
        }
        let Ok(out) = self
            .inner
            .process_into_buffer(&self.planar_in, &mut self.planar_out, None)
        else {
            return 0;
        };
        let produced = out.1.min(dst.len() / ch);
        for i in 0..produced {
            for c in 0..ch {
                dst[i * ch + c] = self.planar_out[c][i];
            }
        }
        produced
    }

    /// Adjust the conversion ratio relative to the base rate (drift control).
    /// Clamped to [`MAX_DRIFT`].
    pub fn set_relative_ratio(&mut self, rel: f64) {
        let rel = rel.clamp(1.0 - MAX_DRIFT, 1.0 + MAX_DRIFT);
        let _ = self.inner.set_resample_ratio_relative(rel, true);
    }

    /// Maximum output frames produced per chunk.
    pub fn output_frames_max(&self) -> usize {
        self.inner.output_frames_max()
    }
}

/// Drift controller: steers the resampler ratio from the jitter buffer fill
/// level. Slow PI (one update per second), ±0.5 % clamp, 20 ms hysteresis.
#[derive(Debug)]
pub struct DriftControl {
    /// Target fill in frames (10 ms units).
    target: f32,
    /// Relative ratio to apply (1.0 = nominal).
    ratio: f64,
    /// Accumulated time since the last update.
    elapsed: f64,
}

/// Clamp for the drift ratio (±0.5 %).
pub const DRIFT_CLAMP: f64 = 0.005;
/// Hysteresis: ignore fill error smaller than this many frames (20 ms).
pub const DRIFT_HYSTERESIS_FRAMES: f32 = 2.0;
/// Proportional gain per frame of fill error.
pub const DRIFT_KP: f64 = 0.0005;
/// Update period in seconds.
pub const DRIFT_PERIOD_S: f64 = 1.0;

impl DriftControl {
    /// Build a controller targeting `target_frames` of buffer fill.
    pub fn new(target_frames: f32) -> Self {
        Self {
            target: target_frames,
            ratio: 1.0,
            elapsed: 0.0,
        }
    }

    /// Feed the current fill level and elapsed wall time (seconds). Returns
    /// the relative ratio to apply to the resampler.
    pub fn update(&mut self, fill_frames: f32, dt: f64) -> f64 {
        self.elapsed += dt;
        if self.elapsed < DRIFT_PERIOD_S {
            return self.ratio;
        }
        self.elapsed = 0.0;
        let err = fill_frames - self.target;
        if err.abs() < DRIFT_HYSTERESIS_FRAMES {
            // Inside the dead band: hold the current ratio.
            return self.ratio;
        }
        // Buffer above target -> consume faster (ratio > 1).
        self.ratio = (1.0 + DRIFT_KP * err as f64).clamp(1.0 - DRIFT_CLAMP, 1.0 + DRIFT_CLAMP);
        self.ratio
    }

    /// Current ratio.
    pub fn ratio(&self) -> f64 {
        self.ratio
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rate_44k1_to_48k_preserves_signal_energy() {
        let mut r = Resampler::to_48k(44_100, 1).unwrap();
        let input: Vec<f32> = (0..44_100)
            .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 44_100.0).sin() * 0.5)
            .collect();
        let mut dst = vec![0.0f32; 64_000];
        let mut produced = 0;
        for chunk in input.chunks(441) {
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
        let mut r = Resampler::to_48k(48_000, 2).unwrap();
        let input: Vec<f32> = (0..480 * 2)
            .map(|i| (i as f32 / 480.0 * 0.5).sin() * 0.25)
            .collect();
        let mut dst = vec![0.0f32; 4096];
        let n = r.process(&input, &mut dst);
        assert!(n > 0);
    }

    #[test]
    fn drift_control_clamps_and_respects_hysteresis() {
        let mut d = DriftControl::new(5.0);
        // Inside the 20 ms dead band: ratio stays 1.0.
        assert_eq!(d.update(6.0, 1.0), 1.0);
        // Buffer above target by 100 frames: consume faster, clamped at +0.5 %.
        let r = d.update(105.0, 1.0);
        assert!((r - 1.005).abs() < 1e-9, "got {r}");
        // Below target: ratio goes negative side.
        let r = d.update(-100.0, 1.0);
        assert!((r - 0.995).abs() < 1e-9, "got {r}");
    }

    #[test]
    fn drift_control_holds_ratio_until_one_second_elapsed() {
        let mut d = DriftControl::new(5.0);
        assert_eq!(d.update(50.0, 0.2), 1.0);
        assert_eq!(d.update(50.0, 0.2), 1.0);
        assert_eq!(d.update(50.0, 0.2), 1.0);
        assert_eq!(d.update(50.0, 0.2), 1.0);
        // 1.0 s accumulated: now the ratio moves.
        assert!(d.update(50.0, 0.2) > 1.0);
    }

    #[test]
    fn relative_ratio_accepts_small_drift() {
        let mut r = Resampler::from_48k(44_100, 1).unwrap();
        r.set_relative_ratio(1.005);
        let input: Vec<f32> = (0..480).map(|i| (i as f32 * 0.1).sin() * 0.25).collect();
        let mut dst = vec![0.0f32; 4096];
        let n = r.process(&input, &mut dst);
        assert!(n > 0);
    }
}
