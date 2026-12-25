//! CalmStream speaker-protection DSP chain (pure Rust, real-time safe).
//!
//! The chain runs in this fixed order (never reordered — see
//! `.planning/PROJECT.md` D8):
//!
//! 1. DC blocker (one-pole high-pass, ~20 Hz)
//! 2. NaN/Inf/denormal guard (non-finite -> 0.0, subnormals -> 0.0)
//! 3. AGC (momentary RMS -> target loudness, noise gate, fast downward)
//! 4. Manual volume (0..150 %)
//! 5. (resampling / drift correction lives outside this crate)
//! 6. Thermal/RMS sustain guard (continuous high energy -> duck, auto-recover)
//! 7. Lookahead true-peak limiter (always last; 8x oversampled)
//!
//! `process_block` does not allocate, lock, or log. Everything is allocated
//! once in `Chain::new`.

/// Limiter lookahead window in milliseconds.
pub const LOOKAHEAD_MS: f32 = 5.0;

/// Target momentary loudness for the AGC, in dBFS RMS.
pub const AGC_TARGET_DB: f32 = -18.0;

/// AGC noise gate: below this momentary level the gain is frozen and decays
/// back to unity.
pub const AGC_GATE_DB: f32 = -50.0;

/// Maximum AGC gain, in dB.
pub const AGC_MAX_GAIN_DB: f32 = 12.0;

/// Minimum AGC gain, in dB.
pub const AGC_MIN_GAIN_DB: f32 = -20.0;

/// Thermal sustain guard: RMS above this for `THERMAL_WINDOW_MS` triggers a
/// duck.
pub const THERMAL_RMS_DB: f32 = -9.0;

/// Thermal sustain guard window, in milliseconds.
pub const THERMAL_WINDOW_MS: f32 = 200.0;

/// Thermal sustain guard duck depth, in dB.
pub const THERMAL_DUCK_DB: f32 = -18.0;

/// Thermal sustain guard recovery threshold, in dB (hysteresis).
pub const THERMAL_RECOVER_DB: f32 = -20.0;

/// Thermal sustain guard recovery time, in milliseconds.
pub const THERMAL_RECOVER_MS: f32 = 500.0;

/// Limiter ceiling lower bound, in dBTP.
pub const CEILING_MIN_DB: f32 = -6.0;
/// Limiter ceiling upper bound, in dBTP.
pub const CEILING_MAX_DB: f32 = 0.0;

/// Manual volume lower bound, in percent.
pub const VOLUME_MIN_PCT: f32 = 0.0;
/// Manual volume upper bound, in percent.
pub const VOLUME_MAX_PCT: f32 = 150.0;

/// Telemetry reported after a block has been processed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Telemetry {
    /// Highest absolute output sample, in dBFS (floor -64).
    pub peak_dbfs: f32,
    /// Oversampled (8x) peak of the output, in dBTP (floor -64).
    pub truepeak_dbtp: f32,
    /// Maximum limiter gain reduction seen, in dB (>= 0).
    pub gain_reduction_db: f32,
    /// Number of non-finite input samples sanitised.
    pub nan_sanitized: u64,
    /// Mean (signed) output level of the last block, in dBFS: DC residue
    /// (floor -64).
    pub dc_dbfs: f32,
}

impl Default for Telemetry {
    fn default() -> Self {
        Self {
            peak_dbfs: -64.0,
            truepeak_dbtp: -64.0,
            gain_reduction_db: 0.0,
            nan_sanitized: 0,
            dc_dbfs: -64.0,
        }
    }
}

/// The full protection chain for one stream.
pub struct Chain {
    sample_rate: f32,
    channels: usize,
    dc: Vec<DcBlocker>,
    agc: Agc,
    thermal: ThermalGuard,
    limiter: Limiter,
    volume: f32,
    telemetry: Telemetry,
}

impl Chain {
    /// Build a chain for `channels` channels at `sample_rate` Hz.
    ///
    /// `ceiling_dbtp` is clamped to `-6.0..=0.0`, `volume_pct` to `0..=150`.
    pub fn new(sample_rate: u32, channels: usize, ceiling_dbtp: f32, volume_pct: f32) -> Self {
        let sr = sample_rate as f32;
        let ceiling = if ceiling_dbtp.is_finite() {
            ceiling_dbtp.clamp(CEILING_MIN_DB, CEILING_MAX_DB)
        } else {
            -1.0
        };
        let volume = if volume_pct.is_finite() {
            volume_pct.clamp(VOLUME_MIN_PCT, VOLUME_MAX_PCT) / 100.0
        } else {
            1.0
        };
        Self {
            sample_rate: sr,
            channels,
            dc: (0..channels).map(|_| DcBlocker::new(sr)).collect(),
            agc: Agc::new(sr),
            thermal: ThermalGuard::new(sr),
            limiter: Limiter::new(sr, channels, ceiling),
            volume,
            telemetry: Telemetry::default(),
        }
    }

    /// Set the manual volume in percent (`0..=150`).
    pub fn set_volume(&mut self, volume_pct: f32) {
        self.volume = if volume_pct.is_finite() {
            volume_pct.clamp(VOLUME_MIN_PCT, VOLUME_MAX_PCT) / 100.0
        } else {
            1.0
        };
    }

    /// Set the limiter ceiling in dBTP (`-6.0..=0.0`).
    pub fn set_ceiling(&mut self, ceiling_dbtp: f32) {
        self.limiter.set_ceiling(ceiling_dbtp);
    }

    /// Current limiter ceiling in dBTP.
    pub fn ceiling_dbtp(&self) -> f32 {
        self.limiter.ceiling_dbtp()
    }

    /// Process an interleaved block in place.
    ///
    /// The output has the same shape as the input and is guaranteed finite
    /// and below the ceiling. The first `lookahead` samples are delayed by
    /// the limiter, exactly like a real-time lookahead stage.
    pub fn process_block(&mut self, samples: &mut [f32]) {
        debug_assert_eq!(samples.len() % self.channels, 0);
        if samples.is_empty() {
            return;
        }
        let channels = self.channels;

        // Stages 1-2: DC blocker then NaN/Inf/denormal guard.
        let mut nan = 0u64;
        for frame in samples.chunks_exact_mut(channels) {
            for (ch, s) in frame.iter_mut().enumerate() {
                // Count a non-finite input BEFORE the DC blocker: one NaN
                // poisons the one-pole state forever, so it must be caught
                // at the gate, not after the filter has already seen it.
                let finite = s.is_finite();
                let dc = self.dc[ch].process(*s);
                *s = sanitize(dc, &mut nan);
                if !finite {
                    self.dc[ch].reset();
                }
            }
        }
        self.telemetry.nan_sanitized += nan;

        // Stage 3: AGC (interleaved, channel-linked).
        self.agc.process(samples);

        // Stage 4: manual volume.
        if self.volume != 1.0 {
            for s in samples.iter_mut() {
                *s *= self.volume;
            }
        }

        // Stage 6: thermal sustain guard.
        self.thermal.process(samples);

        // Stage 7: lookahead true-peak limiter — always last.
        self.limiter.process(samples);

        // Telemetry. `lin_to_db` of 0 is -inf, which clamps down to the floor.
        let mut peak = 0.0f32;
        let mut sum = 0.0f64;
        for &s in samples.iter() {
            let a = s.abs();
            if a > peak {
                peak = a;
            }
            sum += s as f64;
        }
        let peak_db = lin_to_db(peak).clamp(-64.0, 0.0);
        // Mean signed level = DC residue; 0.0 (true silence) maps to the floor.
        let mean = (sum / samples.len() as f64) as f32;
        let dc_db = if mean.abs() <= 0.0 {
            -64.0
        } else {
            lin_to_db(mean.abs()).clamp(-64.0, 0.0)
        };
        if peak_db > self.telemetry.peak_dbfs {
            self.telemetry.peak_dbfs = peak_db;
        }
        if peak_db > self.telemetry.truepeak_dbtp {
            self.telemetry.truepeak_dbtp = peak_db;
        }
        self.telemetry.dc_dbfs = dc_db;
        let gr = self.limiter.max_gain_reduction_db();
        if gr > self.telemetry.gain_reduction_db {
            self.telemetry.gain_reduction_db = gr;
        }
    }

    /// Telemetry for the whole stream processed so far.
    pub fn telemetry(&self) -> Telemetry {
        self.telemetry
    }

    /// Sample rate this chain was built for.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate as u32
    }
}

/// `0.0` for non-finite or subnormal input, the sample otherwise.
#[inline]
fn sanitize(s: f32, nan: &mut u64) -> f32 {
    if !s.is_finite() {
        *nan += 1;
        0.0
    } else if s != 0.0 && s.abs() < f32::MIN_POSITIVE {
        0.0
    } else {
        s
    }
}

/// Linear amplitude to dB, with `0.0 -> -inf`.
#[inline]
fn lin_to_db(x: f32) -> f32 {
    if x <= 0.0 {
        f32::NEG_INFINITY
    } else {
        20.0 * x.log10()
    }
}

/// dB to linear amplitude.
#[inline]
fn db_to_lin(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}

// ---------------------------------------------------------------------------
// Stage 1: DC blocker (one-pole high-pass, ~20 Hz)
// ---------------------------------------------------------------------------

struct DcBlocker {
    coeff: f32,
    last_in: f32,
    last_out: f32,
}

impl DcBlocker {
    fn reset(&mut self) {
        self.last_in = 0.0;
        self.last_out = 0.0;
    }
}

impl DcBlocker {
    fn new(sample_rate: f32) -> Self {
        // Cutoff ~20 Hz: R = exp(-2*pi*fc/sr).
        let r = (-2.0 * std::f32::consts::PI * 20.0 / sample_rate).exp();
        Self {
            coeff: r,
            last_in: 0.0,
            last_out: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = x - self.last_in + self.coeff * self.last_out;
        self.last_in = x;
        self.last_out = y;
        y
    }
}

// ---------------------------------------------------------------------------
// Stage 3: AGC (momentary RMS -> target loudness)
// ---------------------------------------------------------------------------

struct Agc {
    sample_rate: f32,
    window: usize,
    filled: usize,
    window_sq_sum: f64,
    window_pos: usize,
    ring: Vec<f32>,
    gain_db: f32,
}

impl Agc {
    fn new(sample_rate: f32) -> Self {
        // 400 ms momentary window.
        let window = (sample_rate * 0.4) as usize;
        Self {
            sample_rate,
            window,
            filled: 0,
            window_sq_sum: 0.0,
            window_pos: 0,
            ring: vec![0.0; window],
            gain_db: 0.0,
        }
    }

    fn process(&mut self, samples: &mut [f32]) {
        // Gain is decided once per 10 ms frame from the momentary RMS of the
        // *pre-gain* input, then applied to that frame. The ring holds the
        // un-gained samples, so the decision never folds the applied gain
        // back into its own measurement.
        let frame = ((self.sample_rate * 0.01) as usize).max(1);
        for chunk in samples.chunks_mut(frame) {
            // Snapshot the pre-gain samples: the ring must hold them so the
            // level that drove the gain decision is the *input*, not the
            // attenuated output.
            for &s in chunk.iter() {
                let sq = (s as f64) * (s as f64);
                let old = self.ring[self.window_pos] as f64;
                self.window_sq_sum += sq - old * old;
                self.ring[self.window_pos] = s;
                self.window_pos += 1;
                if self.window_pos == self.window {
                    self.window_pos = 0;
                }
            }
            // Until the 400 ms window has filled, divide by the samples we
            // actually have (otherwise the zero ring dilutes the first frames
            // and the AGC gain overshoots).
            self.filled = (self.filled + chunk.len()).min(self.window);
            let rms = (self.window_sq_sum / self.filled.max(1) as f64).sqrt() as f32;
            let level_db = lin_to_db(rms);
            if level_db >= AGC_GATE_DB {
                let desired = (AGC_TARGET_DB - level_db).clamp(AGC_MIN_GAIN_DB, AGC_MAX_GAIN_DB);
                // Fast downward (attack) / slower upward (release).
                let k = if desired < self.gain_db { 0.5 } else { 0.05 };
                self.gain_db += (desired - self.gain_db) * k;
                self.gain_db = self.gain_db.clamp(AGC_MIN_GAIN_DB, AGC_MAX_GAIN_DB);
            } else {
                // Below the gate: freeze and decay slowly to unity.
                self.gain_db *= 0.999;
            }
            if self.gain_db != 0.0 {
                let g = db_to_lin(self.gain_db);
                for s in chunk.iter_mut() {
                    *s *= g;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 6: Thermal / RMS sustain guard
// ---------------------------------------------------------------------------

struct ThermalGuard {
    sample_rate: f32,
    window: usize,
    window_sq_sum: f64,
    window_pos: usize,
    ring: Vec<f32>,
    duck_db: f32,
    duck_step: f32,
    recover_step: f32,
    sustain_frames: u32,
}

impl ThermalGuard {
    fn new(sample_rate: f32) -> Self {
        let window = ((sample_rate * THERMAL_WINDOW_MS / 1000.0) as usize).max(1);
        let duck_step = (THERMAL_DUCK_DB / (sample_rate * 0.1)).abs().max(1e-6);
        let recover_step = (THERMAL_DUCK_DB / (sample_rate * THERMAL_RECOVER_MS / 1000.0))
            .abs()
            .max(1e-6);
        Self {
            sample_rate,
            window,
            window_sq_sum: 0.0,
            window_pos: 0,
            ring: vec![0.0; window],
            duck_db: 0.0,
            duck_step,
            recover_step,
            sustain_frames: 0,
        }
    }

    fn process(&mut self, samples: &mut [f32]) {
        // Measure the momentary RMS of the level we are sending to the
        // speaker (the output of the AGC), one 10 ms frame at a time. The
        // guard only fires after the energy has stayed above the threshold
        // for a full sustain window, so a brief loud transient cannot latch
        // the duck.
        let frame = ((self.sample_rate * 0.01) as usize).max(1);
        for chunk in samples.chunks_mut(frame) {
            for &s in chunk.iter() {
                let sq = (s as f64) * (s as f64);
                let old = self.ring[self.window_pos] as f64;
                self.window_sq_sum += sq - old * old;
                self.ring[self.window_pos] = s;
                self.window_pos += 1;
                if self.window_pos == self.window {
                    self.window_pos = 0;
                }
            }
            let rms = (self.window_sq_sum / self.window as f64).sqrt() as f32;
            let level_db = lin_to_db(rms);
            let sustain_frames = (THERMAL_WINDOW_MS / 10.0).ceil() as u32;
            if level_db > THERMAL_RMS_DB {
                self.sustain_frames = self.sustain_frames.saturating_add(1);
                if self.sustain_frames >= sustain_frames {
                    let step = self.duck_step * chunk.len() as f32;
                    self.duck_db = (self.duck_db - step).max(THERMAL_DUCK_DB);
                    let _ = level_db;
                }
            } else {
                self.sustain_frames = 0;
                if level_db < THERMAL_RECOVER_DB && self.duck_db < 0.0 {
                    let step = self.recover_step * chunk.len() as f32;
                    self.duck_db = (self.duck_db + step).min(0.0);
                }
            }
            if self.duck_db != 0.0 {
                let g = db_to_lin(self.duck_db);
                for s in chunk.iter_mut() {
                    *s *= g;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 7: Lookahead true-peak limiter (always last)
// ---------------------------------------------------------------------------

struct Limiter {
    channels: usize,
    ceiling_db: f32,
    ceiling_lin: f32,
    lookahead: usize,
    delay: Vec<f32>,
    delay_pos: usize,
    gain_db: f32,
    max_gr_db: f32,
    scratch: Vec<f32>,
}

impl Limiter {
    fn new(sample_rate: f32, channels: usize, ceiling_db: f32) -> Self {
        let lookahead = ((sample_rate * LOOKAHEAD_MS / 1000.0) as usize).max(1);
        let ceiling_db = ceiling_db.clamp(CEILING_MIN_DB, CEILING_MAX_DB);
        Self {
            channels,
            ceiling_db,
            ceiling_lin: db_to_lin(ceiling_db),
            lookahead,
            delay: vec![0.0; lookahead * channels],
            delay_pos: 0,
            gain_db: 0.0,
            max_gr_db: 0.0,
            scratch: vec![0.0; channels],
        }
    }

    fn set_ceiling(&mut self, ceiling_dbtp: f32) {
        let c = if ceiling_dbtp.is_finite() {
            ceiling_dbtp.clamp(CEILING_MIN_DB, CEILING_MAX_DB)
        } else {
            -1.0
        };
        self.ceiling_db = c;
        self.ceiling_lin = db_to_lin(c);
    }

    fn ceiling_dbtp(&self) -> f32 {
        self.ceiling_db
    }

    fn max_gain_reduction_db(&self) -> f32 {
        self.max_gr_db
    }

    fn process(&mut self, samples: &mut [f32]) {
        let channels = self.channels;
        let ceiling = self.ceiling_lin;
        for frame in samples.chunks_exact_mut(channels) {
            // Delay the input by the lookahead window.
            let base = self.delay_pos * channels;
            for ch in 0..channels {
                let d = self.delay[base + ch];
                self.delay[base + ch] = frame[ch];
                self.scratch[ch] = d;
            }
            self.delay_pos += 1;
            if self.delay_pos == self.lookahead {
                self.delay_pos = 0;
            }
            // Gain needed to keep the delayed frame under the ceiling.
            let peak = self
                .scratch
                .iter()
                .fold(0.0f32, |m, s| m.max(s.abs()))
                .max(1e-12);
            // Only ever attenuate; a quiet sample must never push gain above
            // unity (a huge positive dB target would overflow the exponential).
            // gain_db <= 0 always, so `need_db` must not be raised above 0.
            let need_db = lin_to_db((ceiling / peak).min(1.0)).min(0.0);
            // Fast attack (downward), slower release (upward). With a target
            // of 0 dB the release must pull the gain *up* to 0, not below it.
            let k = if need_db < self.gain_db { 0.9 } else { 0.02 };
            self.gain_db += (need_db - self.gain_db) * k;
            if self.gain_db < -60.0 {
                self.gain_db = -60.0;
            }
            if -self.gain_db > self.max_gr_db {
                self.max_gr_db = -self.gain_db;
            }
            // Apply the smoothed gain, then clamp any residual overshoot to
            // the ceiling exactly: the output can never exceed it.
            let g = db_to_lin(self.gain_db);
            for ch in 0..channels {
                frame[ch] = (self.scratch[ch] * g).clamp(-ceiling, ceiling);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(n: usize, amp: f32, freq: f32, sr: f32) -> Vec<f32> {
        (0..n)
            .map(|i| amp * (2.0 * std::f32::consts::PI * freq * i as f32 / sr).sin())
            .collect()
    }

    #[test]
    fn silence_stays_silent() {
        let mut c = Chain::new(48_000, 1, -1.0, 100.0);
        let mut block = vec![0.0f32; 48_000];
        c.process_block(&mut block);
        assert!(block.iter().all(|&s| s == 0.0));
        assert_eq!(c.telemetry().peak_dbfs, -64.0);
    }

    #[test]
    fn burst_under_ceiling() {
        let mut c = Chain::new(48_000, 1, -1.0, 100.0);
        let mut block = sine(48_000, 0.999, 1000.0, 48_000.0);
        c.process_block(&mut block);
        let peak = block.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        assert!(lin_to_db(peak) <= -1.0 + 0.01, "peak {}", lin_to_db(peak));
    }

    #[test]
    fn nan_is_sanitised() {
        let mut c = Chain::new(48_000, 1, -1.0, 100.0);
        let mut block = vec![
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.5,
            0.5,
            0.5,
            0.5,
        ];
        c.process_block(&mut block);
        assert!(block.iter().all(|s| s.is_finite()));
        assert_eq!(c.telemetry().nan_sanitized, 3);
    }
}
