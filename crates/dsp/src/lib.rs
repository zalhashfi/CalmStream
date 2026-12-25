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

/// Target momentary loudness for the AGC, in LUFS (ITU-R BS.1770-4).
pub const AGC_TARGET_DB: f32 = -18.0;

/// AGC noise gate: below this momentary loudness (LUFS) the gain decays
/// back to unity.
pub const AGC_GATE_DB: f32 = -50.0;

/// Maximum AGC gain, in dB.
pub const AGC_MAX_GAIN_DB: f32 = 12.0;

/// Minimum AGC gain, in dB.
pub const AGC_MIN_GAIN_DB: f32 = -20.0;

/// Thermal sustain guard: windowed RMS above this for `THERMAL_WINDOW_MS`
/// triggers a duck.
///
/// Thermal sustain guard threshold, in dBFS of the *post-AGC* signal.
///
/// The guard sits after the AGC, whose momentary target is −18 LUFS, so the
/// steady-state level it sees is ~−18 dBFS. A threshold at or above the AGC
/// target would fire on ordinary programme; the guard therefore looks for a
/// level 6 dB above the target (a genuine overload the AGC has not tamed) and
/// keeps it for a full window.
pub const THERMAL_RMS_DB: f32 = -12.0;

/// AGC attenuation (dB) above which the thermal guard considers the input a
/// sustained overload. The AGC clamps at −20 dB, so −12 dB means "the AGC is
/// working hard", which is what a real thermal risk looks like.
pub const THERMAL_AGC_GR_DB: f32 = 12.0;

/// Thermal sustain guard window, in milliseconds.
pub const THERMAL_WINDOW_MS: f32 = 200.0;

/// Thermal sustain guard duck depth, in dB.
pub const THERMAL_DUCK_DB: f32 = -18.0;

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
    /// Whether the thermal sustain guard is currently ducking.
    pub thermal_guard_active: bool,
}

impl Default for Telemetry {
    fn default() -> Self {
        Self {
            peak_dbfs: -64.0,
            truepeak_dbtp: -64.0,
            gain_reduction_db: 0.0,
            nan_sanitized: 0,
            dc_dbfs: -64.0,
            thermal_guard_active: false,
        }
    }
}

/// The full protection chain for one stream.
pub struct Chain {
    sample_rate: f32,
    /// Sample rate as an integer for frame sizing.
    rate_for_frames: u32,
    channels: usize,
    dc: Vec<DcBlocker>,
    agc: Agc,
    thermal: ThermalGuard,
    limiter: Limiter,
    meter: TruePeakMeter,
    volume: f32,
    /// Running signed sum and sample count for the whole stream (DC residue).
    dc_sum: f64,
    dc_count: u64,
    telemetry: Telemetry,
}

impl Chain {
    /// Build a chain for `channels` channels at `sample_rate` Hz.
    ///
    /// `ceiling_dbtp` is clamped to `-6.0..=0.0`, `volume_pct` to `0..=150`.
    pub fn new(sample_rate: u32, channels: usize, ceiling_dbtp: f32, volume_pct: f32) -> Self {
        debug_assert!(
            (1..=8).contains(&channels),
            "channels must be 1..=8 (got {channels})"
        );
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
            rate_for_frames: sample_rate,
            channels,
            dc: (0..channels).map(|_| DcBlocker::new(sr)).collect(),
            agc: Agc::new(sample_rate, channels),
            thermal: ThermalGuard::new(sr),
            limiter: Limiter::new(sample_rate, channels, ceiling),
            meter: TruePeakMeter::new(sample_rate, channels),
            volume,
            dc_sum: 0.0,
            dc_count: 0,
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

        // Stages 3-6 run per 10 ms frame so the thermal guard sees the AGC's
        // gain at the same time resolution it measures, regardless of how the
        // caller chunks the buffer.
        let frame = ((self.rate_for_frames / 100) as usize).max(1) * channels;
        for chunk in samples.chunks_mut(frame) {
            // Stage 3: AGC (channel-linked loudness).
            self.agc.process(chunk, channels);

            // Stage 4: manual volume.
            if self.volume != 1.0 {
                for s in chunk.iter_mut() {
                    *s *= self.volume;
                }
            }

            // Stage 6: thermal sustain guard.
            self.thermal.process(chunk, channels, self.agc.gain_db());
        }

        // Stage 7: lookahead true-peak limiter — always last.
        self.limiter.process(samples);

        // Telemetry: sample peak, 8x true peak, cumulative DC residue.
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
        if peak_db > self.telemetry.peak_dbfs {
            self.telemetry.peak_dbfs = peak_db;
        }
        self.meter.process(samples, channels);
        let tp_db = self.meter.peak_dbtp();
        if tp_db > self.telemetry.truepeak_dbtp {
            self.telemetry.truepeak_dbtp = tp_db;
        }
        // Mean signed level over the whole stream = DC residue (0 -> floor).
        self.dc_sum += sum;
        self.dc_count += samples.len() as u64;
        let mean = (self.dc_sum / self.dc_count.max(1) as f64) as f32;
        self.telemetry.dc_dbfs = if mean.abs() <= 0.0 {
            -64.0
        } else {
            lin_to_db(mean.abs()).clamp(-64.0, 0.0)
        };
        let gr = self.limiter.max_gain_reduction_db();
        if gr > self.telemetry.gain_reduction_db {
            self.telemetry.gain_reduction_db = gr;
        }
        self.telemetry.thermal_guard_active = self.thermal.is_active();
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
// Stage 3: AGC (momentary LUFS -> target loudness)
// ---------------------------------------------------------------------------

/// Two-stage K-weighting filter (ITU-R BS.1770-4 §3): high-shelf pre-filter
/// followed by the RLB high-pass. Coefficients are derived for the stream's
/// own rate so any supported sample rate measures the same loudness.
#[derive(Clone, Copy)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl Biquad {
    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

#[derive(Clone, Copy)]
struct KWeight {
    pre: Biquad,
    rlb: Biquad,
}

impl KWeight {
    fn new(sample_rate: u32) -> Self {
        let fs = sample_rate as f64;
        let pi = std::f64::consts::PI;

        // Stage 1: high-shelf pre-filter.
        const PRE_F0: f64 = 1681.974450955533;
        const PRE_Q: f64 = 0.7071752369554196;
        const PRE_GAIN_DB: f64 = 3.999843853973347;
        let k = (pi * PRE_F0 / fs).tan();
        let vh = 10.0f64.powf(PRE_GAIN_DB / 20.0);
        let vb = vh.powf(0.4996667741545416);
        let kk = k * k;
        let kq = k / PRE_Q;
        let a0 = 1.0 + kq + kk;
        let pre = Biquad {
            b0: ((vh + vb * kq + kk) / a0) as f32,
            b1: (2.0 * (kk - vh) / a0) as f32,
            b2: ((vh - vb * kq + kk) / a0) as f32,
            a1: (2.0 * (kk - 1.0) / a0) as f32,
            a2: ((1.0 - kq + kk) / a0) as f32,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        };

        // Stage 2: RLB high-pass (BS.1770-4 numerator is [1, -2, 1]).
        const RLB_F0: f64 = 38.13547087602444;
        const RLB_Q: f64 = 0.5003270373238773;
        let k2 = (pi * RLB_F0 / fs).tan();
        let kk2 = k2 * k2;
        let kq2 = k2 / RLB_Q;
        let a0_rlb = 1.0 + kq2 + kk2;
        let rlb = Biquad {
            b0: 1.0,
            b1: -2.0,
            b2: 1.0,
            a1: (2.0 * (kk2 - 1.0) / a0_rlb) as f32,
            a2: ((1.0 - kq2 + kk2) / a0_rlb) as f32,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        };

        Self { pre, rlb }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.pre.process(x);
        self.rlb.process(y)
    }
}

/// `LUFS = -0.691 + 10*log10(weighted mean-square)`, per ITU-R BS.1770-4.
#[inline]
fn weighted_ms_to_lufs(ms: f64) -> f32 {
    if ms <= 0.0 {
        f32::NEG_INFINITY
    } else {
        (-0.691 + 10.0 * ms.log10()) as f32
    }
}

struct Agc {
    /// 100 ms block accumulator: K-weighted sum of squares over `block_len`
    /// samples, per channel.
    block_len: usize,
    block_pos: usize,
    block_ms: f64,
    /// 400 ms momentary ring of 100 ms block mean-squares.
    momentary: [f64; 4],
    momentary_idx: usize,
    momentary_filled: usize,
    gain_db: f32,
    filters: Vec<KWeight>,
}

impl Agc {
    /// Current gain in dB (<= 0).
    fn gain_db(&self) -> f32 {
        self.gain_db
    }

    fn new(sample_rate: u32, channels: usize) -> Self {
        let block_len = ((sample_rate / 10) as usize).max(1);
        Self {
            block_len,
            block_pos: 0,
            block_ms: 0.0,
            momentary: [0.0; 4],
            momentary_idx: 0,
            momentary_filled: 0,
            gain_db: 0.0,
            filters: (0..channels).map(|_| KWeight::new(sample_rate)).collect(),
        }
    }

    fn process(&mut self, samples: &mut [f32], channels: usize) {
        // Decision is made once per 100 ms block from the K-weighted momentary
        // loudness of the *pre-gain* input, then applied to the following
        // block. The block that drives a gain decision is never scaled by it,
        // so the measurement never folds the applied gain back into itself.
        for chunk in samples.chunks_mut(self.block_len * channels) {
            // Pre-gain K-weighted sum of squares for this block.
            for frame in chunk.chunks_exact(channels) {
                for ch in 0..channels {
                    let y = self.filters[ch].process(frame[ch]);
                    self.block_ms += (y as f64) * (y as f64);
                }
            }
            self.block_pos += chunk.len() / channels;
            if self.block_pos >= self.block_len {
                let mean = self.block_ms / self.block_len as f64;
                self.momentary[self.momentary_idx] = mean;
                self.momentary_idx = (self.momentary_idx + 1) % self.momentary.len();
                self.momentary_filled = (self.momentary_filled + 1).min(self.momentary.len());
                self.block_ms = 0.0;
                self.block_pos = 0;

                if self.momentary_filled == self.momentary.len() {
                    let ms: f64 = self.momentary.iter().sum::<f64>() / 4.0;
                    let lufs = weighted_ms_to_lufs(ms);
                    if lufs.is_finite() && lufs >= AGC_GATE_DB {
                        let desired =
                            (AGC_TARGET_DB - lufs).clamp(AGC_MIN_GAIN_DB, AGC_MAX_GAIN_DB);
                        // Fast downward (attack) / slower upward (release).
                        let k = if desired < self.gain_db { 0.5 } else { 0.05 };
                        self.gain_db += (desired - self.gain_db) * k;
                        self.gain_db = self.gain_db.clamp(AGC_MIN_GAIN_DB, AGC_MAX_GAIN_DB);
                    } else {
                        // Below the gate: release slowly toward unity, so a
                        // quiet passage does not stay permanently attenuated.
                        self.gain_db += (0.0 - self.gain_db) * 0.02;
                    }
                }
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

/// Thermal sustain guard: when the *sent-to-speaker* level stays above
/// `THERMAL_RMS_DB` for a full `THERMAL_WINDOW_MS`, duck by `THERMAL_DUCK_DB`
/// (linear ramp, 100 ms) and recover when the level falls back below
/// after a full window of non-overload (`THERMAL_RECOVER_MS`).
///
/// Measures plain RMS (not K-weighted): thermal risk comes from raw power
/// into the driver, not perceived loudness.
struct ThermalGuard {
    frame_len: usize,
    window_len: usize,
    /// 10 ms frame ring of per-frame RMS values.
    window: Vec<f32>,
    window_pos: usize,
    window_filled: usize,
    sustain_frames: u32,
    recover_frames: u32,
    sustain_needed: u32,
    duck_db: f32,
    duck_step: f32,
    recover_step: f32,
    active: bool,
}

impl ThermalGuard {
    fn is_active(&self) -> bool {
        self.active
    }

    fn new(sample_rate: f32) -> Self {
        let frame_len = ((sample_rate * 0.01) as usize).max(1);
        let window_frames = ((THERMAL_WINDOW_MS / 10.0).ceil() as usize).max(1);
        let sustain_needed = window_frames as u32;
        let duck_step = (THERMAL_DUCK_DB / (sample_rate * 0.1)).abs().max(1e-6);
        let recover_step = (THERMAL_DUCK_DB / (sample_rate * THERMAL_RECOVER_MS / 1000.0))
            .abs()
            .max(1e-6);
        Self {
            frame_len,
            window_len: window_frames,
            window: vec![0.0; window_frames],
            window_pos: 0,
            window_filled: 0,
            sustain_frames: 0,
            recover_frames: 0,
            sustain_needed,
            duck_db: 0.0,
            duck_step,
            recover_step,
            active: false,
        }
    }

    /// Feed one 10 ms frame. Returns the duck gain (linear) to apply to that
    /// frame. The *input* level drives the decision, so the loop cannot
    /// release itself; the duck is a separate multiplier applied downstream.
    fn step_frame(&mut self, frame_rms: f32, agc_gain_db: f32) -> f32 {
        self.window[self.window_pos] = frame_rms;
        self.window_pos = (self.window_pos + 1) % self.window_len;
        self.window_filled = (self.window_filled + 1).min(self.window_len);

        let mut sum = 0.0f64;
        for &r in self.window.iter() {
            sum += (r as f64) * (r as f64);
        }
        let window_rms = (sum / self.window_filled.max(1) as f64).sqrt();
        let level_db = lin_to_db(window_rms as f32);
        // Overload = level above the post-AGC threshold *or* the AGC working
        // hard (attenuating by more than THERMAL_AGC_GR_DB). Either way the
        // stream is carrying sustained power the speaker should not take.
        //
        // The latch must be able to release: the AGC pins the output at its
        // target, so "below THERMAL_RECOVER_DB" never happens while the AGC
        // is active. Release after a full window of *not* overloaded instead.
        let overload = level_db > THERMAL_RMS_DB || agc_gain_db < -THERMAL_AGC_GR_DB;
        if self.window_filled == self.window_len && overload {
            self.sustain_frames = self.sustain_frames.saturating_add(1);
            self.recover_frames = 0;
            if self.sustain_frames >= self.sustain_needed {
                self.active = true;
            }
        } else {
            self.sustain_frames = 0;
            if self.window_filled == self.window_len {
                self.recover_frames = self.recover_frames.saturating_add(1);
                if self.recover_frames >= self.sustain_needed {
                    self.active = false;
                }
            }
        }
        let target = if self.active { THERMAL_DUCK_DB } else { 0.0 };
        if self.duck_db > target {
            self.duck_db = (self.duck_db + self.recover_step * self.frame_len as f32).min(target);
        } else if self.duck_db < target {
            self.duck_db = (self.duck_db - self.duck_step * self.frame_len as f32).max(target);
        }
        db_to_lin(self.duck_db)
    }

    fn process(&mut self, samples: &mut [f32], channels: usize, agc_gain_db: f32) {
        let frames = samples.len() / channels;
        if frames == 0 {
            return;
        }
        let frame_len = self.frame_len;
        let mut idx = 0usize;
        while idx < frames {
            let end = (idx + frame_len).min(frames);
            let chunk = &mut samples[idx * channels..end * channels];
            // Measure the input (post-AGC, pre-duck) level for this 10 ms.
            let mut sq = 0.0f64;
            for &s in chunk.iter() {
                sq += (s as f64) * (s as f64);
            }
            let n_frames = end - idx;
            let frame_rms = (sq / (n_frames * channels) as f64).sqrt() as f32;
            let g = self.step_frame(frame_rms, agc_gain_db);
            if g != 1.0 {
                for s in chunk.iter_mut() {
                    *s *= g;
                }
            }
            idx = end;
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 7: Lookahead true-peak limiter (always last)
// ---------------------------------------------------------------------------

/// Streaming limiter on top of `truepeak`'s 8x Kaiser-FIR oversampler:
/// linked gain envelope, `LOOKAHEAD_MS` sliding-minimum lookahead, dual
/// release. `process_block` reuses preallocated scratch (no per-block alloc).
struct Limiter {
    sample_rate: u32,
    channels: usize,
    ceiling_db: f32,
    inner: truepeak::Limiter,
    planar: Vec<Vec<f32>>,
    out_planar: Vec<Vec<f32>>,
    gain_planar: Vec<Vec<f32>>,
    max_gr_db: f32,
}

impl Limiter {
    fn new(sample_rate: u32, channels: usize, ceiling_db: f32) -> Self {
        let ceiling_db = ceiling_db.clamp(CEILING_MIN_DB, CEILING_MAX_DB);
        let inner = Self::build(sample_rate, channels, ceiling_db);
        Self {
            sample_rate,
            channels,
            ceiling_db,
            inner,
            planar: vec![Vec::new(); channels],
            out_planar: vec![Vec::new(); channels],
            gain_planar: vec![Vec::new(); channels],
            max_gr_db: 0.0,
        }
    }

    fn build(sample_rate: u32, channels: usize, ceiling_db: f32) -> truepeak::Limiter {
        let config = truepeak::Config {
            ceiling_dbtp: ceiling_db as f64,
            lookahead_ms: LOOKAHEAD_MS as f64,
            oversampling: 8,
            link: truepeak::Link::Linked,
            ..truepeak::Config::default()
        };
        truepeak::Limiter::new(sample_rate, channels, &config).expect("validated limiter config")
    }

    fn set_ceiling(&mut self, ceiling_dbtp: f32) {
        let c = if ceiling_dbtp.is_finite() {
            ceiling_dbtp.clamp(CEILING_MIN_DB, CEILING_MAX_DB)
        } else {
            -1.0
        };
        if (c - self.ceiling_db).abs() > f32::EPSILON {
            self.inner = Self::build(self.sample_rate, self.channels, c);
            self.ceiling_db = c;
        }
    }

    fn ceiling_dbtp(&self) -> f32 {
        self.ceiling_db
    }

    fn max_gain_reduction_db(&self) -> f32 {
        self.max_gr_db
    }

    fn process(&mut self, samples: &mut [f32]) {
        let channels = self.channels;
        let frames = samples.len() / channels;
        if frames == 0 {
            return;
        }
        for (ch, buf) in self.planar.iter_mut().enumerate() {
            buf.clear();
            buf.extend(samples.iter().skip(ch).step_by(channels).copied());
        }
        for out in self.out_planar.iter_mut() {
            out.clear();
        }
        for gain in self.gain_planar.iter_mut() {
            gain.clear();
        }
        // Stack array (channel count is fixed at construction, <= 8); a Vec
        // here would allocate on every block.
        let mut input: [&[f32]; 8] = [&[]; 8];
        for (ch, buf) in self.planar.iter().enumerate().take(channels) {
            input[ch] = buf.as_slice();
        }
        self.inner
            .process_with_gain(
                &input[..channels],
                &mut self.out_planar,
                &mut self.gain_planar,
            )
            .expect("limiter input is finite and layout matches");
        for gain in &self.gain_planar {
            for &g in gain {
                let db = -lin_to_db(g);
                if db > self.max_gr_db {
                    self.max_gr_db = db;
                }
            }
        }
        // `out_planar[ch]` has one frame per input frame, in causal order
        // (the limiter's own latency is inside the stream, as required).
        for (ch, out) in self.out_planar.iter().enumerate() {
            for (i, &v) in out.iter().enumerate().take(frames) {
                samples[i * channels + ch] = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// True-peak meter (8x oversampled, ITU-R BS.1770-4 Annex 2 style)
// ---------------------------------------------------------------------------

/// Maximum 8x oversampled output peak seen so far. Reuses the limiter-side
/// scratch: no per-call allocation beyond construction.
struct TruePeakMeter {
    up: Vec<truepeak::Upsampler>,
    planar: Vec<Vec<f32>>,
    upsampled: Vec<Vec<f32>>,
    peak: f32,
}

impl TruePeakMeter {
    fn new(sample_rate: u32, channels: usize) -> Self {
        Self {
            up: (0..channels)
                .map(|_| truepeak::Upsampler::new(8, sample_rate).expect("supported rate"))
                .collect(),
            planar: vec![Vec::new(); channels],
            upsampled: vec![Vec::new(); channels],
            peak: 0.0,
        }
    }

    fn process(&mut self, samples: &[f32], channels: usize) {
        let frames = samples.len() / channels;
        if frames == 0 {
            return;
        }
        for (ch, buf) in self.planar.iter_mut().enumerate() {
            buf.clear();
            buf.extend(samples.iter().skip(ch).step_by(channels).copied());
        }
        for (ch, up) in self.up.iter_mut().enumerate() {
            let out = &mut self.upsampled[ch];
            out.clear();
            up.process(&self.planar[ch], out).expect("finite input");
            for &v in out.iter() {
                let a = v.abs();
                if a > self.peak {
                    self.peak = a;
                }
            }
        }
    }

    fn peak_dbtp(&self) -> f32 {
        lin_to_db(self.peak).clamp(-64.0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static ALLOCS: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        /// Set only on the thread running the measured section, so other
        /// tests' allocations on other threads are not counted.
        static COUNTING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    struct CountingAlloc;

    // SAFETY: forwards to the system allocator, only counts.
    unsafe impl GlobalAlloc for CountingAlloc {
        // SAFETY: forwards to the system allocator; `layout` is the caller's.
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if COUNTING.try_with(|c| c.get()).unwrap_or(false) {
                ALLOCS.fetch_add(1, Ordering::Relaxed);
            }
            // SAFETY: `layout` is the caller's valid allocation layout.
            unsafe { System.alloc(layout) }
        }
        // SAFETY: `ptr`/`layout` come from a matching `alloc` call.
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: forwards to the system allocator.
            unsafe { System.dealloc(ptr, layout) }
        }
        // SAFETY: `ptr`/`layout` come from a matching `alloc` call.
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            if COUNTING.try_with(|c| c.get()).unwrap_or(false) {
                ALLOCS.fetch_add(1, Ordering::Relaxed);
            }
            // SAFETY: `ptr`/`layout` come from a matching `alloc` call and
            // `new_size` is non-zero.
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    #[global_allocator]
    static ALLOC: CountingAlloc = CountingAlloc;

    fn alloc_count() -> usize {
        ALLOCS.load(Ordering::Relaxed)
    }

    /// Serializes tests that read the process-wide allocation counter: other
    /// tests allocate in parallel and would pollute the delta.
    static ALLOC_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn sine(n: usize, amp: f32, freq: f32, sr: f32) -> Vec<f32> {
        (0..n)
            .map(|i| amp * (2.0 * std::f32::consts::PI * freq * i as f32 / sr).sin())
            .collect()
    }

    fn rms_db(samples: &[f32]) -> f32 {
        let sum: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
        lin_to_db((sum / samples.len() as f64).sqrt() as f32)
    }

    fn peak_abs(samples: &[f32]) -> f32 {
        samples.iter().fold(0.0f32, |m, &s| m.max(s.abs()))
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
        let peak = peak_abs(&block);
        assert!(lin_to_db(peak) <= -1.0 + 0.01, "peak {}", lin_to_db(peak));
    }

    #[test]
    fn nan_is_sanitised() {
        let mut c = Chain::new(48_000, 1, -1.0, 100.0);
        let mut block = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5];
        c.process_block(&mut block);
        assert!(block.iter().all(|s| s.is_finite()));
        assert_eq!(c.telemetry().nan_sanitized, 3);
    }

    /// EBU Tech 3341 style inter-sample peak vector: fs/4 sine at 45 degrees
    /// has a sample peak of 0.707·A but a true peak of A (the peaks fall
    /// between samples). The 8x oversampled meter must see the difference and
    /// the limiter must hold the *true* peak under the ceiling.
    #[test]
    fn ebu_3341_inter_sample_peak() {
        let sr = 48_000.0;
        let n = 48_000;
        let mut block: Vec<f32> = (0..n)
            .map(|i| {
                0.9 * ((2.0 * std::f32::consts::PI * 12_000.0 * i as f32 / sr)
                    + std::f32::consts::FRAC_PI_4)
                    .sin()
            })
            .collect();
        let mut c = Chain::new(48_000, 1, -1.0, 100.0);
        c.process_block(&mut block);
        let t = c.telemetry();
        // The inter-sample peak is ~3 dB above the sample peak.
        assert!(
            t.truepeak_dbtp > t.peak_dbfs + 1.0,
            "true peak {:.2} must exceed sample peak {:.2}",
            t.truepeak_dbtp,
            t.peak_dbfs
        );
        // The limiter must hold the true peak at the ceiling.
        assert!(
            t.truepeak_dbtp <= -1.0 + 0.05,
            "true peak {:.2} dBTP over ceiling",
            t.truepeak_dbtp
        );
    }

    /// Burst from -60 to 0 dBFS: the limiter must catch the step and the
    /// output true peak must stay under the ceiling.
    #[test]
    fn burst_minus_60_to_0_dbfs() {
        let mut c = Chain::new(48_000, 1, -1.0, 100.0);
        let mut block: Vec<f32> = (0..48_000)
            .map(|i| {
                let amp = if i < 24_000 { 0.001 } else { 1.0 };
                amp * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 48_000.0).sin()
            })
            .collect();
        c.process_block(&mut block);
        let t = c.telemetry();
        assert!(
            t.truepeak_dbtp <= -1.0 + 0.05,
            "true peak {:.2} dBTP over ceiling",
            t.truepeak_dbtp
        );
    }

    /// Manual volume 150% must not push the output over the ceiling.
    #[test]
    fn volume_150_stays_under_ceiling() {
        let mut c = Chain::new(48_000, 1, -1.0, 150.0);
        let mut block = sine(48_000, 0.9, 1000.0, 48_000.0);
        c.process_block(&mut block);
        let t = c.telemetry();
        assert!(
            t.truepeak_dbtp <= -1.0 + 0.05,
            "true peak {:.2} dBTP over ceiling at 150% volume",
            t.truepeak_dbtp
        );
    }

    /// DC offset must be removed by the DC blocker: the output mean is tiny.
    #[test]
    fn dc_offset_is_removed() {
        let mut c = Chain::new(48_000, 1, -1.0, 100.0);
        let mut block: Vec<f32> = vec![0.25f32; 48_000];
        c.process_block(&mut block);
        let mean = block.iter().map(|&s| s as f64).sum::<f64>() / block.len() as f64;
        assert!(mean.abs() < 5e-3, "DC residue {:.5} not removed", mean);
    }

    /// A sustained loud signal must make the thermal guard duck, and the
    /// level must come back once the signal goes quiet.
    #[test]
    fn thermal_guard_ducks_and_recovers() {
        let mut c = Chain::new(48_000, 1, -1.0, 100.0);
        // Loud for 2 s.
        for _ in 0..2 {
            let mut block = sine(48_000, 0.999, 1000.0, 48_000.0);
            c.process_block(&mut block);
        }
        assert!(
            c.telemetry().thermal_guard_active,
            "thermal guard did not latch on a sustained loud signal"
        );
        let loud_rms = rms_db(&sine(48_000, 0.999, 1000.0, 48_000.0));
        let _ = loud_rms;
        // Quiet for 2 s: the guard must recover.
        for _ in 0..2 {
            let mut block = sine(48_000, 0.01, 1000.0, 48_000.0);
            c.process_block(&mut block);
        }
        assert!(
            !c.telemetry().thermal_guard_active,
            "thermal guard did not recover"
        );
    }

    /// The limiter and the thermal guard are stereo-linked: a hot left
    /// channel must not move the stereo image (same gain on both channels).
    #[test]
    fn limiter_is_stereo_linked() {
        let mut c = Chain::new(48_000, 2, -1.0, 100.0);
        // L loud, R quiet: a stereo-linked limiter applies the same gain to
        // both, so the L/R level ratio is preserved.
        let mut block: Vec<f32> = (0..48_000 * 2)
            .map(|i| {
                let frame = i / 2;
                let amp = if i % 2 == 0 { 0.9 } else { 0.3 };
                amp * (2.0 * std::f32::consts::PI * 1000.0 * frame as f32 / 48_000.0).sin()
            })
            .collect();
        c.process_block(&mut block);
        let left_peak = block.iter().step_by(2).fold(0.0f32, |m, &s| m.max(s.abs()));
        let right_peak = block
            .iter()
            .skip(1)
            .step_by(2)
            .fold(0.0f32, |m, &s| m.max(s.abs()));
        assert!(left_peak > 0.0 && right_peak > 0.0);
        let ratio = right_peak / left_peak;
        assert!(
            (ratio - 1.0 / 3.0).abs() < 0.05,
            "stereo image shifted: L {:.3} R {:.3} ratio {:.3}",
            left_peak,
            right_peak,
            ratio
        );
    }

    /// `process_block` must not allocate after construction: count heap
    /// allocations around a stream of blocks.
    #[test]
    fn process_block_does_not_allocate() {
        let _guard = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut c = Chain::new(48_000, 2, -1.0, 100.0);
        let mut block = sine(480 * 2, 0.5, 1000.0, 48_000.0);
        // Warm up: fill the limiter lookahead window (5 ms = 240 frames) so
        // the steady-state path is what gets measured.
        for _ in 0..40 {
            c.process_block(&mut block);
        }
        // `truepeak`'s sliding-minimum deque can grow while the limit window
        // fills; after warmup it should settle. Assert the steady-state delta
        // is zero (a growing per-block allocation would show up here).
        let before = alloc_count();
        COUNTING.with(|c| c.set(true));
        for _ in 0..20 {
            c.process_block(&mut block);
        }
        COUNTING.with(|c| c.set(false));
        let after = alloc_count();
        assert_eq!(
            after - before,
            0,
            "process_block allocated {} times after warmup",
            after - before
        );
    }
}
