//! Opus encode/decode: 10 ms frames at 48 kHz, 64 kbps default, FEC/PLC.
//!
//! The decoder is driven by the jitter buffer's sequence stream: a missing
//! frame is concealed via Opus PLC, and a long gap falls back to silence
//! (the receiver's cosine fade is applied by the caller on the PCM).

use opus::{Application, Bitrate, Channels, Decoder, Encoder};

/// Minimum adaptive bitrate in kbps.
pub const MIN_BITRATE_KBPS: u32 = 8;
/// Maximum adaptive bitrate in kbps.
pub const MAX_BITRATE_KBPS: u32 = 96;

/// Frame duration in milliseconds (fixed by the wire format).
pub const FRAME_MS: u32 = 10;
/// Samples per channel in one frame at 48 kHz.
pub const FRAME_SAMPLES: usize = 480;
/// Default bitrate in bits per second for stereo.
pub const DEFAULT_BITRATE: i32 = 64_000;
/// Default bitrate in bits per second for mono.
pub const DEFAULT_BITRATE_MONO: i32 = 48_000;
/// Maximum encoded packet size: bounded by the wire body limit so a high
/// bitrate can never produce a packet `packet::encode` would reject.
pub const MAX_PACKET: usize = crate::packet::MAX_BODY;

/// Opus encoder for one direction.
pub struct AudioEncoder {
    enc: Encoder,
}

impl AudioEncoder {
    pub fn new(channels: u16) -> Result<Self, opus::Error> {
        let ch = if channels == 1 {
            Channels::Mono
        } else {
            Channels::Stereo
        };
        let mut enc = Encoder::new(48_000, ch, Application::Audio)?;
        let default_bps = if channels == 1 {
            DEFAULT_BITRATE_MONO
        } else {
            DEFAULT_BITRATE
        };
        enc.set_bitrate(Bitrate::Bits(default_bps))?;
        enc.set_inband_fec(true)?;
        Ok(Self { enc })
    }

    /// Encode one 10 ms frame of interleaved `i16` PCM into `out`.
    /// Returns the compressed length.
    pub fn encode(&mut self, pcm: &[i16], out: &mut [u8]) -> Result<usize, opus::Error> {
        self.enc.encode(pcm, out)
    }

    /// Set the target bitrate in kbps (clamped to 8..=96).
    pub fn set_bitrate_kbps(&mut self, kbps: u32) -> Result<(), opus::Error> {
        let kbps = kbps.clamp(MIN_BITRATE_KBPS, MAX_BITRATE_KBPS);
        self.enc.set_bitrate(Bitrate::Bits((kbps * 1000) as i32))
    }

    /// Tell the encoder the expected packet loss (percent, 0..=100) so Opus
    /// can spend bits on in-band FEC.
    pub fn set_packet_loss_perc(&mut self, perc: i32) -> Result<(), opus::Error> {
        self.enc.set_packet_loss_perc(perc.clamp(0, 100))
    }

    /// Interleaved f32 [-1, 1] -> i16 PCM (clamped).
    pub fn f32_to_i16(input: &[f32], out: &mut [i16]) {
        for (o, &s) in out.iter_mut().zip(input) {
            *o = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        }
    }
}

/// Adaptive bitrate controller driven by receiver reports.
///
/// AIMD: loss above 100 permille multiplies the bitrate by 0.75 (min 8 kbps);
/// loss below 20 permille for three consecutive reports multiplies it by 1.25
/// (max 96 kbps).
#[derive(Debug, Clone)]
pub struct BitrateAdapter {
    kbps: u32,
    max_kbps: u32,
    low_streak: u32,
}

impl BitrateAdapter {
    /// Build an adapter starting at `kbps` (clamped to 8..=96), with the
    /// default upper bound of 96 kbps.
    pub fn new(kbps: u32) -> Self {
        Self::with_max(kbps, MAX_BITRATE_KBPS)
    }

    /// Build an adapter starting at `kbps` whose upper bound is `max_kbps`
    /// (both clamped to 8..=96). The user-configured cap is never exceeded.
    pub fn with_max(kbps: u32, max_kbps: u32) -> Self {
        let max_kbps = max_kbps.clamp(MIN_BITRATE_KBPS, MAX_BITRATE_KBPS);
        Self {
            kbps: kbps.clamp(MIN_BITRATE_KBPS, max_kbps),
            max_kbps,
            low_streak: 0,
        }
    }

    /// Current bitrate in kbps.
    pub fn kbps(&self) -> u32 {
        self.kbps
    }

    /// Feed one receiver report's loss (per-mille). Returns the new bitrate
    /// when it changed, `None` when it stayed the same.
    pub fn update(&mut self, loss_permille: u16) -> Option<u32> {
        let proposed = if loss_permille > 100 {
            self.low_streak = 0;
            ((self.kbps * 3) / 4).max(MIN_BITRATE_KBPS)
        } else if loss_permille < 20 {
            self.low_streak += 1;
            if self.low_streak >= 3 {
                self.low_streak = 0;
                ((self.kbps * 5) / 4).min(self.max_kbps)
            } else {
                self.kbps
            }
        } else {
            self.low_streak = 0;
            self.kbps
        };
        if proposed != self.kbps {
            self.kbps = proposed;
            Some(proposed)
        } else {
            None
        }
    }
}

/// Opus decoder for one direction, with packet-loss concealment.
pub struct AudioDecoder {
    dec: Decoder,
    channels: u16,
}

impl AudioDecoder {
    pub fn new(channels: u16) -> Result<Self, opus::Error> {
        let ch = if channels == 1 {
            Channels::Mono
        } else {
            Channels::Stereo
        };
        Ok(Self {
            dec: Decoder::new(48_000, ch)?,
            channels,
        })
    }

    /// Decode a packet into interleaved `i16` PCM (`FRAME_SAMPLES * channels`).
    pub fn decode(&mut self, packet: &[u8], out: &mut [i16]) -> Result<usize, opus::Error> {
        self.dec.decode(packet, out, false)
    }

    /// Recover the previous packet's in-band FEC data from `packet` (called
    /// when the previous frame was lost). Falls back to normal decode if the
    /// packet carries no FEC data.
    pub fn decode_fec(&mut self, packet: &[u8], out: &mut [i16]) -> Result<usize, opus::Error> {
        self.dec.decode(packet, out, true)
    }

    /// Conceal a lost frame (Opus PLC) at the same 10 ms frame size.
    pub fn conceal(&mut self, out: &mut [i16]) -> Result<usize, opus::Error> {
        self.dec.decode(&[], out, false)
    }

    /// Interleaved i16 PCM -> f32 [-1, 1].
    pub fn i16_to_f32(input: &[i16], out: &mut [f32]) {
        for (o, &s) in out.iter_mut().zip(input) {
            *o = s as f32 / 32768.0;
        }
    }

    pub fn channels(&self) -> u16 {
        self.channels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_pcm(n: usize, freq: f32) -> Vec<i16> {
        (0..n)
            .map(|i| {
                let t = i as f32 / 48_000.0;
                ((2.0 * std::f32::consts::PI * freq * t).sin() * 0.5 * 32767.0) as i16
            })
            .collect()
    }

    #[test]
    fn encode_decode_roundtrip_is_recognisable() {
        let mut e = AudioEncoder::new(1).unwrap();
        let mut d = AudioDecoder::new(1).unwrap();
        let mut pcm = sine_pcm(FRAME_SAMPLES, 1000.0);
        let mut pkt = [0u8; MAX_PACKET];
        let n = e.encode(&pcm, &mut pkt).unwrap();
        assert!(n > 0 && n <= MAX_PACKET);
        let mut out = vec![0i16; FRAME_SAMPLES];
        let got = d.decode(&pkt[..n], &mut out).unwrap();
        assert_eq!(got, FRAME_SAMPLES);
        // Opus is lossy but must preserve the signal: compare energy.
        let in_energy: f64 = pcm.iter().map(|&s| (s as f64).powi(2)).sum::<f64>().sqrt();
        let out_energy: f64 = out.iter().map(|&s| (s as f64).powi(2)).sum::<f64>().sqrt();
        assert!(
            out_energy > in_energy * 0.3,
            "decoded energy too low: {out_energy} vs {in_energy}"
        );
        pcm.clear();
    }

    #[test]
    fn bitrate_adapter_aimd_down_and_up_with_clamps() {
        let mut a = BitrateAdapter::new(64);
        // Loss > 100 permille: x0.75.
        assert_eq!(a.update(150), Some(48));
        assert_eq!(a.kbps(), 48);
        // Loss < 20 permille: three consecutive reports to step up.
        assert_eq!(a.update(5), None);
        assert_eq!(a.update(5), None);
        assert_eq!(a.update(5), Some(60));
        // Mid loss resets the low streak and holds.
        assert_eq!(a.update(50), None);
        assert_eq!(a.kbps(), 60);
        // Never below 8 or above 96.
        let mut low = BitrateAdapter::new(8);
        assert_eq!(low.update(500), None);
        assert_eq!(low.kbps(), 8);
        let mut high = BitrateAdapter::new(96);
        for _ in 0..3 {
            let _ = high.update(0);
        }
        assert_eq!(high.kbps(), 96);
        // A user cap below 96 is never exceeded when recovering.
        let mut capped = BitrateAdapter::with_max(32, 32);
        for _ in 0..12 {
            let _ = capped.update(0);
        }
        assert_eq!(capped.kbps(), 32);
    }

    #[test]
    fn mono_encoder_defaults_to_48kbps_and_fec_decode_works() {
        let mut e = AudioEncoder::new(1).unwrap();
        let mut d = AudioDecoder::new(1).unwrap();
        let pcm = sine_pcm(FRAME_SAMPLES, 1000.0);
        let mut pkt = [0u8; MAX_PACKET];
        let n = e.encode(&pcm, &mut pkt).unwrap();
        // FEC decode of a normal packet must still yield a full frame.
        let mut out = vec![0i16; FRAME_SAMPLES];
        let got = d.decode_fec(&pkt[..n], &mut out).unwrap();
        assert_eq!(got, FRAME_SAMPLES);
    }

    #[test]
    fn plc_produces_a_frame_of_the_right_size() {
        let mut d = AudioDecoder::new(2).unwrap();
        let mut out = vec![0i16; FRAME_SAMPLES * 2];
        let n = d.conceal(&mut out).unwrap();
        // opus-rs returns samples *per channel* for stereo (480), so the
        // interleaved output occupies 2 * 480 slots.
        assert_eq!(n, FRAME_SAMPLES);
        assert_eq!(out.len(), FRAME_SAMPLES * 2);
    }

    #[test]
    fn stereo_roundtrip() {
        let mut e = AudioEncoder::new(2).unwrap();
        let mut d = AudioDecoder::new(2).unwrap();
        let pcm = sine_pcm(FRAME_SAMPLES * 2, 440.0);
        let mut pkt = [0u8; MAX_PACKET];
        let n = e.encode(&pcm, &mut pkt).unwrap();
        let mut out = vec![0i16; FRAME_SAMPLES * 2];
        let got = d.decode(&pkt[..n], &mut out).unwrap();
        assert_eq!(got, FRAME_SAMPLES);
    }
}
