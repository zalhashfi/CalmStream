//! Opus encode/decode: 10 ms frames at 48 kHz, 64 kbps default, FEC/PLC.
//!
//! The decoder is driven by the jitter buffer's sequence stream: a missing
//! frame is concealed via Opus PLC, and a long gap falls back to silence
//! (the receiver's cosine fade is applied by the caller on the PCM).

use opus::{Application, Bitrate, Channels, Decoder, Encoder};

/// Frame duration in milliseconds (fixed by the wire format).
pub const FRAME_MS: u32 = 10;
/// Samples per channel in one frame at 48 kHz.
pub const FRAME_SAMPLES: usize = 480;
/// Default bitrate in bits per second.
pub const DEFAULT_BITRATE: i32 = 64_000;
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
        enc.set_bitrate(Bitrate::Bits(DEFAULT_BITRATE))?;
        enc.set_inband_fec(true)?;
        Ok(Self { enc })
    }

    /// Encode one 10 ms frame of interleaved `i16` PCM into `out`.
    /// Returns the compressed length.
    pub fn encode(&mut self, pcm: &[i16], out: &mut [u8]) -> Result<usize, opus::Error> {
        self.enc.encode(pcm, out)
    }

    /// Interleaved f32 [-1, 1] -> i16 PCM (clamped).
    pub fn f32_to_i16(input: &[f32], out: &mut [i16]) {
        for (o, &s) in out.iter_mut().zip(input) {
            *o = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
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
