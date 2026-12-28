//! End-to-end pipeline pieces that work without audio hardware: the sender
//! loop (PCM frames -> Opus -> UDP) and the receiver loop (UDP -> jitter ->
//! Opus/PLC -> DSP chain -> PCM).
//!
//! This is the M1 loopback path the roadmap asks for ("mode file WAV loopback"):
//! `send_wav` reads a 16-bit WAV, feeds 10 ms frames through the encoder and
//! transport; `receive_to_wav` writes the decoded, DSP-protected stream.

use std::io;
use std::time::{Duration, Instant};

use calmstream_dsp::Chain;

use crate::codec::{AudioDecoder, AudioEncoder, FRAME_SAMPLES};
use crate::jitter::{JitterBuffer, LatencyProfile};
use crate::packet::{Control, PacketKind};
use crate::resample::{DriftControl, Resampler};
use crate::transport::Transport;

/// How long the receiver waits for the first audio before giving up.
const PREBUFFER_DEADLINE: Duration = Duration::from_millis(500);
/// Poll interval during playout (10 ms frames arrive at real-time pace).
const PLAYOUT_POLL: Duration = Duration::from_millis(20);
/// Gaps longer than this many frames start the cosine fade-out.
const PLC_FRAMES: u32 = 3;

/// Apply a half-cosine ramp 1 → 0 across one frame (no step discontinuity).
fn cosine_fade(pcm: &mut [f32], channels: usize, pos: usize) {
    let n = FRAME_SAMPLES as f32;
    for (k, s) in pcm.iter_mut().enumerate() {
        let i = pos + k / channels;
        if i >= FRAME_SAMPLES {
            *s = 0.0;
        } else {
            *s *= 0.5 * (1.0 + (std::f32::consts::PI * i as f32 / n).cos());
        }
    }
}

/// 16-bit WAV header (canonical 44-byte PCM header).
fn wav_header(data_len: u32, channels: u16, sample_rate: u32) -> [u8; 44] {
    let byte_rate = sample_rate * channels as u32 * 2;
    let block_align = channels * 2;
    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&(36 + data_len).to_le_bytes());
    h[8..12].copy_from_slice(b"WAVE");
    h[12..16].copy_from_slice(b"fmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    h[22..24].copy_from_slice(&channels.to_le_bytes());
    h[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    h[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    h[32..34].copy_from_slice(&block_align.to_le_bytes());
    h[34..36].copy_from_slice(&16u16.to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..44].copy_from_slice(&data_len.to_le_bytes());
    h
}

/// Send a 16-bit PCM WAV over UDP as 10 ms Opus frames.
///
/// Any input rate in 8–192 kHz is resampled to 48 kHz before encoding (1 or
/// 2 channels). Returns `(channels, input_rate, frames_sent)`.
pub fn send_wav(transport: &mut Transport, wav: &[u8]) -> io::Result<(u16, u32, usize)> {
    let (channels, sample_rate, pcm) = parse_wav(wav)?;
    if channels == 0 || channels > 2 {
        return Err(io::Error::other("send_wav supports 1 or 2 channels"));
    }
    let mut enc =
        AudioEncoder::new(channels).map_err(|e| io::Error::other(format!("opus encoder: {e}")))?;
    let frame_len = FRAME_SAMPLES * channels as usize;
    let mut pkt = [0u8; crate::codec::MAX_PACKET];
    let mut sent = 0usize;

    if sample_rate == 48_000 {
        let mut frame = vec![0i16; frame_len];
        for chunk in pcm.chunks(frame_len) {
            frame.fill(0);
            frame[..chunk.len()].copy_from_slice(chunk);
            let n = enc
                .encode(&frame, &mut pkt)
                .map_err(|e| io::Error::other(format!("opus encode: {e}")))?;
            transport.send_audio(&pkt[..n])?;
            sent += 1;
        }
    } else {
        // Capture at a native device rate: resample to 48 kHz before encode.
        let mut rs = Resampler::to_48k(sample_rate, channels as usize)
            .map_err(|e| io::Error::other(format!("resampler: {e}")))?;
        let chunk_in = rs.chunk_in() * channels as usize;
        let mut f_in = vec![0.0f32; chunk_in];
        let mut f_out = vec![0.0f32; rs.output_frames_max() * channels as usize];
        let mut pcm_out = vec![0i16; frame_len];
        let mut pending: Vec<i16> = Vec::new();
        for chunk in pcm.chunks(chunk_in) {
            f_in.fill(0.0);
            for (i, &s) in chunk.iter().enumerate() {
                f_in[i] = s as f32 / 32768.0;
            }
            let n = rs.process(&f_in, &mut f_out);
            if n == 0 {
                continue;
            }
            pending.reserve(n * channels as usize);
            for &s in &f_out[..n * channels as usize] {
                pending.push((s.clamp(-1.0, 1.0) * 32767.0).round() as i16);
            }
            let mut start = 0;
            while pending.len() - start >= frame_len {
                pcm_out.copy_from_slice(&pending[start..start + frame_len]);
                start += frame_len;
                let n = enc
                    .encode(&pcm_out, &mut pkt)
                    .map_err(|e| io::Error::other(format!("opus encode: {e}")))?;
                transport.send_audio(&pkt[..n])?;
                sent += 1;
            }
            pending.drain(..start);
        }
        if !pending.is_empty() {
            pcm_out.fill(0);
            let rest = pending.len().min(frame_len);
            pcm_out[..rest].copy_from_slice(&pending[..rest]);
            let n = enc
                .encode(&pcm_out, &mut pkt)
                .map_err(|e| io::Error::other(format!("opus encode: {e}")))?;
            transport.send_audio(&pkt[..n])?;
            sent += 1;
        }
    }
    // Normal end of stream: the receiver stops after draining the buffer
    // instead of waiting for a prebuffer deadline.
    transport.send_control(&Control::Bye)?;
    Ok((channels, sample_rate, sent))
}

/// Receive until `frames` 10 ms frames have been produced and return a 16-bit
/// PCM WAV of the DSP-protected output.
///
/// `ceiling_dbtp`/`volume_pct` configure the protection chain. A missing
/// packet is concealed with Opus PLC; a gap longer than 3 frames is faded to
/// silence before the chain.
pub fn receive_wav(
    transport: &mut Transport,
    profile: LatencyProfile,
    frames: usize,
    ceiling_dbtp: f32,
    volume_pct: f32,
    out_rate: u32,
) -> io::Result<Vec<u8>> {
    if !(8_000..=192_000).contains(&out_rate) {
        return Err(io::Error::other("out_rate out of range 8000..192000"));
    }
    let channels = 2u16;
    let mut jb = JitterBuffer::new(profile);
    let mut dec =
        AudioDecoder::new(channels).map_err(|e| io::Error::other(format!("opus decoder: {e}")))?;
    // Q3: resample 48 kHz -> device rate BEFORE the chain, so the limiter is
    // still the last stage and the ceiling is enforced at the output rate.
    let mut rs = if out_rate == 48_000 {
        None
    } else {
        Some(
            Resampler::from_48k(out_rate, channels as usize)
                .map_err(|e| io::Error::other(format!("resampler: {e}")))?,
        )
    };
    let mut chain = Chain::new(out_rate, channels as usize, ceiling_dbtp, volume_pct);
    let frame_len = FRAME_SAMPLES * channels as usize;
    let mut pcm_out: Vec<i16> = Vec::with_capacity(frames * frame_len);
    let mut body = [0u8; crate::packet::MAX_BODY];
    let mut decoded = vec![0i16; frame_len];
    let mut pcm_f = vec![0f32; frame_len];
    let mut bye = false;
    let mut drift = DriftControl::new(profile.start_delay_frames() as f32 / 2.0);
    let rs_cap = rs
        .as_ref()
        .map(|r| r.output_frames_max() * channels as usize)
        .unwrap_or(0);
    let mut rs_buf = vec![0.0f32; rs_cap];

    // Prebuffer: read until the jitter buffer is ready, the sender says Bye,
    // or no audio arrives within the deadline (sender died / nothing sent).
    let deadline = Instant::now() + PREBUFFER_DEADLINE;
    while !jb.ready() && !bye {
        if Instant::now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "no audio stream within the prebuffer deadline",
            ));
        }
        match transport.recv(&mut body)? {
            Some(h) if h.kind == PacketKind::Audio => {
                let n = transport.last_body_len();
                jb.push(h.seq, &body[..n]);
            }
            Some(h) if h.kind == PacketKind::Control => {
                let n = transport.last_body_len();
                if Control::decode(&body[..n]) == Some(Control::Bye) {
                    bye = true;
                }
            }
            Some(_) | None => {}
        }
    }
    transport.set_read_timeout(PLAYOUT_POLL)?;

    // Play out `frames` frames.
    let mut produced = 0usize;
    // Cosine fade-out state for gaps longer than PLC_FRAMES.
    let mut fade_pos = 0usize;
    let mut fading = false;
    while produced < frames {
        if !bye {
            match transport.recv(&mut body)? {
                Some(h) if h.kind == PacketKind::Audio => {
                    let n = transport.last_body_len();
                    jb.push(h.seq, &body[..n]);
                }
                Some(h) if h.kind == PacketKind::Control => {
                    let n = transport.last_body_len();
                    if Control::decode(&body[..n]) == Some(Control::Bye) {
                        bye = true;
                    }
                }
                Some(_) | None => {}
            }
        }
        // Sender said Bye: stop once the jitter buffer is drained.
        if bye && jb.buffered() == 0 {
            break;
        }
        match jb.pop(&mut body) {
            Some(n) => {
                fade_pos = 0;
                fading = false;
                let _ = dec.decode(&body[..n], &mut decoded);
            }
            None if jb.last_gap() <= PLC_FRAMES => {
                // Short loss: Opus PLC only.
                let _ = dec.conceal(&mut decoded);
            }
            None if fade_pos < FRAME_SAMPLES => {
                // Long loss, first faded frame: conceal then ramp out.
                fading = true;
                let _ = dec.conceal(&mut decoded);
            }
            None => {
                // Fade exhausted: silent until a valid packet arrives.
                fading = false;
                decoded.fill(0);
            }
        }
        AudioDecoder::i16_to_f32(&decoded, &mut pcm_f);
        if fading {
            cosine_fade(&mut pcm_f, channels as usize, fade_pos);
            fade_pos += FRAME_SAMPLES;
        }
        if let Some(r) = rs.as_mut() {
            // Steer the ratio from the jitter fill level (one update per 10 ms
            // frame -> the controller's own 1 s period gates the changes).
            let rel = drift.update(jb.buffered() as f32, 0.01);
            r.set_relative_ratio(rel);
            let n = r.process(&pcm_f, &mut rs_buf);
            let resampled = &mut rs_buf[..n * channels as usize];
            // Run the chain in chunks at the output rate (10 ms at out_rate).
            let out_frame = ((out_rate / 100) as usize).max(1) * channels as usize;
            for chunk in resampled.chunks_mut(out_frame) {
                chain.process_block(chunk);
                for &s in chunk.iter() {
                    pcm_out.push((s.clamp(-1.0, 1.0) * 32767.0).round() as i16);
                }
            }
            produced += 1;
            continue;
        }
        chain.process_block(&mut pcm_f);
        for &s in pcm_f.iter() {
            pcm_out.push((s.clamp(-1.0, 1.0) * 32767.0).round() as i16);
        }
        produced += 1;
    }

    let data_len = (pcm_out.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_len as usize);
    wav.extend_from_slice(&wav_header(data_len, channels, out_rate));
    for s in pcm_out {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    Ok(wav)
}

/// Minimal WAV parser: 16-bit PCM, 1 or 2 channels.
fn parse_wav(wav: &[u8]) -> io::Result<(u16, u32, Vec<i16>)> {
    if wav.len() < 44 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err(io::Error::other("not a RIFF/WAVE file"));
    }
    let mut pos = 12usize;
    let mut channels = 0u16;
    let mut rate = 0u32;
    let mut bits = 0u16;
    let mut data: Option<&[u8]> = None;
    while pos + 8 <= wav.len() {
        let id = &wav[pos..pos + 4];
        let len = u32::from_le_bytes(wav[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &wav[pos + 8..(pos + 8 + len).min(wav.len())];
        if id == b"fmt " && body.len() >= 16 {
            channels = u16::from_le_bytes([body[2], body[3]]);
            rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            bits = u16::from_le_bytes([body[14], body[15]]);
        } else if id == b"data" {
            data = Some(body);
        }
        pos += 8 + len + (len & 1);
    }
    if bits != 16 {
        return Err(io::Error::other("only 16-bit PCM is supported"));
    }
    let body = data.ok_or_else(|| io::Error::other("missing data chunk"))?;
    let pcm: Vec<i16> = body
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes(*c))
        .collect();
    Ok((channels, rate, pcm))
}

/// Build a WAV from interleaved i16 PCM (for tests).
pub fn write_wav(pcm: &[i16], channels: u16, rate: u32) -> Vec<u8> {
    let mut wav = Vec::with_capacity(44 + pcm.len() * 2);
    wav.extend_from_slice(&wav_header((pcm.len() * 2) as u32, channels, rate));
    for s in pcm {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    wav
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Ipv4Addr, SocketAddr};

    #[test]
    fn wav_roundtrip_parser() {
        let pcm: Vec<i16> = (0..1000).map(|i| (i % 100) as i16).collect();
        let wav = write_wav(&pcm, 1, 48_000);
        let (ch, rate, got) = parse_wav(&wav).unwrap();
        assert_eq!(ch, 1);
        assert_eq!(rate, 48_000);
        assert_eq!(got, pcm);
    }

    #[test]
    fn cosine_fade_ramps_from_unity_to_zero() {
        let mut pcm = vec![1.0f32; FRAME_SAMPLES * 2];
        cosine_fade(&mut pcm, 2, 0);
        assert!(pcm[0] > 0.999, "fade must start at unity: {}", pcm[0]);
        // Mid-frame gain is 0.5 (cos(pi/2) = 0).
        let mid = FRAME_SAMPLES / 2 * 2;
        assert!((pcm[mid] - 0.5).abs() < 1e-3, "mid gain {}", pcm[mid]);
        // Last sample is ~0 and never negative.
        assert!(pcm[pcm.len() - 2].abs() < 1e-3);
        assert!(pcm.iter().all(|&s| s >= 0.0));
        // A second call with pos past the frame forces silence.
        let mut tail = vec![1.0f32; FRAME_SAMPLES * 2];
        cosine_fade(&mut tail, 2, FRAME_SAMPLES);
        assert!(tail.iter().all(|&s| s == 0.0));
    }

    #[test]
    fn receiver_errors_when_no_stream_arrives() {
        let mut b = Transport::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), 9).unwrap();
        let t0 = Instant::now();
        let err =
            receive_wav(&mut b, LatencyProfile::LanCable, 10, -1.0, 100.0, 48_000).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(t0.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn sender_resamples_44k1_input_to_48k_frames() {
        let mut a = Transport::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), 13).unwrap();
        let mut b = Transport::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), 13).unwrap();
        a.set_peer(Some(b.local_addr().unwrap()));
        b.set_peer(Some(a.local_addr().unwrap()));
        // 100 ms of 1 kHz tone at 44.1 kHz (4410 samples) -> ~10 frames at 48 kHz.
        let pcm: Vec<i16> = (0..4410)
            .map(|i| {
                ((2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 44_100.0).sin() * 0.4 * 32767.0)
                    as i16
            })
            .collect();
        let wav = write_wav(&pcm, 1, 44_100);
        let (_, rate, sent) = send_wav(&mut a, &wav).unwrap();
        assert_eq!(rate, 44_100);
        assert!((9..=12).contains(&sent), "expected ~10 frames, got {sent}");
        let out = receive_wav(&mut b, LatencyProfile::LanCable, 20, -1.0, 100.0, 48_000).unwrap();
        assert_eq!(u32::from_le_bytes(out[24..28].try_into().unwrap()), 48_000);
    }

    #[test]
    fn receiver_resamples_to_44k1_before_the_chain() {
        let mut a = Transport::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), 14).unwrap();
        let mut b = Transport::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), 14).unwrap();
        a.set_peer(Some(b.local_addr().unwrap()));
        b.set_peer(Some(a.local_addr().unwrap()));
        let pcm: Vec<i16> = (0..4800)
            .map(|i| {
                ((2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 48_000.0).sin() * 0.4 * 32767.0)
                    as i16
            })
            .collect();
        let wav = write_wav(&pcm, 1, 48_000);
        send_wav(&mut a, &wav).unwrap();
        let out = receive_wav(&mut b, LatencyProfile::LanCable, 20, -1.0, 100.0, 44_100).unwrap();
        assert_eq!(u32::from_le_bytes(out[24..28].try_into().unwrap()), 44_100);
        // Peak stays under the -1 dBTP ceiling at the output rate.
        let samples: Vec<i16> = out[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        let peak = samples.iter().map(|&s| s.unsigned_abs()).max().unwrap() as f32 / 32768.0;
        let db = 20.0 * peak.log10();
        assert!(db <= -0.99, "peak {db:.2} dBFS above ceiling");
    }

    #[test]
    fn receiver_stops_on_bye_when_stream_is_shorter_than_requested() {
        let mut a = Transport::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), 11).unwrap();
        let mut b = Transport::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), 11).unwrap();
        a.set_peer(Some(b.local_addr().unwrap()));
        b.set_peer(Some(a.local_addr().unwrap()));
        // 50 ms of tone = 5 frames, but ask the receiver for 100.
        let pcm: Vec<i16> = (0..2400)
            .map(|i| {
                ((2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin() * 0.4 * 32767.0)
                    as i16
            })
            .collect();
        let wav = write_wav(&pcm, 1, 48_000);
        send_wav(&mut a, &wav).unwrap();
        let out = receive_wav(&mut b, LatencyProfile::LanCable, 100, -1.0, 100.0, 48_000).unwrap();
        // Each 10 ms frame is 480 samples × 2 ch × 2 bytes = 1920 bytes.
        let frames = (out.len() - 44) / 1920;
        assert!(
            frames < 50,
            "receiver should stop at Bye, got {frames} frames"
        );
        assert!(frames > 0);
    }

    #[test]
    fn send_wav_over_udp_receives_protected_wav() {
        let a = Transport::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), 7).unwrap();
        let b = Transport::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), 7).unwrap();
        let mut a = a;
        let mut b = b;
        a.set_peer(Some(b.local_addr().unwrap()));
        b.set_peer(Some(a.local_addr().unwrap()));
        // 200 ms of a 1 kHz sine, 1 channel, 48 kHz.
        let pcm: Vec<i16> = (0..9600)
            .map(|i| {
                ((2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 48_000.0).sin() * 0.5 * 32767.0)
                    as i16
            })
            .collect();
        let wav = write_wav(&pcm, 1, 48_000);
        let (_, _, sent) = send_wav(&mut a, &wav).unwrap();
        assert_eq!(sent, 20);
        let out = receive_wav(&mut b, LatencyProfile::LanCable, 20, -1.0, 100.0, 48_000).unwrap();
        assert!(out.len() > 44, "received WAV has no payload");
        assert_eq!(&out[0..4], b"RIFF");
        // Header says 2 channels at 48 kHz (receiver outputs stereo).
        assert_eq!(u16::from_le_bytes([out[22], out[23]]), 2);
        assert_eq!(u32::from_le_bytes(out[24..28].try_into().unwrap()), 48_000);
    }
}
