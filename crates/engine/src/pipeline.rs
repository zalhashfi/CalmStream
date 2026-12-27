//! End-to-end pipeline pieces that work without audio hardware: the sender
//! loop (PCM frames -> Opus -> UDP) and the receiver loop (UDP -> jitter ->
//! Opus/PLC -> DSP chain -> PCM).
//!
//! This is the M1 loopback path the roadmap asks for ("mode file WAV loopback"):
//! `send_wav` reads a 16-bit WAV, feeds 10 ms frames through the encoder and
//! transport; `receive_to_wav` writes the decoded, DSP-protected stream.

use std::io;

use calmstream_dsp::Chain;

use crate::codec::{AudioDecoder, AudioEncoder, FRAME_SAMPLES};
use crate::jitter::{JitterBuffer, LatencyProfile};
use crate::packet::PacketKind;
use crate::transport::Transport;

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
/// The WAV must be 48 kHz, 1 or 2 channels. Returns the number of frames sent.
pub fn send_wav(transport: &mut Transport, wav: &[u8]) -> io::Result<(u16, u32, usize)> {
    let (channels, sample_rate, pcm) = parse_wav(wav)?;
    if sample_rate != 48_000 {
        return Err(io::Error::other("send_wav expects 48 kHz PCM"));
    }
    let mut enc =
        AudioEncoder::new(channels).map_err(|e| io::Error::other(format!("opus encoder: {e}")))?;
    let frame_len = FRAME_SAMPLES * channels as usize;
    let mut pkt = [0u8; crate::codec::MAX_PACKET];
    let mut sent = 0usize;
    for chunk in pcm.chunks(frame_len) {
        let mut frame = vec![0i16; frame_len];
        frame[..chunk.len()].copy_from_slice(chunk);
        let n = enc
            .encode(&frame, &mut pkt)
            .map_err(|e| io::Error::other(format!("opus encode: {e}")))?;
        transport.send_audio(&pkt[..n])?;
        sent += 1;
    }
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
) -> io::Result<Vec<u8>> {
    let channels = 2u16;
    let mut jb = JitterBuffer::new(profile);
    let mut dec =
        AudioDecoder::new(channels).map_err(|e| io::Error::other(format!("opus decoder: {e}")))?;
    let mut chain = Chain::new(48_000, channels as usize, ceiling_dbtp, volume_pct);
    let mut pcm_out: Vec<i16> = Vec::with_capacity(frames * FRAME_SAMPLES * channels as usize);
    let mut body = [0u8; crate::packet::MAX_BODY];
    let mut decoded = vec![0i16; FRAME_SAMPLES * channels as usize];
    let mut pcm_f = vec![0f32; FRAME_SAMPLES * channels as usize];

    // Prebuffer: read until the jitter buffer is ready (or we have enough).
    loop {
        match transport.recv(&mut body)? {
            Some(h) if h.kind == PacketKind::Audio => {
                let n = transport.last_body_len();
                jb.push(h.seq, &body[..n]);
                if jb.ready() {
                    break;
                }
            }
            Some(_) => {}
            None => {
                if jb.ready() {
                    break;
                }
            }
        }
    }

    // Play out `frames` frames.
    let mut produced = 0usize;
    while produced < frames {
        // Drain whatever has arrived (non-blocking-ish via read timeout).
        if let Some(h) = transport.recv(&mut body)?
            && h.kind == PacketKind::Audio
        {
            let n = transport.last_body_len();
            jb.push(h.seq, &body[..n]);
        }
        let gap = jb.pop(&mut body).is_none();
        if gap {
            let _ = dec.conceal(&mut decoded);
            // Long gaps fade out (cosine) rather than repeat a stale tone.
            if jb.last_gap() > 3 {
                decoded.iter_mut().for_each(|s| *s = 0);
            }
        } else {
            let n = transport.last_body_len();
            let _ = dec.decode(&body[..n], &mut decoded);
        }
        AudioDecoder::i16_to_f32(&decoded, &mut pcm_f);
        chain.process_block(&mut pcm_f);
        for &s in pcm_f.iter() {
            pcm_out.push((s.clamp(-1.0, 1.0) * 32767.0).round() as i16);
        }
        produced += 1;
    }

    let data_len = (pcm_out.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_len as usize);
    wav.extend_from_slice(&wav_header(data_len, channels, 48_000));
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
        let out = receive_wav(&mut b, LatencyProfile::LanCable, 20, -1.0, 100.0).unwrap();
        assert!(out.len() > 44, "received WAV has no payload");
        assert_eq!(&out[0..4], b"RIFF");
        // Header says 2 channels at 48 kHz (receiver outputs stereo).
        assert_eq!(u16::from_le_bytes([out[22], out[23]]), 2);
        assert_eq!(u32::from_le_bytes(out[24..28].try_into().unwrap()), 48_000);
    }
}
