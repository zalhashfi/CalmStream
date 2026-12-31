//! End-to-end pipeline pieces that work without audio hardware: the sender
//! loop (PCM frames -> Opus -> UDP) and the receiver loop (UDP -> jitter ->
//! Opus/PLC -> DSP chain -> PCM).
//!
//! `send_wav` reads a 16-bit WAV, feeds 10 ms frames through the encoder and
//! transport; `receive_wav` writes the decoded, DSP-protected stream.

use std::io;
use std::time::{Duration, Instant};

use calmstream_dsp::Chain;
use cpal::traits::DeviceTrait;

use crate::codec::{AudioDecoder, AudioEncoder, BitrateAdapter, FRAME_SAMPLES};
use crate::device;
use crate::interrupt;
use crate::jitter::{JitterBuffer, LatencyProfile};
use crate::packet::{Control, PacketKind};
use crate::resample::{DriftControl, Resampler};
use crate::transport::Transport;

/// How long the receiver waits for the first audio before giving up.
const PREBUFFER_DEADLINE: Duration = Duration::from_millis(500);
/// Device mode: the sender needs time to open its capture stream and fill
/// the first 30 ms prebuffer, so wait longer for the first packet.
const DEVICE_PREBUFFER_DEADLINE: Duration = Duration::from_secs(5);
/// Poll interval during playout (10 ms frames arrive at real-time pace).
const PLAYOUT_POLL: Duration = Duration::from_millis(20);
/// Gaps longer than this many frames start the cosine fade-out.
const PLC_FRAMES: u32 = 3;
/// Upper bound on `--frames` (60 s of audio) so a huge value cannot OOM the
/// receiver's output buffer.
const MAX_FRAMES: usize = 6_000;
/// Valid sample-rate range for WAV input and output overrides.
const RATE_MIN: u32 = 8_000;
const RATE_MAX: u32 = 192_000;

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

/// Poll receiver reports non-blocking and apply adaptive bitrate + FEC hint.
fn poll_reports(
    transport: &mut Transport,
    enc: &mut AudioEncoder,
    adapter: &mut BitrateAdapter,
    buf: &mut [u8],
) {
    while let Ok(Some(h)) = transport.recv(buf) {
        if !matches!(h.kind, PacketKind::Control | PacketKind::Report) {
            continue;
        }
        let n = transport.last_body_len();
        if let Some(Control::Report { loss_permille, .. }) = Control::decode(&buf[..n]) {
            if let Some(kbps) = adapter.update(loss_permille) {
                let _ = enc.set_bitrate_kbps(kbps);
            }
            // Tell Opus the expected loss (percent) so it can spend bits on
            // in-band FEC.
            let _ = enc.set_packet_loss_perc(i32::from(loss_permille / 10));
        }
    }
}

/// Arrival-jitter estimator shared by both receive paths.
#[derive(Default)]
struct JitterTracker {
    last_arrival: Option<Instant>,
    jitter_ms: f64,
}

impl JitterTracker {
    fn on_arrival(&mut self, now: Instant) {
        if let Some(prev) = self.last_arrival {
            let dt_ms = now.duration_since(prev).as_secs_f64() * 1000.0;
            self.jitter_ms = self.jitter_ms * 0.9 + (dt_ms - 10.0).abs() * 0.1;
        }
        self.last_arrival = Some(now);
    }

    fn jitter_ms(&self) -> u16 {
        self.jitter_ms.round().clamp(0.0, 65535.0) as u16
    }
}

/// Send one receiver report with the interval loss, arrival jitter, underrun
/// count, playout latency, and thermal guard state.
fn send_report(
    transport: &mut Transport,
    jb: &mut JitterBuffer,
    tracker: &JitterTracker,
    underruns: u16,
    playout_ms: u16,
    thermal_guard_active: bool,
) -> u16 {
    let loss_permille = jb.interval_loss_permille();
    let lookahead_ms = calmstream_dsp::LOOKAHEAD_MS.round().clamp(0.0, 65535.0) as u16;
    let _ = transport.send_control(&Control::Report {
        loss_permille,
        jitter_ms: tracker.jitter_ms(),
        underruns,
        playout_ms,
        delay_parts: [playout_ms, lookahead_ms],
        thermal_guard_active,
    });
    loss_permille
}

/// Interleave stereo chain output into the device channel layout.
fn interleave_to_device(
    chunk: &[f32],
    out_ch: usize,
    dev_ch: usize,
    out_buf: &mut [f32],
    frame_offset: usize,
) -> usize {
    let frames = chunk.len() / out_ch;
    for i in 0..frames {
        let base = (frame_offset + i) * dev_ch;
        let l = chunk[i * out_ch];
        let r = chunk[i * out_ch + 1];
        if dev_ch == 2 {
            out_buf[base] = l;
            out_buf[base + 1] = r;
        } else {
            out_buf[base] = (l + r) * 0.5;
        }
    }
    frames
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
    if !(RATE_MIN..=RATE_MAX).contains(&sample_rate) {
        return Err(io::Error::other(format!(
            "sample rate {sample_rate} Hz out of range {RATE_MIN}..{RATE_MAX}"
        )));
    }
    let mut enc =
        AudioEncoder::new(channels).map_err(|e| io::Error::other(format!("opus encoder: {e}")))?;
    let frame_len = FRAME_SAMPLES * channels as usize;
    let mut pkt = [0u8; crate::codec::MAX_PACKET];
    let mut sent = 0usize;
    let default_kbps = if channels == 1 {
        crate::codec::DEFAULT_BITRATE_MONO as u32 / 1000
    } else {
        crate::codec::DEFAULT_BITRATE as u32 / 1000
    };
    // The default bitrate is also the upper bound unless the user overrides
    // it; AIMD may only lower it and recover back up to the cap.
    let mut adapter = BitrateAdapter::with_max(default_kbps, default_kbps);
    let mut report_buf = [0u8; crate::packet::MAX_BODY];
    // Reports are advisory; never block the sender waiting for one.
    transport.set_nonblocking()?;
    let result = (|| -> io::Result<()> {
        if sample_rate == 48_000 {
            let mut frame = vec![0i16; frame_len];
            for chunk in pcm.chunks(frame_len) {
                frame.fill(0);
                frame[..chunk.len()].copy_from_slice(chunk);
                poll_reports(transport, &mut enc, &mut adapter, &mut report_buf);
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
                    poll_reports(transport, &mut enc, &mut adapter, &mut report_buf);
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
        Ok(())
    })();
    // Restore blocking mode even when the send loop failed.
    let restore = transport.set_blocking();
    result?;
    restore?;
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
    if !(RATE_MIN..=RATE_MAX).contains(&out_rate) {
        return Err(io::Error::other("out_rate out of range 8000..192000"));
    }
    if frames > MAX_FRAMES {
        return Err(io::Error::other(format!(
            "frames {frames} exceeds the limit of {MAX_FRAMES}"
        )));
    }
    let channels = 2u16;
    let mut jb = JitterBuffer::new(profile);
    let mut dec =
        AudioDecoder::new(channels).map_err(|e| io::Error::other(format!("opus decoder: {e}")))?;
    // Resample 48 kHz -> output rate BEFORE the chain, so the limiter is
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
        if interrupt::requested() {
            break;
        }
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
    // Receiver report once per second (interval loss + arrival jitter).
    let mut last_report = Instant::now();
    let mut tracker = JitterTracker::default();
    let mut underruns = 0u16;
    while produced < frames {
        if interrupt::requested() {
            break;
        }
        if !bye {
            match transport.recv(&mut body)? {
                Some(h) if h.kind == PacketKind::Audio => {
                    let n = transport.last_body_len();
                    jb.push(h.seq, &body[..n]);
                    tracker.on_arrival(Instant::now());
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
        if last_report.elapsed() >= Duration::from_secs(1) {
            last_report = Instant::now();
            let playout_ms = (jb.buffered() * 10).min(u32::from(u16::MAX)) as u16;
            send_report(transport, &mut jb, &tracker, underruns, playout_ms, false);
        }
        // Sender said Bye: stop once the jitter buffer is drained.
        if bye && jb.buffered() == 0 {
            break;
        }
        let prev_gap = jb.last_gap() > 0;
        match jb.pop(&mut body) {
            Some(n) => {
                fade_pos = 0;
                fading = false;
                if prev_gap {
                    // The previous frame was lost: recover its in-band FEC
                    // data from this packet (Opus embeds it there).
                    let _ = dec.decode_fec(&body[..n], &mut decoded);
                } else {
                    let _ = dec.decode(&body[..n], &mut decoded);
                }
            }
            None if jb.last_gap() <= PLC_FRAMES => {
                // Short loss: Opus PLC only.
                underruns = underruns.saturating_add(1);
                let _ = dec.conceal(&mut decoded);
            }
            None if fade_pos < FRAME_SAMPLES => {
                // Long loss, first faded frame: conceal then ramp out.
                fading = true;
                underruns = underruns.saturating_add(1);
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
        let end = pos.saturating_add(8).saturating_add(len).min(wav.len());
        let body = &wav[pos + 8..end];
        if id == b"fmt " && body.len() >= 16 {
            channels = u16::from_le_bytes([body[2], body[3]]);
            rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            bits = u16::from_le_bytes([body[14], body[15]]);
        } else if id == b"data" {
            data = Some(body);
        }
        let next = pos.saturating_add(8).saturating_add(len + (len & 1));
        if next <= pos {
            break; // malformed chunk length: stop instead of spinning
        }
        pos = next;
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

/// Summary of a device-path send.
#[derive(Debug, Clone)]
pub struct SendStats {
    pub channels: u16,
    pub device_rate: u32,
    pub frames_sent: usize,
    pub bitrate_kbps: u32,
}

/// Options for [`receive_device`].
#[derive(Debug, Clone, Copy)]
pub struct ReceiveOpts {
    pub profile: LatencyProfile,
    pub ceiling_dbtp: f32,
    pub volume_pct: f32,
    pub agc_enabled: bool,
    pub rate_override: Option<u32>,
    pub max_seconds: Option<f64>,
    pub stats: bool,
}

/// Summary of a device-path receive.
#[derive(Debug, Clone)]
pub struct RecvStats {
    pub frames_out: usize,
    pub out_rate: u32,
    pub agc_db: f32,
    pub gain_reduction_db: f32,
    pub thermal: bool,
    pub nan_sanitized: u64,
    pub peak_dbfs: f32,
    pub truepeak_dbtp: f32,
    pub loss_permille: u16,
}

/// Send captured audio from a cpal input device over UDP.
///
/// The capture stream pushes 10 ms chunks into an rtrb SPSC ring; this loop
/// resamples the device's native rate to 48 kHz, encodes Opus frames, and
/// sends them at real-time pace. Receiver reports are polled non-blocking
/// between frames to adapt the bitrate and FEC hint.
pub fn send_device(
    transport: &mut Transport,
    device_query: Option<&str>,
    max_seconds: Option<f64>,
    initial_kbps: u32,
) -> io::Result<SendStats> {
    let (dev, cfg, fmt) =
        device::open_input(device_query).map_err(|e| io::Error::other(e.to_string()))?;
    let rate = cfg.sample_rate;
    let dev_ch = cfg.channels as usize;
    if dev_ch == 0 || dev_ch > 2 {
        return Err(io::Error::other(format!(
            "capture device has {dev_ch} channels; only mono/stereo is supported"
        )));
    }
    let channels = dev_ch as u16;
    let chunk_frames = device::chunk_frames(rate);
    let chunk_len = chunk_frames * dev_ch;
    let (producer, mut consumer) = rtrb::RingBuffer::<f32>::new(chunk_len * device::RING_CHUNKS);
    let _stream = device::capture_stream(&dev, &cfg, fmt, dev_ch, producer)
        .map_err(|e| io::Error::other(e.to_string()))?;

    let mut enc =
        AudioEncoder::new(channels).map_err(|e| io::Error::other(format!("opus encoder: {e}")))?;
    // The user-set bitrate is the cap: AIMD lowers it under loss and recovers
    // back up to, never above, the configured value.
    let mut adapter = BitrateAdapter::with_max(initial_kbps, initial_kbps);
    let _ = enc.set_bitrate_kbps(adapter.kbps());
    let mut rs = if rate != 48_000 {
        Some(
            Resampler::to_48k(rate, dev_ch)
                .map_err(|e| io::Error::other(format!("resampler: {e}")))?,
        )
    } else {
        None
    };
    let frame_len = FRAME_SAMPLES * dev_ch;
    let mut rs_buf = vec![
        0.0f32;
        rs.as_ref()
            .map(|r| r.output_frames_max() * dev_ch)
            .unwrap_or(0)
    ];
    let mut chunk = vec![0.0f32; chunk_len];
    let mut frame = vec![0i16; frame_len];
    let mut pending: Vec<i16> = Vec::new();
    let mut pkt = [0u8; crate::codec::MAX_PACKET];
    let mut report_buf = [0u8; crate::packet::MAX_BODY];
    let mut sent = 0usize;

    transport.set_nonblocking()?;
    let t0 = Instant::now();
    let deadline = max_seconds.map(|s| t0 + Duration::from_secs_f64(s));

    let result = (|| -> io::Result<()> {
        'outer: loop {
            if interrupt::requested() {
                break;
            }
            if let Some(dl) = deadline
                && Instant::now() >= dl
            {
                break;
            }
            // Poll receiver reports (non-blocking; loss is advisory).
            poll_reports(transport, &mut enc, &mut adapter, &mut report_buf);
            // Gather one 10 ms chunk of captured audio.
            let mut got = 0usize;
            while got < chunk_len {
                match consumer.pop() {
                    Ok(v) => {
                        chunk[got] = v;
                        got += 1;
                    }
                    Err(_) => {
                        if interrupt::requested() {
                            break 'outer;
                        }
                        if let Some(dl) = deadline
                            && Instant::now() >= dl
                        {
                            break 'outer;
                        }
                        std::thread::sleep(Duration::from_millis(1));
                    }
                }
            }
            if let Some(r) = rs.as_mut() {
                let n = r.process(&chunk, &mut rs_buf);
                if n == 0 {
                    continue;
                }
                pending.reserve(n * dev_ch);
                for &s in &rs_buf[..n * dev_ch] {
                    pending.push((s.clamp(-1.0, 1.0) * 32767.0).round() as i16);
                }
                let mut start = 0;
                while pending.len() - start >= frame_len {
                    frame.copy_from_slice(&pending[start..start + frame_len]);
                    start += frame_len;
                    let n = enc
                        .encode(&frame, &mut pkt)
                        .map_err(|e| io::Error::other(format!("opus encode: {e}")))?;
                    transport.send_audio(&pkt[..n])?;
                    sent += 1;
                }
                pending.drain(..start);
            } else {
                AudioEncoder::f32_to_i16(&chunk, &mut frame);
                let n = enc
                    .encode(&frame, &mut pkt)
                    .map_err(|e| io::Error::other(format!("opus encode: {e}")))?;
                transport.send_audio(&pkt[..n])?;
                sent += 1;
            }
        }
        // Flush any partial resampled frame so the receiver hears the tail.
        if !pending.is_empty() {
            frame.fill(0);
            let rest = pending.len().min(frame_len);
            frame[..rest].copy_from_slice(&pending[..rest]);
            let n = enc
                .encode(&frame, &mut pkt)
                .map_err(|e| io::Error::other(format!("opus encode: {e}")))?;
            transport.send_audio(&pkt[..n])?;
            sent += 1;
        }
        Ok(())
    })();
    let restore = transport.set_blocking();
    result?;
    restore?;
    transport.send_control(&Control::Bye)?;
    Ok(SendStats {
        channels,
        device_rate: rate,
        frames_sent: sent,
        bitrate_kbps: adapter.kbps(),
    })
}

/// Receive audio over UDP and play it on a cpal output device through the DSP
/// protection chain.
///
/// Resamples 48 kHz -> device rate BEFORE the chain so the limiter stays the
/// last stage. Prints one live stats line per second to stderr when `stats`
/// is true, and sends a receiver report every second.
pub fn receive_device(
    transport: &mut Transport,
    device_query: Option<&str>,
    opts: ReceiveOpts,
) -> io::Result<RecvStats> {
    let ReceiveOpts {
        profile,
        ceiling_dbtp,
        volume_pct,
        agc_enabled,
        rate_override,
        max_seconds,
        stats,
    } = opts;
    let (dev, mut cfg, fmt) =
        device::open_output(device_query).map_err(|e| io::Error::other(e.to_string()))?;
    let dev_ch = cfg.channels as usize;
    if dev_ch == 0 || dev_ch > 2 {
        return Err(io::Error::other(format!(
            "output device has {dev_ch} channels; only mono/stereo is supported"
        )));
    }
    if let Some(r) = rate_override {
        if !(RATE_MIN..=RATE_MAX).contains(&r) {
            return Err(io::Error::other("rate out of range 8000..192000"));
        }
        if r != cfg.sample_rate {
            // Ask the device whether it supports the requested rate.
            dev.supported_output_configs()
                .map_err(|e| io::Error::other(e.to_string()))?
                .find(|range| {
                    range.channels() == cfg.channels
                        && range.sample_format() == fmt
                        && range.min_sample_rate() <= r
                        && r <= range.max_sample_rate()
                })
                .ok_or_else(|| {
                    io::Error::other(format!(
                        "output device does not support {r} Hz ({} ch, {fmt:?})",
                        cfg.channels
                    ))
                })?;
            cfg.sample_rate = r;
            // Re-pin the stream buffer to one 10 ms period at the new rate.
            cfg.buffer_size = cpal::BufferSize::Fixed(device::chunk_frames(r) as u32);
        }
    }
    let out_rate = cfg.sample_rate;
    let out_ch = 2usize; // decoded/DSP-protected stream is stereo
    let chunk_frames = device::chunk_frames(out_rate);
    let out_chunk_len = chunk_frames * dev_ch;
    let (mut producer, consumer) =
        rtrb::RingBuffer::<f32>::new(out_chunk_len * device::RING_CHUNKS);
    let _stream = device::output_stream(&dev, &cfg, fmt, consumer)
        .map_err(|e| io::Error::other(e.to_string()))?;

    let mut jb = JitterBuffer::new(profile);
    let mut dec = AudioDecoder::new(out_ch as u16)
        .map_err(|e| io::Error::other(format!("opus decoder: {e}")))?;
    let mut rs = if out_rate != 48_000 {
        Some(
            Resampler::from_48k(out_rate, out_ch)
                .map_err(|e| io::Error::other(format!("resampler: {e}")))?,
        )
    } else {
        None
    };
    let mut chain = Chain::new(out_rate, out_ch, ceiling_dbtp, volume_pct);
    chain.set_agc_enabled(agc_enabled);
    let frame_len = FRAME_SAMPLES * out_ch;
    let mut body = [0u8; crate::packet::MAX_BODY];
    let mut decoded = vec![0i16; frame_len];
    let mut pcm_f = vec![0f32; frame_len];
    let mut rs_buf = vec![
        0.0f32;
        rs.as_ref()
            .map(|r| r.output_frames_max() * out_ch)
            .unwrap_or(0)
    ];
    // Leftover resampled frames from the previous tick, already through the
    // chain, so a drift step that produces > 10 ms never drops audio.
    let mut pending_resampled: Vec<f32> = Vec::new();
    let mut out_buf = vec![0.0f32; out_chunk_len];
    let mut bye = false;
    let mut drift = DriftControl::new(profile.start_delay_frames() as f32 / 2.0);
    let mut fade_pos = 0usize;
    let mut fading = false;
    let mut frames_out = 0usize;
    let mut underruns = 0u16;
    let t0 = Instant::now();
    let deadline = max_seconds.map(|s| t0 + Duration::from_secs_f64(s));

    // Prebuffer: wait until the jitter buffer is ready, the sender says Bye,
    // or the deadline passes.
    let pre_deadline = Instant::now() + DEVICE_PREBUFFER_DEADLINE;
    while !jb.ready() && !bye {
        if interrupt::requested() {
            break;
        }
        if Instant::now() >= pre_deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "no audio stream within the prebuffer deadline",
            ));
        }
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            break;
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
    transport.set_nonblocking()?;

    // Real-time playout: one 10 ms frame per tick, packets drained in between.
    let mut next_tick = Instant::now() + Duration::from_millis(10);
    let mut last_report = Instant::now();
    let mut last_stats = Instant::now();
    let mut tracker = JitterTracker::default();
    let mut loss_permille = 0u16;

    loop {
        if interrupt::requested() {
            break;
        }
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            break;
        }
        // Drain packets without blocking.
        while let Ok(Some(h)) = transport.recv(&mut body) {
            match h.kind {
                PacketKind::Audio => {
                    let n = transport.last_body_len();
                    jb.push(h.seq, &body[..n]);
                    tracker.on_arrival(Instant::now());
                }
                PacketKind::Control => {
                    let n = transport.last_body_len();
                    if Control::decode(&body[..n]) == Some(Control::Bye) {
                        bye = true;
                    }
                }
                _ => {}
            }
        }
        if bye && jb.buffered() == 0 {
            break;
        }
        let now = Instant::now();
        if now >= next_tick {
            next_tick += Duration::from_millis(10);
            if next_tick < now {
                next_tick = now + Duration::from_millis(10);
            }
            // Produce one 10 ms frame.
            let prev_gap = jb.last_gap() > 0;
            match jb.pop(&mut body) {
                Some(n) => {
                    fade_pos = 0;
                    fading = false;
                    if prev_gap {
                        let _ = dec.decode_fec(&body[..n], &mut decoded);
                    } else {
                        let _ = dec.decode(&body[..n], &mut decoded);
                    }
                }
                None if jb.last_gap() <= PLC_FRAMES => {
                    underruns = underruns.saturating_add(1);
                    let _ = dec.conceal(&mut decoded);
                }
                None if fade_pos < FRAME_SAMPLES => {
                    fading = true;
                    underruns = underruns.saturating_add(1);
                    let _ = dec.conceal(&mut decoded);
                }
                None => {
                    fading = false;
                    decoded.fill(0);
                }
            }
            AudioDecoder::i16_to_f32(&decoded, &mut pcm_f);
            if fading {
                cosine_fade(&mut pcm_f, out_ch, fade_pos);
                fade_pos += FRAME_SAMPLES;
            }
            // Write stereo f32 into `out_buf` as device-channel interleaved
            // samples, running the chain at the output rate.
            let mut produced = 0usize;
            if let Some(r) = rs.as_mut() {
                let rel = drift.update(jb.buffered() as f32, 0.01);
                r.set_relative_ratio(rel);
                let n = r.process(&pcm_f, &mut rs_buf);
                let resampled = &mut rs_buf[..n * out_ch];
                let out_frame = device::chunk_frames(out_rate) * out_ch;
                for chunk in resampled.chunks_mut(out_frame) {
                    // Chain before queueing so every processed frame reaches
                    // the device in order; excess is carried to the next tick.
                    chain.process_block(chunk);
                    pending_resampled.extend_from_slice(chunk);
                }
            } else {
                chain.process_block(&mut pcm_f);
                pending_resampled.extend_from_slice(&pcm_f);
            }
            // Take one 10 ms tick worth of processed frames for the device.
            let want = chunk_frames * out_ch;
            let take = want.min(pending_resampled.len());
            let frames = take / out_ch;
            if frames > 0 {
                produced = interleave_to_device(
                    &pending_resampled[..take],
                    out_ch,
                    dev_ch,
                    &mut out_buf,
                    0,
                );
                pending_resampled.drain(..take);
            }
            let needed = produced * dev_ch;
            if needed > 0 && producer.slots() >= needed {
                for &v in &out_buf[..needed] {
                    let _ = producer.push(v);
                }
            }
            frames_out += 1;
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
        // Receiver report every second (non-blocking).
        if last_report.elapsed() >= Duration::from_secs(1) {
            last_report = Instant::now();
            let playout_ms = (jb.buffered() * 10).min(u32::from(u16::MAX)) as u16;
            let thermal = chain.telemetry().thermal_guard_active;
            loss_permille =
                send_report(transport, &mut jb, &tracker, underruns, playout_ms, thermal);
        }
        if stats && last_stats.elapsed() >= Duration::from_secs(1) {
            last_stats = Instant::now();
            let t = chain.telemetry();
            let latency_ms = jb.buffered() as f32 * 10.0 + calmstream_dsp::LOOKAHEAD_MS;
            eprintln!(
                "stats: t={:.1}s latency_ms={:.1} agc_db={:.1} gr_db={:.2} thermal={} nan={} peak_dbfs={:.2} tp_dbtp={:.2}",
                t0.elapsed().as_secs_f64(),
                latency_ms,
                chain.agc_gain_db(),
                t.gain_reduction_db,
                t.thermal_guard_active,
                t.nan_sanitized,
                t.peak_dbfs,
                t.truepeak_dbtp,
            );
        }
    }
    let _ = transport.send_control(&Control::Bye);
    transport.set_blocking()?;
    let t = chain.telemetry();
    Ok(RecvStats {
        frames_out,
        out_rate,
        agc_db: chain.agc_gain_db(),
        gain_reduction_db: t.gain_reduction_db,
        thermal: t.thermal_guard_active,
        nan_sanitized: t.nan_sanitized,
        peak_dbfs: t.peak_dbfs,
        truepeak_dbtp: t.truepeak_dbtp,
        loss_permille,
    })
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
    fn interleave_to_device_maps_stereo_and_mono() {
        let stereo = [0.1f32, 0.2, 0.3, 0.4];
        let mut out = [0.0f32; 4];
        assert_eq!(interleave_to_device(&stereo, 2, 2, &mut out, 0), 2);
        assert_eq!(out, [0.1, 0.2, 0.3, 0.4]);
        let mut mono = [0.0f32; 2];
        assert_eq!(interleave_to_device(&stereo, 2, 1, &mut mono, 0), 2);
        assert!((mono[0] - 0.15).abs() < 1e-6 && (mono[1] - 0.35).abs() < 1e-6);
    }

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
    fn send_wav_rejects_out_of_range_rate() {
        let mut a = Transport::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), 21).unwrap();
        let wav = write_wav(&[0i16; 100], 1, 4_000);
        let err = send_wav(&mut a, &wav).unwrap_err();
        assert!(err.to_string().contains("out of range"), "{err}");
        let wav = write_wav(&[0i16; 100], 1, 1_000_000);
        let err = send_wav(&mut a, &wav).unwrap_err();
        assert!(err.to_string().contains("out of range"), "{err}");
    }

    #[test]
    fn receive_wav_rejects_huge_frame_count() {
        let mut b = Transport::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), 22).unwrap();
        let err = receive_wav(
            &mut b,
            LatencyProfile::LanCable,
            10_000_000,
            -1.0,
            100.0,
            48_000,
        )
        .unwrap_err();
        assert!(err.to_string().contains("exceeds the limit"), "{err}");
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
