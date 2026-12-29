//! CalmStream CLI — see `spec/SPEC.md` for the contract this binary must meet.
//!
//! `dsp` and `guard` run the `calmstream-dsp` protection chain over a PCM WAV
//! file and report what it did. `send`/`recv` (capture, Opus, UDP) land in the
//! M1 transport spike.

use std::process::ExitCode;

use calmstream_dsp::Chain;

const USAGE: &str = "usage: calmstream dsp <in.wav> <out.wav> [--ceiling dBTP] [--volume pct] [--json]\n\
                     calmstream guard <in.wav> <out.wav> [--ceiling dBTP] [--volume pct] [--json]\n\
                     calmstream send <in.wav> <ip:port> [--session N] [--frames N] [--bench]\n\
                     calmstream recv <out.wav> <ip:port> [--frames N] [--ceiling dBTP] [--volume pct] [--profile lan|wifi] [--rate HZ] [--bench]\n\
                    calmstream config [--init]\n\
                    calmstream virtual [setup|teardown|cleanup]\n\
                     calmstream --version";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("calmstream: {e}");
            ExitCode::from(2)
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(format!("missing subcommand\n{USAGE}"));
    }
    match args[0].as_str() {
        "--version" | "-V" => {
            println!("calmstream {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "--help" | "-h" => {
            println!("{USAGE}");
            Ok(())
        }
        "dsp" | "guard" => run_harness(&args[0], &args[1..]),
        "send" => run_send(&args[1..]),
        "recv" => run_recv(&args[1..]),
        "config" => run_config(&args[1..]),
        "virtual" => run_virtual(&args[1..]),
        other => Err(format!("unknown subcommand `{other}`\n{USAGE}")),
    }
}

struct Options {
    input: String,
    output: String,
    ceiling: f32,
    volume: f32,
    json: bool,
    guard: bool,
}

fn parse_options(sub: &str, args: &[String]) -> Result<Options, String> {
    let mut positional = Vec::new();
    let mut ceiling = -1.0f32;
    let mut volume = 100.0f32;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json = true,
            "--ceiling" => {
                i += 1;
                let v = args.get(i).ok_or("--ceiling needs a value")?;
                ceiling = parse_f32(v, "--ceiling")?;
                if !(-6.0..=0.0).contains(&ceiling) {
                    return Err(format!("--ceiling out of range -6.0..0.0: {ceiling}"));
                }
            }
            "--volume" => {
                i += 1;
                let v = args.get(i).ok_or("--volume needs a value")?;
                volume = parse_f32(v, "--volume")?;
                if !(0.0..=150.0).contains(&volume) {
                    return Err(format!("--volume out of range 0..150: {volume}"));
                }
            }
            flag if flag.starts_with("--") => {
                return Err(format!("unknown flag `{flag}`\n{USAGE}"));
            }
            value => positional.push(value.to_string()),
        }
        i += 1;
    }
    if positional.len() != 2 {
        return Err(format!("{sub} needs <in.wav> <out.wav>\n{USAGE}"));
    }
    Ok(Options {
        input: positional[0].clone(),
        output: positional[1].clone(),
        ceiling,
        volume,
        json,
        guard: sub == "guard",
    })
}

fn parse_f32(v: &str, flag: &str) -> Result<f32, String> {
    let x: f32 = v
        .parse()
        .map_err(|_| format!("{flag}: not a number: {v}"))?;
    if !x.is_finite() {
        return Err(format!("{flag}: must be finite: {v}"));
    }
    Ok(x)
}

fn run_harness(sub: &str, args: &[String]) -> Result<(), String> {
    let opts = parse_options(sub, args)?;
    let wav = wav::read(&opts.input)?;
    if wav.sample_rate != 48_000 {
        return Err(format!(
            "unsupported sample rate {} Hz (only 48000 supported)",
            wav.sample_rate
        ));
    }
    if wav.channels == 0 || wav.channels > 2 {
        return Err(format!("unsupported channel count {}", wav.channels));
    }
    let mut samples = wav.samples;

    let mut chain = Chain::new(wav.sample_rate, wav.channels, opts.ceiling, opts.volume);
    if opts.guard {
        // Hostile conditions the chain must survive: a DC offset, and a
        // non-finite sample every 16000th (every third 10 ms frame).
        for (i, s) in samples.iter_mut().enumerate() {
            *s = (*s + 0.25).clamp(-1.0, 1.0);
            match i % 16_000 {
                0 => *s = f32::NAN,
                8_000 => *s = f32::INFINITY,
                12_000 => *s = f32::NEG_INFINITY,
                _ => {}
            }
        }
    }
    chain.process_block(&mut samples);
    let t = chain.telemetry();
    wav::write(&opts.output, wav.sample_rate, wav.channels, &samples)?;

    let peak = round2(t.peak_dbfs);
    let truepeak = round2(t.truepeak_dbtp);
    let gr = round2(t.gain_reduction_db);
    let dc = round2(t.dc_dbfs);
    if opts.json {
        println!(
            "{{\"peak_dbfs\":{peak:.2},\"truepeak_dbtp\":{truepeak:.2},\"gain_reduction_db\":{gr:.2},\"nan_sanitized\":{},\"dc_dbfs\":{dc:.2},\"thermal_guard_active\":{}}}",
            t.nan_sanitized, t.thermal_guard_active
        );
    } else {
        println!(
            "ok peak={peak:.2} truepeak={truepeak:.2} gr={gr:.2} nan={} dc={dc:.2} thermal={}",
            t.nan_sanitized, t.thermal_guard_active
        );
    }
    Ok(())
}

fn round2(x: f32) -> f32 {
    (x * 100.0).round() / 100.0
}

mod wav {
    use std::fs::File;
    use std::io::{Read, Write};

    pub struct Wav {
        pub sample_rate: u32,
        pub channels: usize,
        pub samples: Vec<f32>,
    }

    fn u16le(b: &[u8], off: usize) -> u16 {
        u16::from_le_bytes([b[off], b[off + 1]])
    }

    fn u32le(b: &[u8], off: usize) -> u32 {
        u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
    }

    pub fn read(path: &str) -> Result<Wav, String> {
        let mut bytes = Vec::new();
        File::open(path)
            .and_then(|mut f| f.read_to_end(&mut bytes))
            .map_err(|e| format!("{path}: {e}"))?;
        if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            return Err(format!("{path}: not a RIFF/WAVE file"));
        }
        let mut pos = 12usize;
        let mut fmt: Option<(u16, u16, u32, u16)> = None; // (format, channels, rate, bits)
        let mut data: Option<&[u8]> = None;
        while pos + 8 <= bytes.len() {
            let id = &bytes[pos..pos + 4];
            let size = u32le(&bytes, pos + 4) as usize;
            let body = pos + 8;
            let end = body
                .checked_add(size)
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| {
                    format!("{path}: truncated chunk `{}`", String::from_utf8_lossy(id))
                })?;
            match id {
                b"fmt " => {
                    if size < 16 {
                        return Err(format!("{path}: short fmt chunk"));
                    }
                    let format = u16le(&bytes, body);
                    let channels = u16le(&bytes, body + 2);
                    let rate = u32le(&bytes, body + 4);
                    let bits = u16le(&bytes, body + 14);
                    fmt = Some((format, channels, rate, bits));
                }
                b"data" => data = Some(&bytes[body..end]),
                _ => {}
            }
            pos = end + (size & 1);
        }
        let (format, channels, rate, bits) =
            fmt.ok_or_else(|| format!("{path}: missing fmt chunk"))?;
        let data = data.ok_or_else(|| format!("{path}: missing data chunk"))?;
        if format != 1 {
            return Err(format!(
                "{path}: unsupported WAV format {format} (PCM only)"
            ));
        }
        if bits != 16 {
            return Err(format!(
                "{path}: unsupported bit depth {bits} (16-bit only)"
            ));
        }
        if channels == 0 {
            return Err(format!("{path}: zero channels"));
        }
        let channels = channels as usize;
        let frames = data.len() / (2 * channels);
        let mut samples = Vec::with_capacity(frames * channels);
        for i in 0..frames * channels {
            let s = i16::from_le_bytes([data[i * 2], data[i * 2 + 1]]);
            samples.push(s as f32 / 32768.0);
        }
        Ok(Wav {
            sample_rate: rate,
            channels,
            samples,
        })
    }

    pub fn write(
        path: &str,
        sample_rate: u32,
        channels: usize,
        samples: &[f32],
    ) -> Result<(), String> {
        let mut data = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            data.extend_from_slice(&v.to_le_bytes());
        }
        let mut out = Vec::with_capacity(44 + data.len());
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((36 + data.len()) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&(channels as u16).to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&(sample_rate * channels as u32 * 2).to_le_bytes());
        out.extend_from_slice(&((channels * 2) as u16).to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&data);
        File::create(path)
            .and_then(|mut f| f.write_all(&out))
            .map_err(|e| format!("{path}: {e}"))
    }
}

/// `calmstream virtual [setup|teardown|cleanup]` — manage the PulseAudio
/// virtual devices (`calmstream_output`, `calmstream_mic_sink`, `calmstream_mic`).
///
/// `setup` creates the devices and keeps them for the lifetime of this
/// process (unloaded on exit); `cleanup` removes orphans from a previous
/// crash; `teardown` is an alias for cleanup.
fn run_virtual(args: &[String]) -> Result<(), String> {
    use calmstream_engine::virtual_device as vd;
    match args.first().map(String::as_str).unwrap_or("setup") {
        "cleanup" | "teardown" => {
            let n = vd::cleanup_orphans().map_err(|e| e.to_string())?;
            println!("removed {n} orphan module(s)");
            Ok(())
        }
        "setup" => {
            let devices = vd::VirtualDevices::setup().map_err(|e| e.to_string())?;
            println!(
                "created virtual devices: sink {} (monitor for system audio), mic {} -> {}",
                vd::OUTPUT_SINK,
                vd::MIC_SINK,
                vd::MIC_SOURCE
            );
            println!("modules: {:?}", devices.module_ids());
            println!("press Ctrl-C to unload them");
            // Hold the devices until interrupted; Drop unloads them.
            loop {
                std::thread::sleep(std::time::Duration::from_secs(60));
            }
        }
        other => Err(format!(
            "unknown virtual action `{other}` (expected setup|teardown|cleanup)"
        )),
    }
}

/// `calmstream config [--init]` — show (or create) the config file.
fn run_config(args: &[String]) -> Result<(), String> {
    use calmstream_engine::config;
    let path = config::config_path();
    if args.iter().any(|a| a == "--init") {
        let (cfg, report) = config::load(&path).map_err(|e| e.to_string())?;
        config::save(&path, &cfg).map_err(|e| e.to_string())?;
        for w in &report.warnings {
            eprintln!("warning: {w}");
        }
        println!("wrote {}", path.display());
        return Ok(());
    }
    let (cfg, report) = config::load(&path).map_err(|e| e.to_string())?;
    for w in &report.warnings {
        eprintln!("warning: {w}");
    }
    println!("path: {}", path.display());
    println!(
        "{}",
        serde_json::to_string_pretty(&cfg).map_err(|e| e.to_string())?
    );
    Ok(())
}

/// `calmstream send <in.wav> <ip:port> [--session N] [--frames N]`
///
/// Sends a 48 kHz 16-bit WAV as 10 ms Opus frames over UDP (loopback mode).
fn run_send(args: &[String]) -> Result<(), String> {
    let mut pos = Vec::new();
    let mut session = 0xCA15u32;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--session" => {
                i += 1;
                session = args
                    .get(i)
                    .ok_or("--session needs a value")?
                    .parse()
                    .map_err(|_| "bad --session")?;
            }
            "--frames" => {
                i += 1;
                let _: usize = args
                    .get(i)
                    .ok_or("--frames needs a value")?
                    .parse()
                    .map_err(|_| "bad --frames")?;
            }
            "--bench" => {}
            a => pos.push(a.to_string()),
        }
        i += 1;
    }
    if pos.len() != 2 {
        return Err("usage: calmstream send <in.wav> <ip:port>".into());
    }
    let peer: std::net::SocketAddr = pos[1].parse().map_err(|e| format!("bad address: {e}"))?;
    let wav = std::fs::read(&pos[0]).map_err(|e| format!("{}: {e}", pos[0]))?;
    let mut t = calmstream_engine::transport::Transport::bind(([0, 0, 0, 0], 0).into(), session)
        .map_err(|e| format!("bind: {e}"))?;
    t.set_peer(Some(peer));
    let bench = args.iter().any(|a| a == "--bench");
    let t0 = std::time::Instant::now();
    let (channels, rate, sent) =
        calmstream_engine::pipeline::send_wav(&mut t, &wav).map_err(|e| e.to_string())?;
    println!("sent {sent} frames ({channels} ch, {rate} Hz) to {peer}");
    if bench {
        let secs = t0.elapsed().as_secs_f64();
        let audio_s = sent as f64 * 0.010;
        let cpu = cpu_seconds();
        println!(
            "bench: {sent} frames, audio {audio_s:.2}s, wall {secs:.2}s, cpu {:.3}s ({:.1}% of 1 core, {:.1}x realtime)",
            cpu,
            if secs > 0.0 { cpu / secs * 100.0 } else { 0.0 },
            if secs > 0.0 { audio_s / secs } else { 0.0 }
        );
    }
    Ok(())
}

/// Process CPU time (user + system) of this process in seconds.
fn cpu_seconds() -> f64 {
    // /proc/self/stat fields 14 (utime) and 15 (stime) in clock ticks.
    let Ok(text) = std::fs::read_to_string("/proc/self/stat") else {
        return 0.0;
    };
    // comm may contain spaces/parens: split after the last ')'.
    let Some(rest) = text.rsplit(')').next() else {
        return 0.0;
    };
    let fields: Vec<&str> = rest.split_whitespace().collect();
    let ticks_per_sec = 100.0; // USER_HZ on Linux x86_64
    let utime: f64 = fields.get(11).and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let stime: f64 = fields.get(12).and_then(|s| s.parse().ok()).unwrap_or(0.0);
    (utime + stime) / ticks_per_sec
}

/// `calmstream recv <out.wav> <ip:port> [--frames N] [--ceiling dBTP] [--volume pct] [--profile lan|wifi]`
///
/// Binds UDP, receives `frames` 10 ms frames, runs the DSP chain and writes a
/// 16-bit WAV (loopback mode; the audio-device path uses cpal when a daemon
/// is available).
fn run_recv(args: &[String]) -> Result<(), String> {
    let mut pos = Vec::new();
    let mut frames = 100usize;
    let mut ceiling = -1.0f32;
    let mut volume = 100.0f32;
    let mut profile = calmstream_engine::jitter::LatencyProfile::LanCable;
    let mut session = 0xCA15u32;
    let mut out_rate = 48_000u32;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--rate" => {
                i += 1;
                out_rate = args
                    .get(i)
                    .ok_or("--rate needs a value")?
                    .parse()
                    .map_err(|_| "bad --rate")?;
                if !(8_000..=192_000).contains(&out_rate) {
                    return Err(format!("--rate out of range 8000..192000: {out_rate}"));
                }
            }
            "--frames" => {
                i += 1;
                frames = args
                    .get(i)
                    .ok_or("--frames needs a value")?
                    .parse()
                    .map_err(|_| "bad --frames")?;
            }
            "--ceiling" => {
                i += 1;
                ceiling = args
                    .get(i)
                    .ok_or("--ceiling needs a value")?
                    .parse()
                    .map_err(|_| "bad --ceiling")?;
            }
            "--volume" => {
                i += 1;
                volume = args
                    .get(i)
                    .ok_or("--volume needs a value")?
                    .parse()
                    .map_err(|_| "bad --volume")?;
            }
            "--profile" => {
                i += 1;
                profile = match args.get(i).map(String::as_str) {
                    Some("wifi") => calmstream_engine::jitter::LatencyProfile::WifiStable,
                    _ => calmstream_engine::jitter::LatencyProfile::LanCable,
                };
            }
            "--session" => {
                i += 1;
                session = args
                    .get(i)
                    .ok_or("--session needs a value")?
                    .parse()
                    .map_err(|_| "bad --session")?;
            }
            "--bench" => {}
            a => pos.push(a.to_string()),
        }
        i += 1;
    }
    if pos.len() != 2 {
        return Err("usage: calmstream recv <out.wav> <ip:port>".into());
    }
    let bind: std::net::SocketAddr = pos[1].parse().map_err(|e| format!("bad address: {e}"))?;
    let mut t = calmstream_engine::transport::Transport::bind(bind, session)
        .map_err(|e| format!("bind: {e}"))?;
    let bench = args.iter().any(|a| a == "--bench");
    let t0 = std::time::Instant::now();
    let wav = calmstream_engine::pipeline::receive_wav(
        &mut t, profile, frames, ceiling, volume, out_rate,
    )
    .map_err(|e| e.to_string())?;
    std::fs::write(&pos[0], wav).map_err(|e| format!("{}: {e}", pos[0]))?;
    println!("received {frames} frames at {out_rate} Hz -> {}", pos[0]);
    if bench {
        let secs = t0.elapsed().as_secs_f64();
        let audio_s = frames as f64 * 0.010;
        let cpu = cpu_seconds();
        println!(
            "bench: {frames} frames, audio {audio_s:.2}s, wall {secs:.2}s, cpu {:.3}s ({:.1}% of 1 core)",
            cpu,
            if secs > 0.0 { cpu / secs * 100.0 } else { 0.0 }
        );
    }
    Ok(())
}
