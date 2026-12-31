//! CalmStream CLI — see `spec/SPEC.md` for the contract this binary must meet.
//!
//! `dsp` and `guard` run the `calmstream-dsp` protection chain over a PCM WAV
//! file and report what it did. `send`/`recv` relay audio over UDP (WAV file
//! loopback or audio devices) through Opus and the protection chain.

use std::process::ExitCode;

use calmstream_dsp::Chain;

const USAGE: &str = "usage: calmstream dsp <in.wav> <out.wav> [--ceiling dBTP] [--volume pct] [--json]\n\
                     calmstream guard <in.wav> <out.wav> [--ceiling dBTP] [--volume pct] [--json]\n\
                     calmstream send <in.wav> <ip:port> [--session N] [--frames N] [--bench]\n\
                     calmstream send --device <name|monitor> <ip:port> [--seconds S] [--session N] [--bitrate kbps] [--virtual]\n\
                     calmstream recv <out.wav> <ip:port> [--frames N] [--ceiling dBTP] [--volume pct] [--profile lan|wifi] [--rate HZ] [--bench]\n\
                     calmstream recv --device <name> <bind:ip:port> [--seconds S] [--ceiling dBTP] [--volume pct] [--profile lan|wifi] [--rate HZ] [--no-stats]\n\
                     calmstream devices\n\
                     calmstream config [--init] [--config <path>]\n\
                     calmstream virtual [setup|teardown|cleanup]\n\
                     calmstream --version";

fn main() -> ExitCode {
    calmstream_engine::interrupt::install();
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
        "devices" => run_devices(&args[1..]),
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
            while !calmstream_engine::interrupt::requested() {
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            drop(devices);
            Ok(())
        }
        other => Err(format!(
            "unknown virtual action `{other}` (expected setup|teardown|cleanup)"
        )),
    }
}

/// `calmstream config [--init] [--config <path>]` — show (or create) the
/// config file.
fn run_config(args: &[String]) -> Result<(), String> {
    use calmstream_engine::config;
    let path = if let Some(i) = args.iter().position(|a| a == "--config") {
        std::path::PathBuf::from(args.get(i + 1).ok_or("--config needs a value")?)
    } else {
        config::config_path()
    };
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

/// `calmstream devices` — list input/output devices on the default host.
fn run_devices(args: &[String]) -> Result<(), String> {
    use calmstream_engine::device;
    if !args.is_empty() {
        return Err(format!(
            "usage: calmstream devices (got: {})",
            args.join(" ")
        ));
    }
    let inputs = device::list_input_devices().map_err(|e| e.to_string())?;
    let outputs = device::list_output_devices().map_err(|e| e.to_string())?;
    println!("input devices:");
    for d in &inputs {
        println!(
            "  {}{}",
            d.name,
            if d.is_default { " (default)" } else { "" }
        );
    }
    println!("output devices:");
    for d in &outputs {
        println!(
            "  {}{}",
            d.name,
            if d.is_default { " (default)" } else { "" }
        );
    }
    Ok(())
}

/// Load `config.json` (or `--config <path>`) and return it with warnings
/// printed to stderr. Missing file yields defaults; nothing is written.
fn load_cli_config(args: &[String]) -> Result<calmstream_engine::config::Config, String> {
    use calmstream_engine::config;
    let path = if let Some(i) = args.iter().position(|a| a == "--config") {
        std::path::PathBuf::from(args.get(i + 1).ok_or("--config needs a value")?)
    } else {
        config::config_path()
    };
    let (cfg, report) = config::load(&path).map_err(|e| e.to_string())?;
    for w in &report.warnings {
        eprintln!("warning: {w}");
    }
    Ok(cfg)
}

/// `calmstream send <in.wav> <ip:port> [--session N] [--frames N] [--bench]`
/// `calmstream send --device <name|monitor> <ip:port> [--seconds S] [--session N] [--bitrate kbps] [--virtual]`
///
/// WAV mode sends a 16-bit PCM WAV as 10 ms Opus frames over UDP; device mode
/// captures from a cpal input device (e.g. `monitor` for the CalmStream
/// virtual sink) and streams at real-time pace.
fn run_send(args: &[String]) -> Result<(), String> {
    use calmstream_engine::transport::Transport;

    let cfg = load_cli_config(args)?;
    let mut pos = Vec::new();
    let mut session = cfg.session;
    let mut device: Option<String> = cfg.device_name.clone();
    let mut seconds: Option<f64> = None;
    let mut bitrate = cfg.bitrate_kbps;
    let mut virtual_device = cfg.virtual_device;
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
                let n: usize = args
                    .get(i)
                    .ok_or("--frames needs a value")?
                    .parse()
                    .map_err(|_| "bad --frames")?;
                if n == 0 || n > 6_000 {
                    return Err(format!("--frames out of range 1..6000: {n}"));
                }
            }
            "--device" => {
                i += 1;
                device = Some(args.get(i).ok_or("--device needs a value")?.clone());
            }
            "--seconds" => {
                i += 1;
                let v: f64 = args
                    .get(i)
                    .ok_or("--seconds needs a value")?
                    .parse()
                    .map_err(|_| "bad --seconds")?;
                if !v.is_finite() || v <= 0.0 {
                    return Err(format!("--seconds must be positive: {v}"));
                }
                seconds = Some(v);
            }
            "--bitrate" => {
                i += 1;
                bitrate = args
                    .get(i)
                    .ok_or("--bitrate needs a value")?
                    .parse()
                    .map_err(|_| "bad --bitrate")?;
                use calmstream_engine::codec::{MAX_BITRATE_KBPS, MIN_BITRATE_KBPS};
                if !(MIN_BITRATE_KBPS..=MAX_BITRATE_KBPS).contains(&bitrate) {
                    return Err(format!(
                        "--bitrate out of range {MIN_BITRATE_KBPS}..{MAX_BITRATE_KBPS}: {bitrate}"
                    ));
                }
            }
            "--virtual" => virtual_device = true,
            "--config" => {
                i += 1;
                if args.get(i).is_none() {
                    return Err("--config needs a value".into());
                }
            }
            "--bench" => {}
            a => pos.push(a.to_string()),
        }
        i += 1;
    }
    if device.is_none() && (seconds.is_some() || args.iter().any(|a| a == "--bitrate")) {
        return Err("--seconds and --bitrate require --device".into());
    }
    if device.is_none() && virtual_device {
        return Err("--virtual requires --device".into());
    }
    let addr_owned: String = if device.is_some() {
        match pos.as_slice() {
            [addr] => addr.clone(),
            [] => cfg
                .peer
                .clone()
                .ok_or("usage: calmstream send --device <name|monitor> <ip:port>")?,
            _ => return Err("usage: calmstream send --device <name|monitor> <ip:port>".into()),
        }
    } else {
        match pos.as_slice() {
            [_, addr] => addr.clone(),
            [wav] => {
                let addr = cfg
                    .peer
                    .clone()
                    .ok_or("usage: calmstream send <in.wav> <ip:port>")?;
                // Keep `pos[0]` as the WAV path.
                let mut p = vec![wav.clone()];
                p.push(addr.clone());
                pos = p;
                addr
            }
            _ => {
                return Err(
                    "usage: calmstream send <in.wav> <ip:port> | send --device <name|monitor> <ip:port>"
                        .into(),
                );
            }
        }
    };
    let peer: std::net::SocketAddr = addr_owned
        .parse()
        .map_err(|e| format!("bad address: {e}"))?;
    let mut t =
        Transport::bind(([0, 0, 0, 0], 0).into(), session).map_err(|e| format!("bind: {e}"))?;
    t.set_peer(Some(peer));

    if let Some(dev) = device {
        let _virtual_guard = if virtual_device {
            Some(
                calmstream_engine::virtual_device::VirtualDevices::setup()
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        let t0 = std::time::Instant::now();
        let stats = calmstream_engine::pipeline::send_device(&mut t, Some(&dev), seconds, bitrate)
            .map_err(|e| e.to_string())?;
        let secs = t0.elapsed().as_secs_f64();
        let cpu = cpu_seconds();
        println!(
            "sent {} frames ({:.1}s, {} ch, {} Hz -> 48 kHz, bitrate {} kbps, cpu {:.3}s) to {peer}",
            stats.frames_sent, secs, stats.channels, stats.device_rate, stats.bitrate_kbps, cpu
        );
        return Ok(());
    }

    let wav = std::fs::read(&pos[0]).map_err(|e| format!("{}: {e}", pos[0]))?;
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

/// `calmstream recv <out.wav> <ip:port> [--frames N] [--ceiling dBTP] [--volume pct] [--profile lan|wifi] [--rate HZ] [--bench]`
/// `calmstream recv --device <name> <bind:ip:port> [--seconds S] [--ceiling dBTP] [--volume pct] [--profile lan|wifi] [--rate HZ] [--no-stats]`
///
/// WAV mode binds UDP, receives `frames` 10 ms frames, runs the DSP chain and
/// writes a 16-bit WAV. Device mode plays the protected stream on a cpal
/// output device at the device's native rate (resampled before the chain).
fn run_recv(args: &[String]) -> Result<(), String> {
    use calmstream_engine::jitter::LatencyProfile;
    use calmstream_engine::transport::Transport;

    let cfg = load_cli_config(args)?;
    let mut pos = Vec::new();
    let mut frames = 100usize;
    let mut ceiling = cfg.ceiling_dbtp;
    let mut volume = cfg.volume_pct;
    let mut profile = match cfg.profile {
        calmstream_engine::config::Profile::Wifi => LatencyProfile::WifiStable,
        calmstream_engine::config::Profile::Lan => LatencyProfile::LanCable,
    };
    let mut session = cfg.session;
    let mut rate_override: Option<u32> = None;
    let mut device: Option<String> = cfg.device_name.clone();
    let mut seconds: Option<f64> = None;
    let mut stats = true;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--rate" => {
                i += 1;
                let r: u32 = args
                    .get(i)
                    .ok_or("--rate needs a value")?
                    .parse()
                    .map_err(|_| "bad --rate")?;
                if !(8_000..=192_000).contains(&r) {
                    return Err(format!("--rate out of range 8000..192000: {r}"));
                }
                rate_override = Some(r);
            }
            "--frames" => {
                i += 1;
                frames = args
                    .get(i)
                    .ok_or("--frames needs a value")?
                    .parse()
                    .map_err(|_| "bad --frames")?;
                if frames == 0 || frames > 6_000 {
                    return Err(format!("--frames out of range 1..6000: {frames}"));
                }
            }
            "--ceiling" => {
                i += 1;
                ceiling = args
                    .get(i)
                    .ok_or("--ceiling needs a value")?
                    .parse()
                    .map_err(|_| "bad --ceiling")?;
                if !(-6.0..=0.0).contains(&ceiling) {
                    return Err(format!("--ceiling out of range -6.0..0.0: {ceiling}"));
                }
            }
            "--volume" => {
                i += 1;
                volume = args
                    .get(i)
                    .ok_or("--volume needs a value")?
                    .parse()
                    .map_err(|_| "bad --volume")?;
                if !(0.0..=150.0).contains(&volume) {
                    return Err(format!("--volume out of range 0..150: {volume}"));
                }
            }
            "--profile" => {
                i += 1;
                profile = match args.get(i).map(String::as_str) {
                    Some("wifi") => LatencyProfile::WifiStable,
                    _ => LatencyProfile::LanCable,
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
            "--device" => {
                i += 1;
                device = Some(args.get(i).ok_or("--device needs a value")?.clone());
            }
            "--seconds" => {
                i += 1;
                let v: f64 = args
                    .get(i)
                    .ok_or("--seconds needs a value")?
                    .parse()
                    .map_err(|_| "bad --seconds")?;
                if !v.is_finite() || v <= 0.0 {
                    return Err(format!("--seconds must be positive: {v}"));
                }
                seconds = Some(v);
            }
            "--no-stats" => stats = false,
            "--config" => {
                i += 1;
                if args.get(i).is_none() {
                    return Err("--config needs a value".into());
                }
            }
            "--bench" => {}
            a => pos.push(a.to_string()),
        }
        i += 1;
    }
    if device.is_none() && args.iter().any(|a| a == "--no-stats") {
        return Err("--no-stats requires --device".into());
    }
    let addr_owned: String = if device.is_some() {
        match pos.as_slice() {
            [addr] => addr.clone(),
            [] => cfg
                .peer
                .clone()
                .ok_or("usage: calmstream recv --device <name> <bind:ip:port>")?,
            _ => return Err("usage: calmstream recv --device <name> <bind:ip:port>".into()),
        }
    } else {
        match pos.as_slice() {
            [_, addr] => addr.clone(),
            [wav] => {
                let addr = cfg
                    .peer
                    .clone()
                    .ok_or("usage: calmstream recv <out.wav> <ip:port>")?;
                let mut p = vec![wav.clone()];
                p.push(addr.clone());
                pos = p;
                addr
            }
            _ => {
                return Err(
                    "usage: calmstream recv <out.wav> <ip:port> | recv --device <name> <bind:ip:port>"
                        .into(),
                );
            }
        }
    };
    let bind: std::net::SocketAddr = addr_owned
        .parse()
        .map_err(|e| format!("bad address: {e}"))?;
    let mut t = Transport::bind(bind, session).map_err(|e| format!("bind: {e}"))?;

    if let Some(dev) = device {
        if args.iter().any(|a| a == "--bench") {
            return Err("--bench is only supported in WAV receive mode".into());
        }
        let t0 = std::time::Instant::now();
        let stats_out = calmstream_engine::pipeline::receive_device(
            &mut t,
            Some(&dev),
            calmstream_engine::pipeline::ReceiveOpts {
                profile,
                ceiling_dbtp: ceiling,
                volume_pct: volume,
                agc_enabled: cfg.agc_enabled,
                rate_override,
                max_seconds: seconds,
                stats,
            },
        )
        .map_err(|e| e.to_string())?;
        println!(
            "played {} frames at {} Hz on `{dev}` in {:.1}s (agc {:.1} dB, gr {:.2} dB, thermal {}, nan {}, peak {:.2} dBFS, truepeak {:.2} dBTP, loss {}‰)",
            stats_out.frames_out,
            stats_out.out_rate,
            t0.elapsed().as_secs_f64(),
            stats_out.agc_db,
            stats_out.gain_reduction_db,
            stats_out.thermal,
            stats_out.nan_sanitized,
            stats_out.peak_dbfs,
            stats_out.truepeak_dbtp,
            stats_out.loss_permille
        );
        return Ok(());
    }

    let out_rate = rate_override.unwrap_or(48_000);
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
