//! CalmStream CLI — see `spec/SPEC.md` for the contract this binary must meet.
//!
//! `dsp` and `guard` run the `calmstream-dsp` protection chain over a PCM WAV
//! file and report what it did. `send`/`recv` (capture, Opus, UDP) land in the
//! M1 transport spike.

use std::process::ExitCode;

use calmstream_dsp::Chain;

const USAGE: &str = "usage: calmstream dsp <in.wav> <out.wav> [--ceiling dBTP] [--volume pct] [--json]\n\
                     calmstream guard <in.wav> <out.wav> [--ceiling dBTP] [--volume pct] [--json]\n\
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
