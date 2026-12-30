//! Audio device access via `cpal` 0.18: enumerate hosts/devices and build the
//! capture/output streams.
//!
//! On this host there is a `pulseaudio`/`pipewire` host available only when a
//! daemon is running; `list_hosts`/`list_devices` still work for diagnosis and
//! the stream builders return a typed [`AudioError`] instead of panicking when
//! the daemon is unreachable.
//!
//! The stream callbacks are real-time safe: they only push/pop preallocated
//! [`rtrb`] SPSC ring buffers — no locks, no allocation, no logging.

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample, StreamConfig};

/// Frames per 10 ms chunk at 48 kHz (the transport frame size).
pub const CHUNK_FRAMES: usize = 480;
/// Ring capacity in 10 ms chunks (2 s of buffering).
pub const RING_CHUNKS: usize = 200;

/// Why a device operation failed.
#[derive(Debug)]
pub enum AudioError {
    /// No host on this platform.
    NoHost,
    /// The chosen host has no default device (usually: no daemon running).
    NoDefaultDevice,
    /// `cpal` rejected the setup.
    Cpal(String),
}

impl std::fmt::Display for AudioError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoHost => write!(f, "no audio host available"),
            Self::NoDefaultDevice => write!(f, "no default audio device (is the daemon running?)"),
            Self::Cpal(e) => write!(f, "audio error: {e}"),
        }
    }
}

impl std::error::Error for AudioError {}

/// A device summary (name + sample rate).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub name: String,
    pub is_default: bool,
}

/// Host names compiled in and available at runtime.
pub fn list_hosts() -> Vec<String> {
    cpal::available_hosts()
        .iter()
        .map(|h| h.name().to_string())
        .collect()
}

/// List input (capture) devices on the default host.
pub fn list_input_devices() -> Result<Vec<DeviceInfo>, AudioError> {
    let host = cpal::default_host();
    let default_name = host.default_input_device().map(|d| d.to_string());
    let devices = host
        .input_devices()
        .map_err(|e| AudioError::Cpal(e.to_string()))?;
    let mut out = Vec::new();
    for d in devices {
        let name = d.to_string();
        out.push(DeviceInfo {
            is_default: default_name.as_deref() == Some(name.as_str()),
            name,
        });
    }
    Ok(out)
}

/// List output (playback) devices on the default host.
pub fn list_output_devices() -> Result<Vec<DeviceInfo>, AudioError> {
    let host = cpal::default_host();
    let default_name = host.default_output_device().map(|d| d.to_string());
    let devices = host
        .output_devices()
        .map_err(|e| AudioError::Cpal(e.to_string()))?;
    let mut out = Vec::new();
    for d in devices {
        let name = d.to_string();
        out.push(DeviceInfo {
            is_default: default_name.as_deref() == Some(name.as_str()),
            name,
        });
    }
    Ok(out)
}

/// The default capture device's input config, if a daemon is running.
pub fn default_input_config() -> Result<(StreamConfig, SampleFormat), AudioError> {
    let dev = cpal::default_host()
        .default_input_device()
        .ok_or(AudioError::NoDefaultDevice)?;
    let supported = dev
        .default_input_config()
        .map_err(|e| AudioError::Cpal(e.to_string()))?;
    Ok((supported.config(), supported.sample_format()))
}

/// The default playback device's output config, if a daemon is running.
pub fn default_output_config() -> Result<(StreamConfig, SampleFormat), AudioError> {
    let dev = cpal::default_host()
        .default_output_device()
        .ok_or(AudioError::NoDefaultDevice)?;
    let supported = dev
        .default_output_config()
        .map_err(|e| AudioError::Cpal(e.to_string()))?;
    Ok((supported.config(), supported.sample_format()))
}

/// Interleaved f32 chunks of exactly 10 ms × channels.
pub type Chunk = Vec<f32>;

/// Choose a device index from `names` for `query`.
///
/// Matching is case-insensitive: an exact match wins, then a substring match.
/// The shorthand `"monitor"` prefers the monitor of the CalmStream virtual
/// output sink (`Monitor of CalmStream_Output`), falling back to any monitor.
pub fn select_index(names: &[String], query: &str) -> Option<usize> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return None;
    }
    let lower: Vec<String> = names.iter().map(|n| n.to_ascii_lowercase()).collect();
    if q == "monitor" {
        let target = format!(
            "monitor of {}",
            crate::virtual_device::OUTPUT_DESC.to_ascii_lowercase()
        );
        if let Some(i) = lower.iter().position(|n| *n == target) {
            return Some(i);
        }
        return lower.iter().position(|n| n.contains("monitor"));
    }
    if let Some(i) = lower.iter().position(|n| *n == q) {
        return Some(i);
    }
    lower.iter().position(|n| n.contains(&q))
}

/// Find an input device matching `query` (see [`select_index`]).
pub fn find_input_device(query: &str) -> Result<cpal::Device, AudioError> {
    let host = cpal::default_host();
    let devices: Vec<cpal::Device> = host
        .input_devices()
        .map_err(|e| AudioError::Cpal(e.to_string()))?
        .collect();
    let names: Vec<String> = devices.iter().map(|d| d.to_string()).collect();
    let idx = select_index(&names, query).ok_or_else(|| {
        AudioError::Cpal(format!(
            "no input device matches `{query}` (available: {})",
            names.join(", ")
        ))
    })?;
    Ok(devices[idx].clone())
}

/// Find an output device matching `query` (see [`select_index`]).
pub fn find_output_device(query: &str) -> Result<cpal::Device, AudioError> {
    let host = cpal::default_host();
    let devices: Vec<cpal::Device> = host
        .output_devices()
        .map_err(|e| AudioError::Cpal(e.to_string()))?
        .collect();
    let names: Vec<String> = devices.iter().map(|d| d.to_string()).collect();
    let idx = select_index(&names, query).ok_or_else(|| {
        AudioError::Cpal(format!(
            "no output device matches `{query}` (available: {})",
            names.join(", ")
        ))
    })?;
    Ok(devices[idx].clone())
}

/// Open an input device (`query = None` → default) with its native rate.
///
/// The stream buffer is pinned to one 10 ms period: PulseAudio's default
/// buffer delivered chunks several seconds late, which made the jitter buffer
/// see an empty stream.
pub fn open_input(
    query: Option<&str>,
) -> Result<(cpal::Device, StreamConfig, SampleFormat), AudioError> {
    let dev = match query {
        Some(q) => find_input_device(q)?,
        None => cpal::default_host()
            .default_input_device()
            .ok_or(AudioError::NoDefaultDevice)?,
    };
    let supported = dev
        .default_input_config()
        .map_err(|e| AudioError::Cpal(e.to_string()))?;
    let mut cfg = supported.config();
    cfg.buffer_size = cpal::BufferSize::Fixed((cfg.sample_rate / 100).max(1));
    Ok((dev, cfg, supported.sample_format()))
}

/// Open an output device (`query = None` → default) with its native rate.
///
/// The stream buffer is pinned to one 10 ms period so playout does not add
/// seconds of latency.
pub fn open_output(
    query: Option<&str>,
) -> Result<(cpal::Device, StreamConfig, SampleFormat), AudioError> {
    let dev = match query {
        Some(q) => find_output_device(q)?,
        None => cpal::default_host()
            .default_output_device()
            .ok_or(AudioError::NoDefaultDevice)?,
    };
    let supported = dev
        .default_output_config()
        .map_err(|e| AudioError::Cpal(e.to_string()))?;
    let mut cfg = supported.config();
    cfg.buffer_size = cpal::BufferSize::Fixed((cfg.sample_rate / 100).max(1));
    Ok((dev, cfg, supported.sample_format()))
}

/// Convert one sample of any cpal format to f32.
#[inline]
fn to_f32<T: SizedSample + cpal::Sample>(s: T) -> f32
where
    f32: FromSample<T>,
{
    f32::from_sample(s)
}

/// Convert an f32 sample to the stream format.
#[inline]
fn from_f32<T>(s: f32) -> T
where
    T: SizedSample + cpal::Sample + FromSample<f32>,
{
    T::from_sample(s)
}

/// Build a capture stream that pushes fixed 10 ms chunks into `producer`.
///
/// `channels` is the interleaved channel count of `config`; the chunk size is
/// `CHUNK_FRAMES * channels`. The callback never allocates or locks: it fills
/// a stack scratch buffer and pushes full chunks into the SPSC ring.
pub fn build_capture_stream<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    channels: usize,
    mut producer: rtrb::Producer<f32>,
) -> Result<cpal::Stream, AudioError>
where
    T: SizedSample + Send + 'static + cpal::Sample,
    f32: FromSample<T>,
{
    // 10 ms chunk at the device's native rate (441 at 44.1 kHz, 480 at 48 kHz).
    let chunk_frames = (config.sample_rate / 100).max(1) as usize;
    let chunk_len = chunk_frames * channels;
    let mut scratch = vec![0.0f32; chunk_len];
    let mut filled = 0usize;
    let err_fn = |e| eprintln!("capture stream error: {e}");
    let stream = device
        .build_input_stream::<T, _, _>(
            *config,
            move |data: &[T], _: &cpal::InputCallbackInfo| {
                // Push complete 10 ms chunks; drop what does not fit (the
                // ring is sized for 2 s, so this only happens on a stall).
                let mut i = 0;
                while i < data.len() {
                    let take = (chunk_len - filled).min(data.len() - i);
                    for (k, &s) in data[i..i + take].iter().enumerate() {
                        scratch[filled + k] = to_f32(s);
                    }
                    filled += take;
                    i += take;
                    if filled == chunk_len {
                        if producer.slots() >= chunk_len {
                            for &v in &scratch[..] {
                                let _ = producer.push(v);
                            }
                        }
                        filled = 0;
                    }
                }
            },
            err_fn,
            None,
        )
        .map_err(|e| AudioError::Cpal(e.to_string()))?;
    stream.play().map_err(|e| AudioError::Cpal(e.to_string()))?;
    Ok(stream)
}

/// Build a playback stream that pulls 10 ms chunks from `consumer`.
///
/// When the ring is empty the callback writes silence (underrun); the count
/// is not tracked here (the consumer thread observes fill level).
pub fn build_output_stream<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    mut consumer: rtrb::Consumer<f32>,
) -> Result<cpal::Stream, AudioError>
where
    T: SizedSample + Send + 'static + cpal::Sample,
    T: FromSample<f32>,
{
    let err_fn = |e| eprintln!("output stream error: {e}");
    let stream = device
        .build_output_stream::<T, _, _>(
            *config,
            move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
                // One pop per output sample; when the ring runs dry the rest
                // of the buffer is silence (cpal pre-fills zero, we still
                // write it explicitly so a reused buffer cannot leak).
                let mut underrun = false;
                for s in data.iter_mut() {
                    if underrun {
                        *s = from_f32(0.0);
                        continue;
                    }
                    match consumer.pop() {
                        Ok(v) => *s = from_f32(v),
                        Err(_) => {
                            underrun = true;
                            *s = from_f32(0.0);
                        }
                    }
                }
            },
            err_fn,
            None,
        )
        .map_err(|e| AudioError::Cpal(e.to_string()))?;
    stream.play().map_err(|e| AudioError::Cpal(e.to_string()))?;
    Ok(stream)
}

/// Build a capture stream for the device's actual sample format, converting
/// every sample to f32 in the callback.
pub fn capture_stream(
    device: &cpal::Device,
    config: &StreamConfig,
    sample_format: SampleFormat,
    channels: usize,
    producer: rtrb::Producer<f32>,
) -> Result<cpal::Stream, AudioError> {
    match sample_format {
        SampleFormat::F32 => build_capture_stream::<f32>(device, config, channels, producer),
        SampleFormat::I16 => build_capture_stream::<i16>(device, config, channels, producer),
        SampleFormat::U16 => build_capture_stream::<u16>(device, config, channels, producer),
        SampleFormat::I32 => build_capture_stream::<i32>(device, config, channels, producer),
        other => Err(AudioError::Cpal(format!(
            "unsupported capture sample format {other:?}"
        ))),
    }
}

/// Build a playback stream for the device's actual sample format, converting
/// f32 samples to the device format in the callback.
pub fn output_stream(
    device: &cpal::Device,
    config: &StreamConfig,
    sample_format: SampleFormat,
    consumer: rtrb::Consumer<f32>,
) -> Result<cpal::Stream, AudioError> {
    match sample_format {
        SampleFormat::F32 => build_output_stream::<f32>(device, config, consumer),
        SampleFormat::I16 => build_output_stream::<i16>(device, config, consumer),
        SampleFormat::U16 => build_output_stream::<u16>(device, config, consumer),
        SampleFormat::I32 => build_output_stream::<i32>(device, config, consumer),
        other => Err(AudioError::Cpal(format!(
            "unsupported playback sample format {other:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_index_matches_exact_then_substring_case_insensitively() {
        let names = vec![
            "Monitor of CalmStream_Output".to_string(),
            "CalmStream_Output".to_string(),
            "Null Output".to_string(),
        ];
        // Exact match wins over substring.
        assert_eq!(select_index(&names, "CalmStream_Output"), Some(1));
        // Case-insensitive substring.
        assert_eq!(select_index(&names, "null"), Some(2));
        assert_eq!(select_index(&names, "calmstream_output"), Some(1));
        // `monitor` prefers the CalmStream output monitor.
        assert_eq!(select_index(&names, "monitor"), Some(0));
        // No match.
        assert_eq!(select_index(&names, "nope"), None);
        assert_eq!(select_index(&names, "  "), None);
    }

    #[test]
    fn select_index_monitor_falls_back_to_any_monitor() {
        let names = vec!["Speakers".to_string(), "Monitor of Speakers".to_string()];
        assert_eq!(select_index(&names, "monitor"), Some(1));
    }

    #[test]
    fn hosts_are_enumerated() {
        // Whatever the host has compiled in, the list call must not panic.
        let hosts = list_hosts();
        let _ = hosts.len();
    }

    #[test]
    fn device_listing_returns_typed_result_without_daemon() {
        // With no PulseAudio/PipeWire daemon, cpal either lists zero devices
        // or returns a typed error — never a panic.
        let r = list_input_devices();
        assert!(r.is_ok() || matches!(r, Err(AudioError::Cpal(_))));
    }

    /// Runs only when a daemon with a monitor source is present (the
    /// developer host); skips cleanly otherwise so CI stays hermetic.
    #[test]
    fn capture_stream_delivers_chunks_when_a_daemon_is_running() {
        let Ok((cfg, fmt)) = default_input_config() else {
            return; // no daemon: nothing to exercise
        };
        let host = cpal::default_host();
        let Ok(devices) = host.input_devices() else {
            return;
        };
        let Some(dev) = devices.into_iter().find(|d| {
            d.description()
                .map(|x| x.to_string().contains("CalmStream_Output"))
                .unwrap_or(false)
        }) else {
            return; // daemon without our null sink
        };
        let (prod, mut cons) = rtrb::RingBuffer::<f32>::new(480 * 2 * 10);
        let stream = capture_stream(&dev, &cfg, fmt, cfg.channels as usize, prod).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(400));
        drop(stream);
        let mut got = 0usize;
        while cons.pop().is_ok() {
            got += 1;
        }
        assert!(got > 0, "capture callback produced no samples");
    }
}
