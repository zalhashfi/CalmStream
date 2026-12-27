//! Audio device access via `cpal` 0.18: enumerate hosts/devices and build the
//! capture/output streams.
//!
//! On this host there is a `pulseaudio`/`pipewire` host available only when a
//! daemon is running; `list_hosts`/`list_devices` still work for diagnosis and
//! the stream builders return a typed [`AudioError`] instead of panicking when
//! the daemon is unreachable.

use cpal::traits::{DeviceTrait, HostTrait};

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
pub fn default_input_config() -> Result<(cpal::StreamConfig, cpal::SampleFormat), AudioError> {
    let dev = cpal::default_host()
        .default_input_device()
        .ok_or(AudioError::NoDefaultDevice)?;
    let supported = dev
        .default_input_config()
        .map_err(|e| AudioError::Cpal(e.to_string()))?;
    Ok((supported.config(), supported.sample_format()))
}

/// The default playback device's output config, if a daemon is running.
pub fn default_output_config() -> Result<(cpal::StreamConfig, cpal::SampleFormat), AudioError> {
    let dev = cpal::default_host()
        .default_output_device()
        .ok_or(AudioError::NoDefaultDevice)?;
    let supported = dev
        .default_output_config()
        .map_err(|e| AudioError::Cpal(e.to_string()))?;
    Ok((supported.config(), supported.sample_format()))
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
