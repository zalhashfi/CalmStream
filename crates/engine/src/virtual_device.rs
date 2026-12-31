//! Virtual PulseAudio devices via `pactl`.
//!
//! Creates a null sink (`calmstream_output`, description "CalmStream Output")
//! that captures "system audio" and a virtual microphone pair (feed sink
//! `calmstream_mic_sink` + remap source `calmstream_mic`).
//!
//! Safety:
//! - always `Command::new("pactl").args([...])` — never a shell (`sh -c`);
//! - every argument we pass is generated from a fixed allowlist of names and
//!   characters (no user-supplied strings);
//! - orphan modules left by a previous `SIGKILL` (`calmstream_*`) are adopted
//!   and removed at startup via `pactl list short modules`;
//! - modules created here are unloaded on teardown (and `Drop` attempts a
//!   best-effort unload).

use std::process::Command;

/// Sink that receives the system audio to be captured.
pub const OUTPUT_SINK: &str = "calmstream_output";
/// Description of the output sink.
///
/// The sink description would ideally be "CalmStream Output", but PulseAudio
/// 16.1 modargs split
/// `sink_properties` on whitespace, so a space in the description cannot be
/// passed through `pactl load-module` (verified: quoted/escaped forms all
/// fail with "Module initialization failed"). Underscore is the closest
/// faithful value; UI layers display the sink name anyway.
pub const OUTPUT_DESC: &str = "CalmStream_Output";
/// Feed sink whose monitor is the virtual microphone.
pub const MIC_SINK: &str = "calmstream_mic_sink";
/// Remapped source exposed as a microphone.
pub const MIC_SOURCE: &str = "calmstream_mic";

/// Prefix for every module we own.
pub const OWN_PREFIX: &str = "calmstream_";

/// Why a `pactl` operation failed.
#[derive(Debug)]
pub enum VirtualError {
    /// `pactl` is not on PATH.
    NoPactl,
    /// `pactl` exited non-zero.
    Pactl(String),
    /// A name failed the allowlist check.
    BadName(String),
}

impl std::fmt::Display for VirtualError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoPactl => write!(f, "pactl not found on PATH"),
            Self::Pactl(e) => write!(f, "pactl failed: {e}"),
            Self::BadName(n) => write!(f, "device name not in allowlist: {n}"),
        }
    }
}

impl std::error::Error for VirtualError {}

/// Only `[A-Za-z0-9_.-]` and no leading dash: no shell metacharacters, no
/// option injection.
fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('-')
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
}

fn run(args: &[&str]) -> Result<String, VirtualError> {
    let out = Command::new("pactl")
        .args(args)
        .output()
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => VirtualError::NoPactl,
            _ => VirtualError::Pactl(e.to_string()),
        })?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(VirtualError::Pactl(err));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Parse `pactl list short modules` output into `(id, args)` pairs.
fn parse_modules(text: &str) -> Vec<(u32, String)> {
    let mut out = Vec::new();
    for line in text.lines() {
        let mut it = line.split('\t');
        let Some(id) = it.next().and_then(|s| s.trim().parse::<u32>().ok()) else {
            continue;
        };
        // Columns: id, name, argument (argument is the rest of the line).
        let _name = it.next().unwrap_or("");
        let args = it.collect::<Vec<_>>().join("\t");
        out.push((id, args));
    }
    out
}

/// Whether a module's arguments belong to us (`sink_name=calmstream_*` or
/// `source_name=calmstream_*`).
fn is_ours(args: &str) -> bool {
    let owned = format!("={OWN_PREFIX}");
    args.split_whitespace().any(|kv| {
        (kv.starts_with("sink_name=") || kv.starts_with("source_name=")) && kv.contains(&owned)
    })
}

/// Remove every orphan `calmstream_*` module (from a previous `SIGKILL`).
/// Returns how many were unloaded.
pub fn cleanup_orphans() -> Result<usize, VirtualError> {
    let text = run(&["list", "short", "modules"])?;
    let mut removed = 0;
    for (id, args) in parse_modules(&text) {
        if is_ours(&args) {
            run(&["unload-module", &id.to_string()])?;
            removed += 1;
        }
    }
    Ok(removed)
}

/// Modules we created; unloading happens in [`VirtualDevices::teardown`].
#[derive(Debug)]
pub struct VirtualDevices {
    ids: Vec<String>,
}

impl VirtualDevices {
    /// Create the null sink and the virtual microphone pair.
    ///
    /// Orphans are removed first so the device names are free.
    pub fn setup() -> Result<Self, VirtualError> {
        for name in [OUTPUT_SINK, MIC_SINK, MIC_SOURCE] {
            if !valid_name(name) {
                return Err(VirtualError::BadName(name.into()));
            }
        }
        let _ = cleanup_orphans()?;
        let mut ids = Vec::new();

        let desc_arg = format!("sink_properties=device.description={OUTPUT_DESC}");
        let out_id = run(&[
            "load-module",
            "module-null-sink",
            &format!("sink_name={OUTPUT_SINK}"),
            &desc_arg,
        ])?;
        ids.push(out_id.trim().to_string());

        let mic_id = run(&[
            "load-module",
            "module-null-sink",
            &format!("sink_name={MIC_SINK}"),
        ])?;
        ids.push(mic_id.trim().to_string());

        let remap_id = run(&[
            "load-module",
            "module-remap-source",
            &format!("master={MIC_SINK}.monitor"),
            &format!("source_name={MIC_SOURCE}"),
        ])?;
        ids.push(remap_id.trim().to_string());

        Ok(Self { ids })
    }

    /// Module ids created by this instance.
    pub fn module_ids(&self) -> &[String] {
        &self.ids
    }

    /// Unload the modules we created (idempotent, ignores already-unloaded).
    pub fn teardown(mut self) {
        self.unload_all();
    }

    fn unload_all(&mut self) {
        for id in self.ids.drain(..) {
            let _ = run(&["unload-module", &id]);
        }
    }
}

impl Drop for VirtualDevices {
    fn drop(&mut self) {
        // Best effort: a crash leaves orphans, which setup() cleans up.
        self.unload_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowlist_rejects_injection_attempts() {
        assert!(valid_name("calmstream_output"));
        assert!(valid_name("calmstream_mic_sink"));
        assert!(!valid_name("calmstream; rm -rf /"));
        assert!(!valid_name("$(whoami)"));
        assert!(!valid_name("-sink"));
        assert!(!valid_name(""));
        assert!(!valid_name(&"a".repeat(65)));
    }

    #[test]
    fn parse_modules_handles_pactl_output() {
        let text = "0\tmodule-native-protocol-unix\t\n\
                    1\tmodule-null-sink\tsink_name=calmstream_output sink_properties=device.description=CalmStream_Output\n\
                    2\tmodule-remap-source\tmaster=calmstream_mic_sink.monitor source_name=calmstream_mic\n";
        let mods = parse_modules(text);
        assert_eq!(mods.len(), 3);
        assert_eq!(mods[0].0, 0);
        assert!(is_ours(&mods[1].1));
        assert!(is_ours(&mods[2].1));
        assert!(!is_ours(&mods[0].1));
    }

    #[test]
    fn is_ours_matches_only_our_prefix() {
        assert!(is_ours("sink_name=calmstream_output"));
        assert!(is_ours("source_name=calmstream_mic"));
        assert!(!is_ours("sink_name=alsa_output.pci"));
        assert!(!is_ours("sink_name=other_calmstream_output"));
    }

    #[test]
    fn no_pactl_is_a_typed_error_not_a_panic() {
        // In an environment without pactl this returns NoPactl; with pactl
        // but no daemon it returns Pactl(..). Either way: no panic.
        let r = cleanup_orphans();
        assert!(
            matches!(
                r,
                Err(VirtualError::NoPactl) | Err(VirtualError::Pactl(_)) | Ok(_)
            ),
            "unexpected: {r:?}"
        );
    }
}
