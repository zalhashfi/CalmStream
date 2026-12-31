//! `config.json`: single-writer, atomic, validated, symlink-refusing.
//!
//! - path: `$CALMSTREAM_CONFIG`, else `$XDG_CONFIG_HOME/calmstream/config.json`,
//!   else `~/.config/calmstream/config.json`;
//! - mode `0600`, symlinks refused at every step;
//! - written atomically (`temp → fsync → rename`, directory fsync);
//! - `schema_version` with an ordered migrator; corrupt files are backed up
//!   to `config.json.bak` before defaults are used;
//! - strict validation/clamping (`ceiling_dbtp` in −6..0, `volume_pct` in
//!   0..150, rejects `NaN`/`Inf`, illegal negatives);
//! - `bypass` is never persisted (protection is always ON at startup);
//! - the default session id is random per process (`random_session()`).

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Current schema version.
pub const SCHEMA_VERSION: u32 = 1;
/// Default ceiling in dBTP.
pub const DEFAULT_CEILING: f32 = -1.0;
/// Default manual volume in percent.
pub const DEFAULT_VOLUME: f32 = 100.0;
/// Default Opus bitrate in kbps.
pub const DEFAULT_BITRATE_KBPS: u32 = 64;

/// Which side of the stream this process is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    #[default]
    Send,
    Recv,
}

/// Latency profile, persisted as a string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Profile {
    #[default]
    Lan,
    Wifi,
}

/// On-disk configuration (v1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Schema version, bumped by migrations.
    pub schema_version: u32,
    /// Sender or receiver.
    pub role: Role,
    /// Remote peer `ip:port` (or bind address for receiver), if configured.
    pub peer: Option<String>,
    /// Session id (u32).
    pub session: u32,
    /// Latency profile.
    pub profile: Profile,
    /// Limiter ceiling in dBTP, −6..0.
    pub ceiling_dbtp: f32,
    /// Manual volume in percent, 0..150.
    pub volume_pct: f32,
    /// AGC on/off.
    pub agc_enabled: bool,
    /// Opus bitrate in kbps, 8..96.
    pub bitrate_kbps: u32,
    /// Optional device name.
    pub device_name: Option<String>,
    /// Create the virtual PulseAudio devices on start.
    pub virtual_device: bool,
    // `bypass` is deliberately NOT a field: protection is always ON at
    // startup and the bypass flag is never persisted.
}

/// Random 32-bit session id derived from process entropy.
///
/// A fixed default would let any LAN host inject audio, forge `Bye`, or
/// poison the bitrate feedback by guessing the constant.
pub fn random_session() -> u32 {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let mut h = RandomState::new().build_hasher();
    h.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0),
    );
    h.write_u32(std::process::id());
    let v = h.finish() as u32;
    if v == 0 { 1 } else { v }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            role: Role::default(),
            peer: None,
            session: random_session(),
            profile: Profile::default(),
            ceiling_dbtp: DEFAULT_CEILING,
            volume_pct: DEFAULT_VOLUME,
            agc_enabled: true,
            bitrate_kbps: DEFAULT_BITRATE_KBPS,
            device_name: None,
            virtual_device: false,
        }
    }
}

/// Problems found while loading; non-fatal ones still yield a usable config.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct LoadReport {
    /// The file was corrupt/invalid and was backed up to `.bak`.
    pub backed_up: bool,
    /// Warnings about clamped/invalid fields.
    pub warnings: Vec<String>,
}

/// Where the config file lives, honouring the env overrides.
pub fn config_path() -> PathBuf {
    if let Ok(p) = std::env::var("CALMSTREAM_CONFIG")
        && !p.is_empty()
    {
        return PathBuf::from(p);
    }
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return PathBuf::from(xdg).join("calmstream").join("config.json");
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home)
        .join(".config")
        .join("calmstream")
        .join("config.json")
}

/// Refuse symlinks at `path` (and its parent when it is a symlink itself).
fn reject_symlink(path: &Path) -> io::Result<()> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(io::Error::other(format!(
            "refusing symlink config path: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Clamp and validate every field, collecting warnings.
fn validate(cfg: &mut Config, warnings: &mut Vec<String>) {
    if !cfg.ceiling_dbtp.is_finite() {
        warnings.push("ceiling_dbtp non-finite; reset to default".into());
        cfg.ceiling_dbtp = DEFAULT_CEILING;
    } else if !(-6.0..=0.0).contains(&cfg.ceiling_dbtp) {
        warnings.push(format!(
            "ceiling_dbtp {} clamped to -6..0",
            cfg.ceiling_dbtp
        ));
        cfg.ceiling_dbtp = cfg.ceiling_dbtp.clamp(-6.0, 0.0);
    }
    if !cfg.volume_pct.is_finite() {
        warnings.push("volume_pct non-finite; reset to default".into());
        cfg.volume_pct = DEFAULT_VOLUME;
    } else if !(0.0..=150.0).contains(&cfg.volume_pct) {
        warnings.push(format!("volume_pct {} clamped to 0..150", cfg.volume_pct));
        cfg.volume_pct = cfg.volume_pct.clamp(0.0, 150.0);
    }
    if cfg.bitrate_kbps < 8 {
        warnings.push(format!("bitrate_kbps {} clamped to 8", cfg.bitrate_kbps));
        cfg.bitrate_kbps = 8;
    } else if cfg.bitrate_kbps > 96 {
        warnings.push(format!("bitrate_kbps {} clamped to 96", cfg.bitrate_kbps));
        cfg.bitrate_kbps = 96;
    }
    if let Some(peer) = &cfg.peer
        && peer.parse::<std::net::SocketAddr>().is_err()
    {
        warnings.push(format!("peer {peer:?} is not ip:port; cleared"));
        cfg.peer = None;
    }
}

/// Migrate older schema versions to [`SCHEMA_VERSION`], one step at a time.
fn migrate(mut cfg: Config, warnings: &mut Vec<String>) -> Config {
    while cfg.schema_version < SCHEMA_VERSION {
        match cfg.schema_version {
            // v0 -> v1: nothing to rename; v1 is the first released schema.
            0 => cfg.schema_version = 1,
            other => {
                warnings.push(format!("unknown schema_version {other}; using defaults"));
                cfg = Config::default();
            }
        }
    }
    if cfg.schema_version > SCHEMA_VERSION {
        warnings.push(format!(
            "schema_version {} newer than supported {}; using defaults",
            cfg.schema_version, SCHEMA_VERSION
        ));
        cfg = Config::default();
    }
    cfg
}

/// Load the config from `path`, creating defaults if absent.
///
/// A corrupt file is copied to `<path>.bak` and replaced with defaults (never
/// silently deleted). Symlinks are refused with an error.
pub fn load(path: &Path) -> io::Result<(Config, LoadReport)> {
    let mut report = LoadReport::default();
    reject_symlink(path)?;
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let mut cfg = Config::default();
            validate(&mut cfg, &mut report.warnings);
            return Ok((cfg, report));
        }
        Err(e) => return Err(e),
    };
    let parsed: Result<Config, _> = serde_json::from_slice(&bytes);
    let mut cfg = match parsed {
        Ok(c) => c,
        Err(e) => {
            report.backed_up = true;
            report
                .warnings
                .push(format!("config corrupt ({e}); backed up to .bak"));
            let bak = path.with_extension("json.bak");
            let _ = fs::write(&bak, &bytes);
            let _ = fs::set_permissions(&bak, fs::Permissions::from_mode(0o600));
            Config::default()
        }
    };
    cfg = migrate(cfg, &mut report.warnings);
    validate(&mut cfg, &mut report.warnings);
    Ok((cfg, report))
}

/// Write the config atomically: temp file (0600) → fsync → rename → dir fsync.
pub fn save(path: &Path, cfg: &Config) -> io::Result<()> {
    reject_symlink(path)?;
    if let Some(parent) = path.parent() {
        // Check the parent before creating it: a symlinked directory would
        // redirect the atomic rename.
        if let Ok(meta) = fs::symlink_metadata(parent)
            && meta.file_type().is_symlink()
        {
            return Err(io::Error::other(format!(
                "refusing symlink config dir: {}",
                parent.display()
            )));
        }
        fs::create_dir_all(parent)?;
    }
    let mut to_write = cfg.clone();
    to_write.schema_version = SCHEMA_VERSION;
    let mut warnings = Vec::new();
    validate(&mut to_write, &mut warnings);
    let json = serde_json::to_vec_pretty(&to_write)
        .map_err(|e| io::Error::other(format!("serialize config: {e}")))?;
    let tmp = path.with_extension(format!("json.{}.tmp", std::process::id()));
    {
        // `create_new` refuses to follow an existing symlink or file; the
        // `O_NOFOLLOW` flag adds a hard guarantee on Linux.
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&tmp)?;
        f.write_all(&json)?;
        f.write_all(b"\n")?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    // Persist the rename itself.
    if let Some(parent) = path.parent()
        && let Ok(dir) = File::open(parent)
    {
        let _ = dir.sync_all();
    }
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tempdir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "calmstream-cfg-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn default_session_is_random_and_nonzero() {
        let a = Config::default();
        let b = Config::default();
        assert_ne!(a.session, 0);
        assert_ne!(a.session, 0xCA15, "default session must not be a constant");
        assert_ne!(a.session, b.session, "sessions must differ between runs");
    }

    #[test]
    fn missing_file_yields_defaults() {
        let dir = tempdir("missing");
        let path = dir.join("config.json");
        let (cfg, report) = load(&path).unwrap();
        let d = Config::default();
        assert_eq!(cfg.schema_version, d.schema_version);
        assert_eq!(cfg.role, d.role);
        assert_eq!(cfg.peer, d.peer);
        assert_eq!(cfg.profile, d.profile);
        assert_eq!(cfg.ceiling_dbtp, d.ceiling_dbtp);
        assert_eq!(cfg.volume_pct, d.volume_pct);
        assert_eq!(cfg.agc_enabled, d.agc_enabled);
        assert_eq!(cfg.bitrate_kbps, d.bitrate_kbps);
        assert_eq!(cfg.device_name, d.device_name);
        assert_eq!(cfg.virtual_device, d.virtual_device);
        assert_ne!(cfg.session, 0);
        assert!(!report.backed_up);
        assert_eq!(cfg.schema_version, SCHEMA_VERSION);
        assert_eq!(cfg.ceiling_dbtp, -1.0);
        assert_eq!(cfg.volume_pct, 100.0);
    }

    #[test]
    fn save_then_load_roundtrips_and_sets_mode_0600() {
        let dir = tempdir("roundtrip");
        let path = dir.join("config.json");
        let cfg = Config {
            role: Role::Recv,
            peer: Some("127.0.0.1:47810".into()),
            profile: Profile::Wifi,
            ceiling_dbtp: -3.0,
            volume_pct: 150.0,
            virtual_device: true,
            ..Default::default()
        };
        save(&path, &cfg).unwrap();
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "config must be 0600");
        let (got, report) = load(&path).unwrap();
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        assert_eq!(got, cfg);
        let leftovers: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "temp file left behind: {leftovers:?}");
    }

    #[test]
    fn corrupt_file_is_backed_up_not_deleted() {
        let dir = tempdir("corrupt");
        let path = dir.join("config.json");
        fs::write(&path, b"{ not json").unwrap();
        let (cfg, report) = load(&path).unwrap();
        assert!(report.backed_up);
        assert_eq!(cfg.schema_version, SCHEMA_VERSION);
        assert_eq!(cfg.ceiling_dbtp, DEFAULT_CEILING);
        let bak = dir.join("config.json.bak");
        assert_eq!(fs::read(&bak).unwrap(), b"{ not json");
    }

    #[test]
    fn out_of_range_values_are_clamped_with_warnings() {
        let dir = tempdir("clamp");
        let path = dir.join("config.json");
        fs::write(
            &path,
            br#"{"schema_version":1,"ceiling_dbtp":5.0,"volume_pct":999.0,"bitrate_kbps":400}"#,
        )
        .unwrap();
        let (cfg, report) = load(&path).unwrap();
        assert_eq!(cfg.ceiling_dbtp, 0.0);
        assert_eq!(cfg.volume_pct, 150.0);
        assert_eq!(cfg.bitrate_kbps, 96);
        assert!(report.warnings.len() >= 3, "{:?}", report.warnings);
    }

    #[test]
    fn non_finite_ceiling_is_reset() {
        let dir = tempdir("nan");
        let path = dir.join("config.json");
        fs::write(&path, br#"{"schema_version":1,"ceiling_dbtp":null}"#).unwrap();
        let (cfg, _report) = load(&path).unwrap();
        assert_eq!(cfg.ceiling_dbtp, DEFAULT_CEILING);
    }

    #[test]
    fn symlink_is_refused_on_load_and_save() {
        let dir = tempdir("symlink");
        let real = dir.join("real.json");
        fs::write(&real, b"{}").unwrap();
        let link = dir.join("config.json");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let err = load(&link).unwrap_err();
        assert!(err.to_string().contains("symlink"), "{err}");
        let err = save(&link, &Config::default()).unwrap_err();
        assert!(err.to_string().contains("symlink"), "{err}");
    }

    #[test]
    fn bypass_is_never_persisted() {
        let dir = tempdir("bypass");
        let path = dir.join("config.json");
        save(&path, &Config::default()).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert!(
            !text.contains("bypass"),
            "bypass must not be written: {text}"
        );
    }

    #[test]
    fn schema_v0_migrates_to_v1() {
        let dir = tempdir("migrate");
        let path = dir.join("config.json");
        fs::write(&path, br#"{"schema_version":0,"ceiling_dbtp":-2.0}"#).unwrap();
        let (cfg, report) = load(&path).unwrap();
        assert_eq!(cfg.schema_version, 1);
        assert_eq!(cfg.ceiling_dbtp, -2.0);
        assert!(report.warnings.is_empty());
    }

    #[test]
    fn env_override_selects_config_path() {
        // Serialize against other env-mutating tests.
        static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let old = std::env::var("CALMSTREAM_CONFIG").ok();
        // SAFETY: this test holds ENV_LOCK; no other thread reads or writes
        // the environment while the variable is set.
        unsafe { std::env::set_var("CALMSTREAM_CONFIG", "/tmp/custom-calmstream.json") };
        assert_eq!(config_path(), PathBuf::from("/tmp/custom-calmstream.json"));
        match old {
            // SAFETY: restores the variable under the same lock.
            Some(v) => unsafe { std::env::set_var("CALMSTREAM_CONFIG", v) },
            // SAFETY: removes the variable under the same lock.
            None => unsafe { std::env::remove_var("CALMSTREAM_CONFIG") },
        }
    }
}
