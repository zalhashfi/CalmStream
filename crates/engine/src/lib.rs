//! CalmStream transport primitives: wire framing and the receiver jitter
//! buffer.
//!
//! - [`packet`] — the single-port UDP wire format
//!   (`magic | version | type | session_id | seq`), ≤ 1200 B, with sequence
//!   logic that tolerates reordering and rejects a sequence jump without a
//!   cooldown.
//! - [`jitter`] — the 256-slot wrapping jitter buffer that sits before decode
//!   and reports PLC gaps for the loss concealment stage.
//! - [`codec`] — Opus encode/decode with PLC and in-band FEC, plus the
//!   adaptive bitrate controller.
//! - [`device`] — `cpal` capture/output streams over `rtrb` SPSC rings.
//! - [`transport`] — the single-port UDP socket with peer pinning.
//! - [`pipeline`] — the sender/receiver loops (WAV and audio-device modes).
//! - [`config`] — the validated `config.json` store.
//! - [`virtual_device`] — PulseAudio virtual devices via `pactl`.
//! - [`interrupt`] — the SIGINT/SIGTERM flag for graceful shutdown.

pub mod codec;
pub mod config;
pub mod device;
pub mod interrupt;
pub mod jitter;
pub mod packet;
pub mod pipeline;
pub mod resample;
pub mod transport;
pub mod virtual_device;

pub use calmstream_dsp;
