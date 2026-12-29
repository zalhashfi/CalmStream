//! CalmStream transport primitives: wire framing and the receiver jitter
//! buffer.
//!
//! These are the parts of `.planning/ROADMAP.md` M1 that do not need audio
//! hardware or `libopus` (so they build and test anywhere):
//!
//! - [`packet`] — the single-port UDP wire format
//!   (`magic | version | type | session_id | seq`), ≤ 1200 B, with sequence
//!   logic that tolerates reordering and rejects a sequence jump without a
//!   cooldown.
//! - [`jitter`] — the 256-slot wrapping jitter buffer that sits before decode
//!   and reports PLC gaps for the loss concealment stage.
//!
//! Capture (`cpal`), Opus (`opus 0.4`), resampling (`rubato`), the DSP chain
//! and the receive/play threads are layered on top once `cmake`, `pkg-config`
//! and `pactl` are available on the host.

pub mod codec;
pub mod config;
pub mod device;
pub mod jitter;
pub mod packet;
pub mod pipeline;
pub mod resample;
pub mod transport;
pub mod virtual_device;

pub use calmstream_dsp;
