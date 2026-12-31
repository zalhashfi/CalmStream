//! UDP wire format: one port carries audio and control packets, multiplexed
//! by a 5-byte fixed header.
//!
//! ```text
//! magic  u16  0x4353 ("CS")
//! ver    u8   1
//! type   u8   0 = audio (Opus), 1 = control (postcard), 2 = receiver report
//! sid    u32  session id (random per session)
//! seq    u32  sequence number (audio) or 0 (control/report)
//! ----
//! body   <= MAX_BODY
//! ```
//!
//! Audio payloads are capped at `MAX_PACKET` so they never fragment over a
//! LAN MTU. Control frames are `postcard`-encoded and carry the same header.

use std::net::SocketAddr;
use std::time::{Duration, Instant};

/// Header magic (`"CS"` little-endian).
pub const MAGIC: u16 = 0x4353;
/// Wire version.
pub const VERSION: u8 = 1;
/// Fixed header length in bytes.
pub const HEADER_LEN: usize = 12;
/// Maximum UDP datagram size (header + body); stays under a 1500 B MTU.
pub const MAX_PACKET: usize = 1200;
/// Maximum body length.
pub const MAX_BODY: usize = MAX_PACKET - HEADER_LEN;

/// Packet kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PacketKind {
    Audio = 0,
    Control = 1,
    Report = 2,
}

impl PacketKind {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Audio),
            1 => Some(Self::Control),
            2 => Some(Self::Report),
            _ => None,
        }
    }
}

/// Where a packet stops being useful and what the caller should do with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reject {
    /// Not our magic — ignore (another program on the port).
    Foreign,
    /// Unsupported version.
    Version,
    /// Unknown packet type.
    Type,
    /// Truncated / oversized packet.
    Size,
    /// Session mismatch.
    Session,
    /// Packet arrived from a different peer than the pinned one.
    Peer,
    /// Sequence jump beyond the allowed window (rejoined/reordered stream).
    SeqJump,
}

/// A decoded header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub kind: PacketKind,
    pub session: u32,
    pub seq: u32,
}

/// Packet body (borrowed from the datagram).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Packet<'a> {
    pub header: Header,
    pub body: &'a [u8],
}

/// Encode a packet into `out` (must be at least `HEADER_LEN + body.len()`).
pub fn encode(kind: PacketKind, session: u32, seq: u32, body: &[u8], out: &mut [u8]) -> usize {
    let n = HEADER_LEN + body.len();
    assert!(n <= MAX_PACKET, "packet exceeds {MAX_PACKET} bytes");
    assert!(out.len() >= n, "output buffer too small");
    out[0..2].copy_from_slice(&MAGIC.to_le_bytes());
    out[2] = VERSION;
    out[3] = kind as u8;
    out[4..8].copy_from_slice(&session.to_le_bytes());
    out[8..12].copy_from_slice(&seq.to_le_bytes());
    out[HEADER_LEN..n].copy_from_slice(body);
    n
}

/// Decode a datagram, validating magic/version/type/size and session.
pub fn decode<'a>(datagram: &'a [u8], session: u32) -> Result<Packet<'a>, Reject> {
    if datagram.len() < HEADER_LEN {
        return Err(Reject::Size);
    }
    if datagram.len() > MAX_PACKET {
        return Err(Reject::Size);
    }
    let magic = u16::from_le_bytes([datagram[0], datagram[1]]);
    if magic != MAGIC {
        return Err(Reject::Foreign);
    }
    if datagram[2] != VERSION {
        return Err(Reject::Version);
    }
    let kind = PacketKind::from_u8(datagram[3]).ok_or(Reject::Type)?;
    let sid = u32::from_le_bytes([datagram[4], datagram[5], datagram[6], datagram[7]]);
    if sid != session {
        return Err(Reject::Session);
    }
    let seq = u32::from_le_bytes([datagram[8], datagram[9], datagram[10], datagram[11]]);
    Ok(Packet {
        header: Header {
            kind,
            session: sid,
            seq,
        },
        body: &datagram[HEADER_LEN..],
    })
}

/// Receiver-side sequence validation: tolerates reordering/duplicates but
/// rejects a jump larger than `window` unless `cooldown` has elapsed since
/// the previous jump (join / resync).
#[derive(Debug)]
pub struct SeqGate {
    last: Option<u32>,
    last_jump: Option<Instant>,
    window: u32,
    cooldown: Duration,
}

impl SeqGate {
    pub fn new(window: u32, cooldown: Duration) -> Self {
        Self {
            last: None,
            last_jump: None,
            window,
            cooldown,
        }
    }

    /// Check a sequence number. Returns `Ok(true)` for a fresh packet,
    /// `Ok(false)` for a duplicate/old packet (drop it silently), `Err` for a
    /// jump the gate refuses.
    pub fn check(&mut self, seq: u32, now: Instant) -> Result<bool, Reject> {
        let Some(last) = self.last else {
            self.last = Some(seq);
            return Ok(true);
        };
        let forward = seq.wrapping_sub(last);
        if forward == 0 || forward > 0x8000_0000 {
            // duplicate or older than the last accepted packet
            return Ok(false);
        }
        if forward <= self.window {
            self.last = Some(seq);
            return Ok(true);
        }
        // A big jump: accept only if the cooldown has passed.
        let allowed = match self.last_jump {
            None => true,
            Some(t) => now.duration_since(t) >= self.cooldown,
        };
        if allowed {
            self.last_jump = Some(now);
            self.last = Some(seq);
            Ok(true)
        } else {
            Err(Reject::SeqJump)
        }
    }
}

/// Sender-side sequence counter (u32 wrapping).
#[derive(Debug, Default)]
pub struct SeqCounter(u32);

impl SeqCounter {
    pub fn take(&mut self) -> u32 {
        let v = self.0;
        self.0 = v.wrapping_add(1);
        v
    }
}

/// Control-channel message (binary, length-prefixed; hand-rolled so the
/// control path stays dependency-free).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Control {
    Hello {
        name: String,
    },
    Ready,
    Bye,
    Report {
        loss_permille: u16,
        jitter_ms: u16,
        underruns: u16,
        playout_ms: u16,
        /// Latency breakdown: `[buffer_ms, lookahead_ms]`.
        delay_parts: [u16; 2],
        thermal_guard_active: bool,
    },
}

impl Control {
    pub fn encode(&self) -> Vec<u8> {
        let mut v = Vec::new();
        match self {
            Self::Hello { name } => {
                v.push(0);
                let b = name.as_bytes();
                v.extend_from_slice(&(b.len() as u16).to_le_bytes());
                v.extend_from_slice(b);
            }
            Self::Ready => v.push(1),
            Self::Bye => v.push(2),
            Self::Report {
                loss_permille,
                jitter_ms,
                underruns,
                playout_ms,
                delay_parts,
                thermal_guard_active,
            } => {
                v.push(3);
                v.extend_from_slice(&loss_permille.to_le_bytes());
                v.extend_from_slice(&jitter_ms.to_le_bytes());
                v.extend_from_slice(&underruns.to_le_bytes());
                v.extend_from_slice(&playout_ms.to_le_bytes());
                v.extend_from_slice(&delay_parts[0].to_le_bytes());
                v.extend_from_slice(&delay_parts[1].to_le_bytes());
                v.push(u8::from(*thermal_guard_active));
            }
        }
        v
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let (&tag, rest) = bytes.split_first()?;
        match tag {
            0 => {
                let len = u16::from_le_bytes(rest.get(..2)?.try_into().ok()?) as usize;
                let name = std::str::from_utf8(rest.get(2..2 + len)?).ok()?.to_owned();
                Some(Self::Hello { name })
            }
            1 => Some(Self::Ready),
            2 => Some(Self::Bye),
            3 => Some(Self::Report {
                loss_permille: u16::from_le_bytes(rest.get(..2)?.try_into().ok()?),
                jitter_ms: u16::from_le_bytes(rest.get(2..4)?.try_into().ok()?),
                underruns: u16::from_le_bytes(rest.get(4..6)?.try_into().ok()?),
                playout_ms: u16::from_le_bytes(rest.get(6..8)?.try_into().ok()?),
                delay_parts: [
                    u16::from_le_bytes(rest.get(8..10)?.try_into().ok()?),
                    u16::from_le_bytes(rest.get(10..12)?.try_into().ok()?),
                ],
                thermal_guard_active: *rest.get(12)? != 0,
            }),
            _ => None,
        }
    }
}

/// A peer address plus session, used by the single-port receiver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Peer {
    pub addr: SocketAddr,
    pub session: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_audio_packet() {
        let mut buf = [0u8; MAX_PACKET];
        let body = [0xde, 0xad, 0xbe, 0xef];
        let n = encode(PacketKind::Audio, 0x1234_5678, 7, &body, &mut buf);
        assert_eq!(n, HEADER_LEN + 4);
        let p = decode(&buf[..n], 0x1234_5678).unwrap();
        assert_eq!(p.header.kind, PacketKind::Audio);
        assert_eq!(p.header.session, 0x1234_5678);
        assert_eq!(p.header.seq, 7);
        assert_eq!(p.body, &body);
    }

    #[test]
    fn rejects_foreign_version_and_size() {
        let mut buf = [0u8; MAX_PACKET];
        encode(PacketKind::Audio, 1, 0, &[], &mut buf);
        buf[0] ^= 0xff;
        assert_eq!(decode(&buf[..HEADER_LEN], 1), Err(Reject::Foreign));
        encode(PacketKind::Audio, 1, 0, &[], &mut buf);
        buf[2] = 9;
        assert_eq!(decode(&buf[..HEADER_LEN], 1), Err(Reject::Version));
        encode(PacketKind::Audio, 1, 0, &[], &mut buf);
        assert_eq!(decode(&buf[..HEADER_LEN], 2), Err(Reject::Session));
        assert_eq!(decode(&buf[..HEADER_LEN - 1], 1), Err(Reject::Size));
        assert_eq!(decode(&[0u8; MAX_PACKET + 1], 1), Err(Reject::Size));
    }

    #[test]
    fn packet_never_exceeds_1200_bytes() {
        let mut buf = [0u8; MAX_PACKET];
        let body = [1u8; MAX_BODY];
        let n = encode(PacketKind::Audio, 1, 0, &body, &mut buf);
        assert_eq!(n, MAX_PACKET);
        // One byte more must not fit.
        let mut big = [0u8; MAX_PACKET + 1];
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            encode(PacketKind::Audio, 1, 0, &[0u8; MAX_BODY + 1], &mut big)
        }));
        assert!(r.is_err(), "oversized packet was accepted");
    }

    #[test]
    fn seq_gate_tolerates_reorder_and_duplicates() {
        let now = Instant::now();
        let mut g = SeqGate::new(64, Duration::from_secs(2));
        assert_eq!(g.check(10, now), Ok(true));
        assert_eq!(g.check(9, now), Ok(false), "older packet must be dropped");
        assert_eq!(g.check(10, now), Ok(false), "duplicate must be dropped");
        assert_eq!(g.check(12, now), Ok(true));
        assert_eq!(g.check(11, now), Ok(false));
        assert_eq!(g.check(13, now), Ok(true));
    }

    #[test]
    fn seq_gate_rejects_jump_within_cooldown_then_allows_resync() {
        let t0 = Instant::now();
        let mut g = SeqGate::new(64, Duration::from_secs(2));
        assert_eq!(g.check(0, t0), Ok(true));
        // A jump beyond the window with no cooldown yet: accepted once (join).
        let jump = 5000;
        assert_eq!(g.check(jump, t0), Ok(true));
        // A second jump within the cooldown is refused.
        assert_eq!(g.check(jump + 5000, t0), Err(Reject::SeqJump));
        // After the cooldown, a new jump resyncs.
        let later = t0 + Duration::from_secs(3);
        assert_eq!(g.check(jump + 5000, later), Ok(true));
    }

    #[test]
    fn seq_counter_increments_and_wraps() {
        let mut c = SeqCounter::default();
        assert_eq!(c.take(), 0);
        assert_eq!(c.take(), 1);
        assert_eq!(c.take(), 2);
        // At the top of the u32 range the counter wraps back to 0.
        c.0 = u32::MAX;
        assert_eq!(c.take(), u32::MAX);
        assert_eq!(c.take(), 0);
    }

    #[test]
    fn control_roundtrip() {
        for msg in [
            Control::Hello {
                name: "living-room".into(),
            },
            Control::Ready,
            Control::Bye,
            Control::Report {
                loss_permille: 12,
                jitter_ms: 4,
                underruns: 1,
                playout_ms: 30,
                delay_parts: [30, 5],
                thermal_guard_active: true,
            },
        ] {
            let bytes = msg.encode();
            assert_eq!(Control::decode(&bytes), Some(msg));
        }
    }
}
