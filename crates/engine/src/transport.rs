//! Single-port UDP transport: one socket carries audio and control packets,
//! multiplexed by [`crate::packet`].
//!
//! This is the socket layer only — capture/Opus are layered on top by
//! [`crate::pipeline`]. It is exercisable end-to-end on localhost without
//! audio hardware.

use std::io;
use std::net::{SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

use crate::packet::{self, Control, Header, PacketKind, Reject, SeqCounter, SeqGate};

/// A UDP endpoint bound to one port, with sender and receiver roles.
pub struct Transport {
    socket: UdpSocket,
    /// Remote peer, set once the session is established.
    peer: Option<SocketAddr>,
    session: u32,
    seq: SeqCounter,
    gate: SeqGate,
    /// Last rejection reason (diagnostics).
    last_reject: Option<Reject>,
    /// Body length of the packet returned by the last `recv`.
    last_body_len: usize,
}

/// Default port for the single multiplexed UDP channel.
pub const DEFAULT_PORT: u16 = 47810;

impl Transport {
    /// Bind to `addr` (e.g. `0.0.0.0:47810`) for a session id.
    pub fn bind(addr: SocketAddr, session: u32) -> io::Result<Self> {
        let socket = UdpSocket::bind(addr)?;
        socket.set_read_timeout(Some(Duration::from_millis(500)))?;
        Ok(Self {
            socket,
            peer: None,
            session,
            seq: SeqCounter::default(),
            gate: SeqGate::new(64, Duration::from_secs(2)),
            last_reject: None,
            last_body_len: 0,
        })
    }

    /// This endpoint's local address (useful when bound to port 0).
    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.socket.local_addr()
    }

    /// Change how long `recv` waits before returning `Ok(None)`.
    pub fn set_read_timeout(&self, timeout: Duration) -> io::Result<()> {
        self.socket.set_read_timeout(Some(timeout))
    }

    /// Switch to non-blocking polling: `recv` returns `Ok(None)` immediately
    /// when no packet is queued.
    pub fn set_nonblocking(&self) -> io::Result<()> {
        self.socket.set_nonblocking(true)
    }

    /// Switch back to blocking reads with the current timeout.
    pub fn set_blocking(&self) -> io::Result<()> {
        self.socket.set_nonblocking(false)
    }

    /// Set/clear the remote peer.
    pub fn set_peer(&mut self, peer: Option<SocketAddr>) {
        self.peer = peer;
    }

    /// Send an audio payload to the peer. Returns the bytes written.
    pub fn send_audio(&mut self, payload: &[u8]) -> io::Result<usize> {
        let peer = self.peer.ok_or_else(|| io::Error::other("no peer"))?;
        let seq = self.seq.take();
        let mut buf = [0u8; packet::MAX_PACKET];
        let n = packet::encode(PacketKind::Audio, self.session, seq, payload, &mut buf);
        self.socket.send_to(&buf[..n], peer)
    }

    /// Send a control message to the peer. Receiver reports travel as
    /// [`PacketKind::Report`]; every other control message is
    /// [`PacketKind::Control`].
    pub fn send_control(&mut self, msg: &Control) -> io::Result<usize> {
        let peer = self.peer.ok_or_else(|| io::Error::other("no peer"))?;
        let kind = match msg {
            Control::Report { .. } => PacketKind::Report,
            _ => PacketKind::Control,
        };
        let body = msg.encode();
        let mut buf = [0u8; packet::MAX_PACKET];
        let n = packet::encode(kind, self.session, 0, &body, &mut buf);
        self.socket.send_to(&buf[..n], peer)
    }

    /// Poll for one packet. On success returns the header and a copy of the
    /// body into `out`. Every rejection (foreign/old/duplicate/sequence jump)
    /// returns `Ok(None)` and is recorded in `last_reject`; a spoofed packet
    /// must never abort the stream.
    pub fn recv(&mut self, out: &mut [u8]) -> io::Result<Option<Header>> {
        let mut buf = [0u8; packet::MAX_PACKET + 1];
        let (len, from) = match self.socket.recv_from(&mut buf) {
            Ok(v) => v,
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut =>
            {
                return Ok(None);
            }
            Err(e) => return Err(e),
        };
        let datagram = &buf[..len];
        match packet::decode(datagram, self.session) {
            Ok(p) => {
                // Peer pinning: the sender sets the peer up front; a receiver
                // pins it on the first accepted packet. Packets from any other
                // address are rejected so a LAN host cannot inject audio,
                // forge Bye, or poison the bitrate feedback.
                match self.peer {
                    None => self.peer = Some(from),
                    Some(peer) if peer == from => {}
                    Some(_) => {
                        self.last_reject = Some(Reject::Peer);
                        return Ok(None);
                    }
                }
                // Only audio is sequenced. Control/report packets carry
                // seq 0 and are idempotent, so they must never advance the
                // gate (or be dropped by it).
                if p.header.kind == PacketKind::Audio {
                    match self.gate.check(p.header.seq, Instant::now()) {
                        Ok(true) => {}
                        Ok(false) => return Ok(None),
                        Err(reject) => {
                            self.last_reject = Some(reject);
                            return Ok(None);
                        }
                    }
                }
                let n = p.body.len().min(out.len());
                out[..n].copy_from_slice(&p.body[..n]);
                self.last_body_len = n;
                Ok(Some(p.header))
            }
            Err(reject) => {
                self.last_reject = Some(reject);
                Ok(None)
            }
        }
    }

    /// Last rejection reason (diagnostics).
    pub fn last_reject(&self) -> Option<Reject> {
        self.last_reject
    }

    /// Body length of the packet returned by the last `recv`.
    pub fn last_body_len(&self) -> usize {
        self.last_body_len
    }

    /// Session id of this endpoint.
    pub fn session(&self) -> u32 {
        self.session
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Ipv4Addr;

    fn pair() -> (Transport, Transport) {
        let a = Transport::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), 0xAA00).unwrap();
        let b = Transport::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), 0xAA00).unwrap();
        let a_addr = a.local_addr().unwrap();
        let b_addr = b.local_addr().unwrap();
        let mut a = a;
        let mut b = b;
        a.set_peer(Some(b_addr));
        b.set_peer(Some(a_addr));
        (a, b)
    }

    #[test]
    fn audio_roundtrip_over_localhost() {
        let (mut a, mut b) = pair();
        let payload = [1u8, 2, 3, 4, 5];
        a.send_audio(&payload).unwrap();
        let mut out = [0u8; 1200];
        let h = b.recv(&mut out).unwrap().expect("audio packet arrives");
        assert_eq!(h.kind, PacketKind::Audio);
        assert_eq!(h.session, 0xAA00);
        assert_eq!(&out[..payload.len()], &payload);
    }

    #[test]
    fn control_roundtrip_over_localhost() {
        let (mut a, mut b) = pair();
        a.send_control(&Control::Hello { name: "b".into() })
            .unwrap();
        let mut out = [0u8; 1200];
        let h = b.recv(&mut out).unwrap().expect("control arrives");
        assert_eq!(h.kind, PacketKind::Control);
        let n = b.last_body_len();
        let msg = Control::decode(&out[..n]).unwrap();
        assert_eq!(msg, Control::Hello { name: "b".into() });
    }

    #[test]
    fn wrong_session_is_ignored() {
        let mut a = Transport::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), 1).unwrap();
        let mut b = Transport::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), 2).unwrap();
        let b_addr = b.local_addr().unwrap();
        a.set_peer(Some(b_addr));
        a.send_audio(&[1, 2]).unwrap();
        let mut out = [0u8; 16];
        assert!(b.recv(&mut out).unwrap().is_none());
        assert_eq!(b.last_reject(), Some(Reject::Session));
    }

    #[test]
    fn peer_is_pinned_to_the_first_accepted_sender() {
        // Receiver with no preset peer: pins the first sender and then drops
        // packets from a different source address.
        let mut r = Transport::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), 0xBB00).unwrap();
        let mut a = Transport::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), 0xBB00).unwrap();
        let mut c = Transport::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), 0xBB00).unwrap();
        let r_addr = r.local_addr().unwrap();
        a.set_peer(Some(r_addr));
        c.set_peer(Some(r_addr));
        a.send_audio(&[1, 2, 3]).unwrap();
        let mut out = [0u8; 64];
        let h = r.recv(&mut out).unwrap().expect("first sender accepted");
        assert_eq!(h.kind, PacketKind::Audio);
        // A second host on the same session is now rejected.
        c.send_audio(&[9, 9, 9]).unwrap();
        assert!(r.recv(&mut out).unwrap().is_none());
        assert_eq!(r.last_reject(), Some(Reject::Peer));
        // The pinned peer still gets through.
        a.send_audio(&[4, 5, 6]).unwrap();
        let h = r.recv(&mut out).unwrap().expect("pinned peer accepted");
        assert_eq!(h.kind, PacketKind::Audio);
        assert_eq!(&out[..3], &[4, 5, 6]);
    }

    #[test]
    fn report_travels_as_report_packet_kind() {
        let (mut a, mut b) = pair();
        a.send_control(&Control::Report {
            loss_permille: 5,
            jitter_ms: 2,
            underruns: 0,
            playout_ms: 30,
            delay_parts: [30, 5],
            thermal_guard_active: false,
        })
        .unwrap();
        let mut out = [0u8; 64];
        let h = b.recv(&mut out).unwrap().expect("report arrives");
        assert_eq!(h.kind, PacketKind::Report);
        let n = b.last_body_len();
        assert!(matches!(
            Control::decode(&out[..n]),
            Some(Control::Report {
                loss_permille: 5,
                ..
            })
        ));
    }

    #[test]
    fn recv_times_out_when_nothing_arrives() {
        let (_a, mut b) = pair();
        let mut out = [0u8; 16];
        assert!(b.recv(&mut out).unwrap().is_none());
        assert!(b.last_reject().is_none());
    }

    #[test]
    fn control_packets_are_not_filtered_by_the_seq_gate() {
        let (mut a, mut b) = pair();
        let mut out = [0u8; 1200];
        // Control packets always use seq 0: the second one must still arrive.
        a.send_control(&Control::Hello { name: "x".into() })
            .unwrap();
        assert!(b.recv(&mut out).unwrap().is_some());
        a.send_control(&Control::Ready).unwrap();
        let h = b.recv(&mut out).unwrap().expect("second control arrives");
        assert_eq!(h.kind, PacketKind::Control);
    }

    #[test]
    fn control_before_audio_does_not_drop_the_first_audio_frame() {
        let (mut a, mut b) = pair();
        let mut out = [0u8; 1200];
        a.send_control(&Control::Ready).unwrap();
        a.send_audio(&[7, 8, 9]).unwrap();
        // Control first.
        let h = b.recv(&mut out).unwrap().expect("control arrives");
        assert_eq!(h.kind, PacketKind::Control);
        // Then audio seq 0 must not be dropped by the gate.
        let h = b.recv(&mut out).unwrap().expect("audio seq 0 arrives");
        assert_eq!(h.kind, PacketKind::Audio);
        assert_eq!(h.seq, 0);
    }
}
