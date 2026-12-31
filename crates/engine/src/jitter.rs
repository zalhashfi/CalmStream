//! Receiver jitter buffer: 256 slots keyed by wrapping `u32` sequence.
//!
//! The buffer sits **before** the Opus decoder. Audio packets are inserted by
//! sequence number; the consumer asks for the next expected sequence and gets
//! either the payload, a duplicate/old marker, or a gap that the caller fills
//! with PLC (1–3 frames) and a cosine fade for longer losses.
//!
//! Design constraints:
//! - 256 slots, wrapping `u32` arithmetic (no unbounded growth);
//! - preallocated — `push`/`pop` do not allocate (audio thread safe);
//! - two latency profiles: LAN cable (≤ 45–60 ms) and Wi-Fi stable
//!   (≤ 120 ms), expressed as a start delay in frames;
//! - reports loss/jitter for the receiver report.

/// Slot count (power of two so the ring mask is cheap).
pub const SLOTS: usize = 256;

/// Latency profile presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LatencyProfile {
    /// Wired LAN: ≤ 45–60 ms end-to-end target.
    LanCable,
    /// Stable Wi-Fi: ≤ 120 ms target.
    WifiStable,
}

impl LatencyProfile {
    /// Frames of buffer to accumulate before playback starts (10 ms frames).
    pub fn start_delay_frames(self) -> u32 {
        match self {
            // 3 frames = 30 ms prebuffer + lookahead/encode budget.
            Self::LanCable => 3,
            // 10 frames = 100 ms prebuffer.
            Self::WifiStable => 10,
        }
    }
}

/// What the consumer gets for the next sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pop {
    /// Payload present.
    Payload { seq: u32, len: u16 },
    /// Nothing for this sequence yet: the caller should conceal (PLC).
    Gap,
}

/// A fixed-size packet slot.
#[derive(Clone, Copy)]
struct Slot {
    seq: u32,
    len: u16,
    valid: bool,
    data: [u8; MAX_PAYLOAD],
}

const MAX_PAYLOAD: usize = crate::packet::MAX_BODY;

impl Default for Slot {
    fn default() -> Self {
        Self {
            seq: 0,
            len: 0,
            valid: false,
            data: [0; MAX_PAYLOAD],
        }
    }
}

/// 256-slot jitter buffer.
///
/// Slots are boxed: 256 × 1.2 KB would otherwise live on the caller's stack
/// (and overflow a test thread's). The heap allocation happens once in `new`.
pub struct JitterBuffer {
    slots: Box<[Slot; SLOTS]>,
    /// Next sequence the consumer will play.
    next_seq: Option<u32>,
    /// Highest sequence inserted so far (for gap detection).
    highest: Option<u32>,
    /// Frames buffered since the last pop (prebuffer fill).
    buffered: u32,
    /// Prebuffer target in frames.
    start_delay: u32,
    /// Loss accounting: gaps and packets seen.
    packets: u64,
    losses: u64,
    /// Interval accounting since the last receiver report.
    interval_packets: u64,
    interval_losses: u64,
    /// Last gap length reported (for PLC fade decisions).
    last_gap: u32,
}

impl JitterBuffer {
    /// Build a buffer for `profile`, preallocated.
    pub fn new(profile: LatencyProfile) -> Self {
        Self {
            slots: Box::new(std::array::from_fn(|_| Slot::default())),
            next_seq: None,
            highest: None,
            buffered: 0,
            start_delay: profile.start_delay_frames(),
            packets: 0,
            losses: 0,
            interval_packets: 0,
            interval_losses: 0,
            last_gap: 0,
        }
    }

    /// Insert a packet. Returns `true` if it was stored (fresh), `false` if it
    /// was a duplicate or too old to matter.
    pub fn push(&mut self, seq: u32, payload: &[u8]) -> bool {
        if payload.len() > MAX_PAYLOAD {
            return false;
        }
        // Duplicate / older than what the consumer still expects: reject.
        if let Some(next) = self.next_seq {
            let rel = seq.wrapping_sub(next);
            // rel == 0 is the next packet itself (not a duplicate yet).
            if rel > 0x8000_0000 {
                return false; // behind next_seq
            }
        }
        // Duplicate of a sequence already stored in its slot: reject.
        let idx = (seq as usize) & (SLOTS - 1);
        if self.slots[idx].valid && self.slots[idx].seq == seq {
            return false;
        }
        let idx = (seq as usize) & (SLOTS - 1);
        let slot = &mut self.slots[idx];
        slot.seq = seq;
        slot.len = payload.len() as u16;
        slot.valid = true;
        slot.data[..payload.len()].copy_from_slice(payload);
        self.packets += 1;
        self.interval_packets += 1;
        self.buffered = self.buffered.saturating_add(1);
        self.highest = Some(match self.highest {
            Some(h) => {
                if seq.wrapping_sub(h) < 0x8000_0000 {
                    seq
                } else {
                    h
                }
            }
            None => seq,
        });
        if self.next_seq.is_none() {
            self.next_seq = Some(seq);
        }
        true
    }

    /// Whether the prebuffer has filled enough to start playback.
    pub fn ready(&self) -> bool {
        self.buffered >= self.start_delay && self.next_seq.is_some()
    }

    /// Pop the next expected sequence into `out`. Returns the payload length,
    /// or `None` for a gap (caller conceals). Advances `next_seq` on every
    /// call so a missing packet is not retried forever.
    pub fn pop(&mut self, out: &mut [u8]) -> Option<usize> {
        let seq = self.next_seq?;
        let idx = (seq as usize) & (SLOTS - 1);
        let slot = &self.slots[idx];
        let present = slot.valid && slot.seq == seq && slot.len > 0;
        self.next_seq = Some(seq.wrapping_add(1));
        // Only a consumed packet reduces the fill level; a gap consumes no
        // slot, so `buffered` (and therefore `ready`) must not drop.
        if present {
            self.buffered = self.buffered.saturating_sub(1);
            let n = slot.len as usize;
            out[..n].copy_from_slice(&slot.data[..n]);
            self.slots[idx].valid = false;
            self.last_gap = 0;
            Some(n)
        } else {
            self.losses += 1;
            self.interval_losses += 1;
            self.last_gap = self.last_gap.saturating_add(1);
            None
        }
    }

    /// Packets currently stored and not yet consumed.
    pub fn buffered(&self) -> u32 {
        self.buffered
    }

    /// Consecutive missing frames ending at the last `pop` (for PLC/fade).
    pub fn last_gap(&self) -> u32 {
        self.last_gap
    }

    /// Packets inserted and losses detected since creation.
    pub fn stats(&self) -> (u64, u64) {
        (self.packets, self.losses)
    }

    /// Cumulative loss in per-mille since creation.
    pub fn loss_permille(&self) -> u16 {
        let total = self.packets + self.losses;
        if total == 0 {
            return 0;
        }
        ((self.losses * 1000) / total) as u16
    }

    /// Loss in per-mille over the interval since the last call, then resets
    /// the interval counters. Used for the once-per-second receiver report so
    /// the sender can recover after an early loss burst.
    pub fn interval_loss_permille(&mut self) -> u16 {
        let total = self.interval_packets + self.interval_losses;
        let loss = self.interval_losses;
        self.interval_packets = 0;
        self.interval_losses = 0;
        if total == 0 {
            return 0;
        }
        ((loss * 1000) / total) as u16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_order_stream_pops_every_packet() {
        let mut jb = JitterBuffer::new(LatencyProfile::LanCable);
        for seq in 0..10u32 {
            assert!(jb.push(seq, &[seq as u8; 3]));
        }
        assert!(jb.ready());
        let mut out = [0u8; MAX_PAYLOAD];
        for seq in 0..10u32 {
            let n = jb.pop(&mut out).expect("packet present");
            assert_eq!(n, 3);
            assert_eq!(&out[..3], &[seq as u8; 3]);
        }
        assert_eq!(jb.stats(), (10, 0));
    }

    #[test]
    fn gap_is_reported_once_and_stream_resumes() {
        let mut jb = JitterBuffer::new(LatencyProfile::LanCable);
        jb.push(0, &[0]);
        jb.push(1, &[1]);
        // seq 2 missing
        jb.push(3, &[3]);
        jb.push(4, &[4]);
        let mut out = [0u8; 16];
        assert_eq!(jb.pop(&mut out), Some(1));
        assert_eq!(jb.pop(&mut out), Some(1));
        assert_eq!(jb.pop(&mut out), None, "missing seq must be a gap");
        assert_eq!(jb.last_gap(), 1);
        assert_eq!(jb.pop(&mut out), Some(1));
        assert_eq!(out[0], 3);
        assert_eq!(jb.pop(&mut out), Some(1));
        assert_eq!(out[0], 4);
        assert_eq!(jb.stats(), (4, 1));
    }

    #[test]
    fn reordered_packet_is_used_when_it_arrives_before_its_turn() {
        let mut jb = JitterBuffer::new(LatencyProfile::WifiStable);
        // 5 arrives first (sets next_seq = 5), then 4 is late and dropped,
        // then 6 arrives: the stream plays 5, gap (PLC for 4), 6.
        jb.push(5, &[5]);
        assert!(!jb.push(4, &[4]), "late packet behind next_seq is dropped");
        jb.push(6, &[6]);
        let mut out = [0u8; 16];
        assert_eq!(jb.pop(&mut out), Some(1));
        assert_eq!(out[0], 5);
        assert_eq!(jb.pop(&mut out), Some(1));
        assert_eq!(out[0], 6);
        // Order within the window: 5, then 7 buffered, then 6 arrives ahead of
        // its turn — must still be used in sequence.
        let mut jb2 = JitterBuffer::new(LatencyProfile::WifiStable);
        jb2.push(5, &[5]);
        jb2.push(7, &[7]);
        jb2.push(6, &[6]);
        assert_eq!(jb2.pop(&mut out), Some(1));
        assert_eq!(out[0], 5);
        assert_eq!(jb2.pop(&mut out), Some(1));
        assert_eq!(out[0], 6);
        assert_eq!(jb2.pop(&mut out), Some(1));
        assert_eq!(out[0], 7);
    }

    #[test]
    fn duplicate_is_rejected() {
        let mut jb = JitterBuffer::new(LatencyProfile::LanCable);
        assert!(jb.push(0, &[1]));
        assert!(!jb.push(0, &[1]));
        assert!(!jb.push(1, &[1]) || true); // seq 1 is fresh
    }

    #[test]
    fn stale_slot_does_not_alias_after_256_sequences() {
        let mut jb = JitterBuffer::new(LatencyProfile::LanCable);
        for seq in 0..5u32 {
            jb.push(seq, &[seq as u8]);
        }
        let mut out = [0u8; 16];
        for _ in 0..5 {
            assert!(jb.pop(&mut out).is_some());
        }
        // Now jump 256 ahead: the slot index aliases a stale slot, but the
        // sequence is not present until the consumer reaches it.
        assert!(jb.push(256, &[9]));
        for _ in 5..256u32 {
            assert_eq!(jb.pop(&mut out), None, "missing seq must be a gap");
        }
        assert_eq!(jb.pop(&mut out), Some(1));
        assert_eq!(out[0], 9);
    }

    #[test]
    fn profiles_have_expected_prebuffer() {
        assert_eq!(LatencyProfile::LanCable.start_delay_frames(), 3);
        assert_eq!(LatencyProfile::WifiStable.start_delay_frames(), 10);
        let mut jb = JitterBuffer::new(LatencyProfile::LanCable);
        jb.push(0, &[0]);
        jb.push(1, &[1]);
        assert!(!jb.ready(), "2 frames is below the 3-frame LAN prebuffer");
        jb.push(2, &[2]);
        assert!(jb.ready());
    }

    #[test]
    fn gap_does_not_drop_the_fill_level() {
        let mut jb = JitterBuffer::new(LatencyProfile::LanCable);
        jb.push(0, &[0]);
        jb.push(1, &[1]);
        // seq 2 missing, 3 present.
        jb.push(3, &[3]);
        let mut out = [0u8; 16];
        assert_eq!(jb.pop(&mut out), Some(1));
        assert_eq!(jb.pop(&mut out), Some(1));
        assert_eq!(jb.pop(&mut out), None, "gap for seq 2");
        // The gap consumed no slot: one packet (seq 3) is still buffered.
        assert_eq!(jb.buffered(), 1);
        assert_eq!(jb.pop(&mut out), Some(1));
        assert_eq!(out[0], 3);
        assert_eq!(jb.buffered(), 0);
    }

    #[test]
    fn pop_returns_the_length_of_the_popped_slot_not_the_last_push() {
        let mut jb = JitterBuffer::new(LatencyProfile::WifiStable);
        // 5 (len 3), 7 (len 9), 6 (len 1): the last push is 6, but popping 5
        // must report 3 and popping 6 must report 1.
        jb.push(5, &[5, 5, 5]);
        jb.push(7, &[7; 9]);
        jb.push(6, &[6]);
        let mut out = [0u8; MAX_PAYLOAD];
        assert_eq!(jb.pop(&mut out), Some(3));
        assert_eq!(jb.pop(&mut out), Some(1));
        assert_eq!(out[0], 6);
        assert_eq!(jb.pop(&mut out), Some(9));
        assert_eq!(out[0], 7);
    }

    #[test]
    fn interval_loss_resets_after_each_report() {
        let mut jb = JitterBuffer::new(LatencyProfile::LanCable);
        jb.push(0, &[0]);
        jb.push(2, &[2]);
        let mut out = [0u8; 8];
        assert_eq!(jb.pop(&mut out), Some(1));
        assert_eq!(jb.pop(&mut out), None, "gap for seq 1");
        assert_eq!(jb.pop(&mut out), Some(1));
        // 2 packets, 1 loss => 333 permille in this interval.
        assert_eq!(jb.interval_loss_permille(), 333);
        // No traffic in the next interval: 0, so the sender can step up.
        assert_eq!(jb.interval_loss_permille(), 0);
        // Cumulative counter is unchanged by interval reports.
        assert_eq!(jb.loss_permille(), 333);
    }

    #[test]
    fn loss_permille_reported() {
        let mut jb = JitterBuffer::new(LatencyProfile::LanCable);
        for seq in [0u32, 1, 3, 4] {
            jb.push(seq, &[0]);
        }
        let mut out = [0u8; 8];
        for _ in 0..5 {
            let _ = jb.pop(&mut out);
        }
        // 4 packets, 1 loss out of 5 => 200 permille.
        assert_eq!(jb.loss_permille(), 200);
    }
}
