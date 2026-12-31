//! Process-wide interrupt flag (SIGINT/SIGTERM) for graceful shutdown.
//!
//! The handler only stores an atomic flag; every long-running loop polls
//! [`requested`] and exits through its normal cleanup path (sends `Bye`,
//! unloads virtual devices, prints the final summary).

use std::sync::atomic::{AtomicBool, Ordering};

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_sig: libc::c_int) {
    INTERRUPTED.store(true, Ordering::SeqCst);
}

/// Install SIGINT/SIGTERM handlers that set the interrupt flag.
pub fn install() {
    // SAFETY: `signal` only registers a function pointer with the kernel;
    // `on_signal` performs a single lock-free atomic store, which is
    // async-signal-safe.
    unsafe {
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
    }
}

/// Whether an interrupt was requested.
pub fn requested() -> bool {
    INTERRUPTED.load(Ordering::Relaxed)
}

/// Clear the flag (tests).
pub fn reset() {
    INTERRUPTED.store(false, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_roundtrips() {
        reset();
        assert!(!requested());
        INTERRUPTED.store(true, Ordering::Relaxed);
        assert!(requested());
        reset();
        assert!(!requested());
    }
}
