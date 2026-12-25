//! The folders on this machine that `computer.rs` and `lab.rs` read and write.
//!
//! On a Mac the tests run whole plans against a made-up machine (`test_machine.rs`). There these are
//! relative, and each test process has a folder of its own as its current directory.

#[cfg(not(all(test, target_os = "macos")))]
mod paths {
    pub use lab_primitives::constants::{LAB_RUNTIME_ROOT, LAB_STATE_ROOT};
    pub const SYSTEMD_RUNTIME_UNITS: &str = "/run/systemd/system";
}

#[cfg(all(test, target_os = "macos"))]
mod paths {
    pub const LAB_STATE_ROOT: &str = "srv/lab";
    pub const LAB_RUNTIME_ROOT: &str = "run/lab";
    pub const SYSTEMD_RUNTIME_UNITS: &str = "run/systemd/system";
}

pub use paths::*;
