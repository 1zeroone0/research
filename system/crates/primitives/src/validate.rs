//! Single canonical set of syntax validators and identifier parsers shared by all crates.

use crate::io::io_error;
use std::io;

/// Largest canonical run number (`r999999999`): 9 digits fits `u32` without overflow on `+ 1`
/// and keeps Linux TAP names `lab{n}` (max 12 chars) well within `IFNAMSIZ - 1` (15).
pub const MAX_RUN_NUMBER: u32 = 999_999_999;

/// Strict canonical run name syntax: `r` followed by 4 digits (`r0000`..`r9999`) or
/// 5 to 9 digits with no leading zero (`r10000`..`r999999999`).
pub fn is_valid_run_name(s: &str) -> bool {
    let Some(digits) = s.strip_prefix('r') else {
        return false;
    };
    (4..=9).contains(&digits.len())
        && digits.bytes().all(|b| b.is_ascii_digit())
        && (digits.len() == 4 || !digits.starts_with('0'))
}

/// Parses a strict canonical run name into its numeric index (`0..=MAX_RUN_NUMBER`).
pub fn parse_run_number(run: &str) -> io::Result<u32> {
    if !is_valid_run_name(run) {
        return Err(io_error("not a run name"));
    }
    run[1..].parse().map_err(io::Error::other)
}

/// Strict 16-character lowercase hex identifier (computer ID, plan ID, or job ID).
pub fn is_valid_hex16(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Strict 32-character lowercase hex identifier (e.g., systemd InvocationID).
pub fn is_valid_hex32(s: &str) -> bool {
    s.len() == 32 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Strict agent name syntax: `^[a-z][a-z0-9]{0,15}$`.
pub fn is_valid_agent_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 16
        && s.starts_with(|c: char| c.is_ascii_lowercase())
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
}

/// Strict worker ID syntax for fencing epochs: `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`.
pub fn is_valid_worker_id(s: &str) -> bool {
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 64
        && bytes[0].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

/// Strict Inkling checkpoint identifier: `^[a-z0-9][a-z0-9._-]{0,63}$`, no `..`,
/// and excluding reserved keywords `"none"` and `"both"`.
pub fn is_valid_checkpoint_name(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 || s == "none" || s == "both" || s.contains("..") {
        return false;
    }
    if !(bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit()) {
        return false;
    }
    bytes
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-'))
}

/// Strict snapshot name syntax: a run name, `-`, and 1 to 5 digits.
pub fn is_valid_snapshot_name(s: &str) -> bool {
    s.split_once('-').is_some_and(|(run, n)| {
        is_valid_run_name(run)
            && !n.is_empty()
            && n.len() < 6
            && n.bytes().all(|b| b.is_ascii_digit())
    })
}

/// Strict single directory/file entry name (no slashes, NUL, `.`, or `..`).
pub fn is_valid_filename_component(s: &str) -> bool {
    !s.is_empty() && s.len() < 256 && s != "." && s != ".." && !s.contains(['/', '\0'])
}

/// Strict CLI model/effort token (`[A-Za-z0-9._-]{1,128}`).
pub fn is_valid_cli_token(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Strict 1-based request index (`1..=999`, rejecting leading zeros and non-digits).
pub fn parse_request_index(s: &str) -> Option<usize> {
    if s.is_empty()
        || s.len() > 3
        || !s.starts_with(|c: char| ('1'..='9').contains(&c))
        || !s.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    s.parse::<usize>().ok()
}

/// Validates a safe relative path (e.g., guest conversation paths or output subpaths) with
/// no leading/trailing slash, no `..`/`.`/empty components, no NUL/control bytes, and no backslashes.
pub fn is_valid_relative_subpath(s: &str) -> bool {
    if s.is_empty() || s.len() > 256 || s.starts_with('/') || s.ends_with('/') {
        return false;
    }
    if s.bytes().any(|b| b < 0x20 || b == b'\\') {
        return false;
    }
    s.split('/').all(is_valid_filename_component)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validators_accept_canonical_inputs_and_reject_injections() {
        assert!(is_valid_run_name("r0000"));
        assert!(is_valid_run_name("r0001"));
        assert!(is_valid_run_name("r9999"));
        assert!(is_valid_run_name("r10000"));
        assert!(is_valid_run_name("r16384"));
        assert!(is_valid_run_name("r999999999"));
        assert_eq!(parse_run_number("r0042").unwrap(), 42);
        assert_eq!(parse_run_number("r9999").unwrap(), 9999);
        assert_eq!(parse_run_number("r10000").unwrap(), 10_000);
        assert_eq!(parse_run_number("r16384").unwrap(), 16_384);
        assert_eq!(parse_run_number("r999999999").unwrap(), MAX_RUN_NUMBER);
        assert!(!is_valid_run_name("r001"));
        assert!(!is_valid_run_name("r00001"));
        assert!(!is_valid_run_name("r1000000000"));
        assert!(!is_valid_run_name("../r0001"));
        assert!(parse_run_number("r0001;id").is_err());
        assert!(parse_run_number("r10000;id").is_err());

        assert!(is_valid_hex16("0123456789abcdef"));
        assert!(!is_valid_hex16("0123456789ABCDEF"));
        assert!(!is_valid_hex16("../../../etc/shd"));

        assert!(is_valid_hex32("0123456789abcdef0123456789abcdef"));
        assert!(!is_valid_hex32("0123456789abcdef"));

        assert!(is_valid_agent_name("a"));
        assert!(is_valid_agent_name("agent1"));
        assert!(!is_valid_agent_name("1a"));
        assert!(!is_valid_agent_name("../a"));

        assert!(is_valid_worker_id("mac-1_main"));
        assert!(!is_valid_worker_id(".hidden"));
        assert!(!is_valid_worker_id("../evil"));

        assert!(is_valid_checkpoint_name("base"));
        assert!(is_valid_checkpoint_name("post"));
        assert!(is_valid_checkpoint_name("ckpt-v2_0.1"));
        assert!(!is_valid_checkpoint_name("none"));
        assert!(!is_valid_checkpoint_name("both"));
        assert!(!is_valid_checkpoint_name("a..b"));
        assert!(!is_valid_checkpoint_name("-lead"));
        assert!(!is_valid_checkpoint_name("UPPER"));

        assert!(is_valid_snapshot_name("r0001-1"));
        assert!(is_valid_snapshot_name("r10000-1"));
        assert!(is_valid_snapshot_name("r16384-12"));
        assert!(!is_valid_snapshot_name("../r0001-1"));
        assert!(!is_valid_snapshot_name("r0001-"));

        assert_eq!(parse_request_index("1"), Some(1));
        assert_eq!(parse_request_index("999"), Some(999));
        assert_eq!(parse_request_index("0"), None);
        assert_eq!(parse_request_index("01"), None);
        assert_eq!(parse_request_index("1000"), None);

        assert!(is_valid_relative_subpath("a/1-prompt.txt"));
        assert!(is_valid_relative_subpath("a/before/1.jsonl"));
        assert!(!is_valid_relative_subpath("/etc/passwd"));
        assert!(!is_valid_relative_subpath("a/../b"));
        assert!(!is_valid_relative_subpath("a//b"));
        assert!(!is_valid_relative_subpath("a/"));
        assert!(!is_valid_relative_subpath("a\0b"));
    }
}
