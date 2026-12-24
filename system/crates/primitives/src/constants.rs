//! Canonical system paths, protocol bounds, UIDs, and supported CLI lists.

pub const LAB_STATE_ROOT: &str = "/srv/lab";
pub const LAB_RUNTIME_ROOT: &str = "/run/lab";
pub const DEFAULT_CORE_BIN: &str = "/run/current-system/sw/bin/lab-host";
pub const DEFAULT_RESOLV_CONF: &str = "/etc/lab-resolv.conf";

pub const MAX_DEFINITION_BYTES: u64 = 16 << 20;
pub const MAX_JSON_LINE_BYTES: u64 = 4 << 20;
pub const MAX_JOB_PAYLOAD_BYTES: u64 = 64 << 20;
pub const MAX_JOB_RESULT_BYTES: u64 = 4 << 20;
pub const MAX_TURN_REQUEST_BYTES: u64 = 4 << 20;
pub const MAX_EXCERPT_BYTES: usize = 30_000;
pub const MAX_PENDING_INKLING_JOBS: usize = 16;
pub const MAX_KERNEL_TRACE_BYTES: u64 = 4 << 30;

pub const MAX_AGENTS: usize = 32;
pub const MAX_EXCLUDES: usize = 256;
pub const MAX_EXCLUDE_LEN: usize = 256;
pub const MAX_REQUESTS_PER_AGENT: usize = 100;
pub const MAX_REQUEST_BYTES: usize = 100_000;

pub const WORK_UID: u32 = 4000;
pub const WORK_GID: u32 = 4000;

pub const VM_DEVICE_OVERHEAD_MB: u64 = 512;
pub const AGENT_CLI_MEMORY_MB: u64 = 512;

pub const SUPPORTED_CLIS: [&str; 5] = ["shell", "claude", "codex", "agy", "inkling"];
pub const INKLING_EFFORTS: [&str; 7] = [
    "none", "minimal", "low", "medium", "high", "xhigh", "max",
];
