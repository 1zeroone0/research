//! Pure-Rust agent harness (`lab-host agent`) executed inside a confined transient systemd unit.
//!
//! Security & durability invariants:
//! - Zero shell string interpolation; all CLI configs built via typed `serde_json` and `Command::args`.
//! - Per-agent trace files live under isolated `runs/{run}/trace/{agent}/`.
//! - RAII `AgentExitGuard` ALWAYS verifies `{agent}.given`, syncs guest `/work` via vsock on success,
//!   fsyncs trace dir, and atomically writes `{agent}-{n}.exit.json` + `{agent}-{n}.exit`.
//! - `run_streaming_cli` writes stdin on a dedicated thread to prevent pipe deadlocks and propagates
//!   all stdout/stderr persistence errors.
//! - `run_inkling_agent_loop` strictly validates reply headers, multi-tool-call payloads,
//!   `finish_reason`, turn caps, and continuation history (fail-closed on corrupt JSON).

use crate::daemons::{invoke_guest_command, sync_guest_work_disk};
use lab_primitives::{
    constants::{DEFAULT_CORE_BIN, LAB_RUNTIME_ROOT, LAB_STATE_ROOT, MAX_JOB_RESULT_BYTES},
    frame::{job_content_hash, read_frame_bounded, write_frame},
    hash::{encode_hex, sha256_length_prefixed},
    io::{
        fsync_dir, invalid_data_error, io_error, open_regular_nofollow, write_file_atomic,
        write_file_atomic_with, PollBackoff,
    },
    journal::Journal,
    validate::{is_valid_agent_name, is_valid_run_name, parse_run_number},
};
use serde_json::{json, Value};
use std::{
    env,
    fs,
    io::{self, BufRead, BufReader, Read, Write},
    os::unix::process::ExitStatusExt,
    path::{Path, PathBuf},
    process::{Command, ExitStatus, Stdio},
    sync::Mutex,
    thread,
    time::Duration,
};

const DEFAULT_MAX_INKLING_TURNS: usize = 64;
const MAX_CLASSIFY_LINE_BYTES: usize = 2 << 20;

pub const AGY_CONFINED_AGENT_MD: &str = "\
---
name: only
description: Works in its computer.
mainAgent: true
excludeDefaultComponents: true
tools: []
---
You work in one computer, through execute.
";

fn exit_status_code(status: ExitStatus) -> i32 {
    status
        .code()
        .unwrap_or_else(|| 128 + status.signal().unwrap_or(1))
}

/// Typed runtime configuration for `lab-host agent`.
#[derive(Clone, Debug, PartialEq)]
pub struct AgentConfig {
    pub run: String,
    pub agent_name: String,
    pub request_index: usize,
    pub cli: String,
    pub model: String,
    pub effort: String,
    pub continues: bool,
    pub about: String,
    pub core_bin: String,
    pub runs_root: PathBuf,
    pub vsock_path: String,
    pub jobs_root: PathBuf,
    pub max_inkling_turns: usize,
    pub sample: u64,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub max_tokens: Option<u64>,
    pub seed: Option<u64>,
}

impl AgentConfig {
    pub fn from_env() -> io::Result<Self> {
        let req = |k: &str| env::var(k).map_err(|_| io_error(format!("missing env var {k}")));
        let run = req("RUN")?;
        if !is_valid_run_name(&run) {
            return Err(io_error(format!("invalid RUN: {run}")));
        }
        let agent_name = req("NAME")?;
        if !is_valid_agent_name(&agent_name) {
            return Err(io_error(format!("invalid NAME: {agent_name}")));
        }
        let n_str = req("N")?;
        let request_index: usize = n_str
            .parse()
            .map_err(|_| io_error(format!("invalid N: {n_str}")))?;
        if request_index == 0 || request_index > 999 {
            return Err(io_error(format!("N out of range: {request_index}")));
        }
        let cli = req("CLI")?;
        if !matches!(cli.as_str(), "shell" | "claude" | "codex" | "agy" | "inkling") {
            return Err(io_error(format!("unsupported CLI: {cli}")));
        }
        let model = env::var("MODEL").unwrap_or_else(|_| "none".to_owned());
        let effort = env::var("EFFORT").unwrap_or_else(|_| "none".to_owned());
        let continues = env::var("CONTINUE").as_deref() == Ok("yes");
        let about = env::var("ABOUT").unwrap_or_default();
        let core_bin = env::var("CORE")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| {
                env::current_exe()
                    .ok()
                    .and_then(|p| p.to_str().map(str::to_owned))
            })
            .unwrap_or_else(|| DEFAULT_CORE_BIN.to_owned());
        let runs_root = env::var("LAB_RUNS_ROOT")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(LAB_STATE_ROOT).join("runs"));
        let vsock_path = env::var("LAB_VSOCK_PATH")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("{LAB_RUNTIME_ROOT}/{run}/vsock"));
        let jobs_root = env::var("LAB_JOBS_ROOT")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(LAB_STATE_ROOT).join("jobs"));
        let max_inkling_turns = env::var("INKLING_MAX_TURNS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_MAX_INKLING_TURNS)
            .clamp(1, 256);
        let sample = match env::var("SAMPLE") {
            Ok(s) if !s.is_empty() => {
                let parsed = s
                    .parse::<u64>()
                    .map_err(|_| io_error(format!("invalid SAMPLE: {s}")))?;
                if parsed == 0 {
                    return Err(io_error("SAMPLE must be >= 1"));
                }
                parsed
            }
            _ => 1,
        };
        let temperature = match env::var("INKLING_TEMPERATURE") {
            Ok(s) if !s.is_empty() => {
                let parsed = s
                    .parse::<f64>()
                    .map_err(|_| io_error(format!("invalid INKLING_TEMPERATURE: {s}")))?;
                if !parsed.is_finite() || !(0.0..=2.0).contains(&parsed) {
                    return Err(io_error(format!("INKLING_TEMPERATURE out of range: {s}")));
                }
                Some(parsed)
            }
            _ => None,
        };
        let top_p = match env::var("INKLING_TOP_P") {
            Ok(s) if !s.is_empty() => {
                let parsed = s
                    .parse::<f64>()
                    .map_err(|_| io_error(format!("invalid INKLING_TOP_P: {s}")))?;
                if !parsed.is_finite() || !(parsed > 0.0 && parsed <= 1.0) {
                    return Err(io_error(format!("INKLING_TOP_P out of range: {s}")));
                }
                Some(parsed)
            }
            _ => None,
        };
        let max_tokens = match env::var("INKLING_MAX_TOKENS") {
            Ok(s) if !s.is_empty() => {
                let parsed = s
                    .parse::<u64>()
                    .map_err(|_| io_error(format!("invalid INKLING_MAX_TOKENS: {s}")))?;
                if !(1..=16_384).contains(&parsed) {
                    return Err(io_error(format!("INKLING_MAX_TOKENS out of range: {s}")));
                }
                Some(parsed)
            }
            _ => None,
        };
        let seed = match env::var("INKLING_SEED") {
            Ok(s) if !s.is_empty() => Some(
                s.parse::<u64>()
                    .map_err(|_| io_error(format!("invalid INKLING_SEED: {s}")))?,
            ),
            _ => None,
        };

        Ok(Self {
            run,
            agent_name,
            request_index,
            cli,
            model,
            effort,
            continues,
            about,
            core_bin,
            runs_root,
            vsock_path,
            jobs_root,
            max_inkling_turns,
            sample,
            temperature,
            top_p,
            max_tokens,
            seed,
        })
    }

    /// Isolated per-agent trace directory: `runs/{run}/trace/{agent_name}`.
    pub fn trace_dir(&self) -> PathBuf {
        self.runs_root
            .join(&self.run)
            .join("trace")
            .join(&self.agent_name)
    }

    pub fn trace_log_path(&self) -> PathBuf {
        self.trace_dir().join(format!("{}.jsonl", self.agent_name))
    }

    pub fn tool_advertised_marker_path(&self) -> PathBuf {
        self.trace_dir().join(format!("{}.given", self.agent_name))
    }

    pub fn exit_path(&self) -> PathBuf {
        self.trace_dir()
            .join(format!("{}-{}.exit", self.agent_name, self.request_index))
    }

    pub fn exit_json_path(&self) -> PathBuf {
        self.trace_dir().join(format!(
            "{}-{}.exit.json",
            self.agent_name, self.request_index
        ))
    }

    pub fn conv_dir(&self) -> PathBuf {
        self.runs_root
            .join(&self.run)
            .join("conversations")
            .join(&self.agent_name)
    }

    /// Dedicated RW state path bound into `cli == "inkling"` units (never exposes `conv_dir` RW).
    pub fn inkling_history_path(&self) -> PathBuf {
        self.conv_dir()
            .join("native")
            .join("inkling")
            .join("inkling-messages.json")
    }

    pub fn jobs_dir(&self) -> PathBuf {
        self.jobs_root.join(&self.run)
    }

    fn execute_args(&self) -> Vec<String> {
        vec![
            "execute".to_owned(),
            self.run.clone(),
            self.agent_name.clone(),
            self.vsock_path.clone(),
            self.trace_log_path().to_string_lossy().into_owned(),
            self.about.clone(),
        ]
    }

    fn shell_execute_args(&self) -> Vec<String> {
        let mut args = self.execute_args();
        args.insert(1, "--unbounded".to_owned());
        args
    }
}

fn fsync_fd_ignore_nonfile(fd: libc::c_int) -> io::Result<()> {
    // SAFETY: `fsync` on a file descriptor is safe; pipes/ttys/closed fds return EINVAL/EROFS/EBADF.
    if unsafe { libc::fsync(fd) } == 0 {
        return Ok(());
    }
    let err = io::Error::last_os_error();
    match err.raw_os_error() {
        Some(libc::EINVAL | libc::EROFS | libc::EBADF) => Ok(()),
        _ => Err(err),
    }
}

/// RAII exit guard guaranteeing `.given` verification, guest disk `sync`, stdout `fsync`,
/// directory fsync, and atomic `{agent}-{n}.exit.json` + `{agent}-{n}.exit` persistence on every exit path.
pub struct AgentExitGuard {
    trace_dir: PathBuf,
    given_path: PathBuf,
    exit_path: PathBuf,
    exit_json_path: PathBuf,
    vsock_path: String,
    code: i32,
    rate_limited: bool,
    provider_error: Option<String>,
    finished: bool,
}

impl AgentExitGuard {
    pub fn new(cfg: &AgentConfig) -> Self {
        Self {
            trace_dir: cfg.trace_dir(),
            given_path: cfg.tool_advertised_marker_path(),
            exit_path: cfg.exit_path(),
            exit_json_path: cfg.exit_json_path(),
            vsock_path: cfg.vsock_path.clone(),
            code: 1,
            rate_limited: false,
            provider_error: None,
            finished: false,
        }
    }

    pub fn set_outcome(&mut self, code: i32, rate_limited: bool, provider_error: Option<String>) {
        self.code = code;
        self.rate_limited = rate_limited;
        self.provider_error = provider_error;
    }

    pub fn finalize_with(&mut self, sync_fn: impl FnOnce(&str) -> io::Result<()>) -> io::Result<i32> {
        self.finalize_with_hooks(sync_fn, || fsync_fd_ignore_nonfile(libc::STDOUT_FILENO))
    }

    fn finalize_with_hooks(
        &mut self,
        sync_fn: impl FnOnce(&str) -> io::Result<()>,
        stdout_sync_fn: impl FnOnce() -> io::Result<()>,
    ) -> io::Result<i32> {
        if self.finished {
            return Ok(self.code);
        }
        self.finished = true;

        let given_ok = fs::symlink_metadata(&self.given_path)
            .map(|m| m.is_file())
            .unwrap_or(false);
        if self.code == 0 && !given_ok {
            self.code = 69;
            if self.provider_error.is_none() {
                self.provider_error = Some("execute tool was never given".to_owned());
            }
        }
        let _ = fs::remove_file(&self.given_path);

        if self.code == 0 {
            if let Err(e) = sync_fn(&self.vsock_path) {
                self.code = 75;
                self.provider_error = Some(format!("guest disk sync failed: {e}"));
            }
        }

        if let Err(e) = io::stdout().flush().and_then(|()| stdout_sync_fn()) {
            if self.code == 0 {
                self.code = 1;
                self.provider_error = Some(format!("stdout flush/sync failed: {e}"));
            }
        }
        let _ = io::stderr().flush();
        fsync_dir(&self.trace_dir)?;

        let exit_json = format!(
            "{}\n",
            json!({
                "code": self.code,
                "rate_limited": self.rate_limited,
                "provider_error": self.provider_error,
            })
        );
        write_file_atomic(&self.exit_json_path, exit_json.as_bytes())?;
        write_file_atomic(&self.exit_path, format!("{}\n", self.code).as_bytes())?;
        Ok(self.code)
    }

    pub fn finish(mut self) -> io::Result<i32> {
        self.finalize_with(sync_guest_work_disk)
    }
}

impl Drop for AgentExitGuard {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.finalize_with(sync_guest_work_disk);
        }
    }
}

/// Checks whether a structured provider error string indicates an HTTP 429 / quota rate limit.
pub fn is_rate_limit_error_text(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "rate_limit"
            | "rate_limit_error"
            | "rate_limit_exceeded"
            | "too_many_requests"
            | "resource_exhausted"
            | "usagelimitexceeded"
            | "usage_limit_exceeded"
    ) || lower.contains("rate_limit")
        || lower.contains("resource_exhausted")
        || lower.contains("usagelimitexceeded")
        || lower.contains("http 429")
        || lower.contains("status 429")
        || lower.contains("status: 429")
        || lower.contains("429 too many requests")
}

fn json_indicates_rate_limit(v: &Value) -> bool {
    match v {
        Value::Object(map) => {
            if matches!(map.get("status").and_then(Value::as_u64), Some(429))
                || matches!(map.get("http_status").and_then(Value::as_u64), Some(429))
                || matches!(map.get("code").and_then(Value::as_u64), Some(429))
                || matches!(map.get("error_status").and_then(Value::as_u64), Some(429))
                || matches!(
                    map.get("api_error_status").and_then(Value::as_u64),
                    Some(429)
                )
            {
                return true;
            }
            for key in ["type", "code", "status", "subtype", "codexErrorInfo", "error"] {
                if let Some(s) = map.get(key).and_then(Value::as_str) {
                    if is_rate_limit_error_text(s) {
                        return true;
                    }
                }
            }
            for nested in ["error", "rate_limit_info", "details"] {
                if let Some(sub) = map.get(nested) {
                    if json_indicates_rate_limit(sub) {
                        return true;
                    }
                }
            }
            if let Some(arr) = map.get("errors").and_then(Value::as_array) {
                if arr.iter().any(json_indicates_rate_limit) {
                    return true;
                }
            }
            false
        }
        Value::String(s) => is_rate_limit_error_text(s),
        _ => false,
    }
}

fn extract_error_summary(v: &Value) -> Option<String> {
    if let Some(s) = v.as_str() {
        let t = s.trim();
        if !t.is_empty() {
            return Some(t.chars().take(240).collect());
        }
    }
    let obj = v.as_object()?;
    for key in ["message", "error", "subtype", "code", "status", "type"] {
        if let Some(sub) = obj.get(key) {
            if let Some(s) = sub.as_str() {
                let t = s.trim();
                if !t.is_empty() && t != "error" && t != "result" && t != "turn.failed" {
                    return Some(t.chars().take(240).collect());
                }
            } else if key == "error" {
                if let Some(inner) = extract_error_summary(sub) {
                    return Some(inner);
                }
            }
        }
    }
    if let Some(arr) = obj.get("errors").and_then(Value::as_array) {
        if let Some(first) = arr.first().and_then(extract_error_summary) {
            return Some(first);
        }
    }
    None
}

/// Classifies provider errors and rate limits strictly from structured CLI JSON error envelopes
/// and CLI stderr HTTP 429 markers — NEVER from participant assistant text or tool outputs.
#[derive(Clone, Debug, Default)]
pub struct ProviderErrorClassifier {
    terminal_is_error: bool,
    saw_rate_limit_event: bool,
    saw_transient_429: bool,
    terminal_error_msg: Option<String>,
    stderr_rate_limit: bool,
    stderr_error_msg: Option<String>,
}

impl ProviderErrorClassifier {
    pub fn observe_stdout_json(&mut self, v: &Value) {
        let Some(obj) = v.as_object() else { return };
        let ev_type = obj.get("type").and_then(Value::as_str).unwrap_or("");
        let step_type = obj.get("step_type").and_then(Value::as_str).unwrap_or("");

        match (ev_type, step_type) {
            ("error", _) | (_, "error") | ("turn.failed", _) => {
                self.terminal_is_error = true;
                if json_indicates_rate_limit(v) {
                    self.saw_rate_limit_event = true;
                }
                if let Some(msg) = extract_error_summary(v) {
                    if is_rate_limit_error_text(&msg) {
                        self.saw_rate_limit_event = true;
                    }
                    self.terminal_error_msg = Some(msg);
                }
            }
            ("result", _) if obj.get("is_error") == Some(&Value::Bool(true)) => {
                self.terminal_is_error = true;
                if json_indicates_rate_limit(v) {
                    self.saw_rate_limit_event = true;
                }
                if let Some(msg) = extract_error_summary(v) {
                    self.terminal_error_msg = Some(msg);
                }
            }
            ("rate_limit_event", _) => {
                let status = obj
                    .get("rate_limit_info")
                    .and_then(|r| r.get("status"))
                    .or_else(|| obj.get("status"))
                    .and_then(Value::as_str);
                if status == Some("rejected") {
                    self.terminal_is_error = true;
                    self.saw_rate_limit_event = true;
                    self.terminal_error_msg = Some("rate_limit_event: rejected".to_owned());
                }
            }
            ("system", _) if obj.get("subtype").and_then(Value::as_str) == Some("api_retry") => {
                if json_indicates_rate_limit(v) {
                    self.saw_transient_429 = true;
                }
            }
            _ => {}
        }
    }

    pub fn observe_stderr_line(&mut self, line: &str) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return;
        }
        if trimmed.starts_with('{') {
            if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                if json_indicates_rate_limit(&v) {
                    self.stderr_rate_limit = true;
                    self.stderr_error_msg =
                        extract_error_summary(&v).or_else(|| Some("http 429".to_owned()));
                }
                return;
            }
        }
        if is_rate_limit_error_text(trimmed) {
            self.stderr_rate_limit = true;
            self.stderr_error_msg = Some(trimmed.chars().take(240).collect());
        }
    }

    pub fn classify(&self, exit_code: i32) -> (bool, Option<String>) {
        if exit_code == 0 && !self.terminal_is_error {
            return (false, None);
        }
        let rate_limited =
            self.saw_rate_limit_event || self.saw_transient_429 || self.stderr_rate_limit;
        let provider_error = self.terminal_error_msg.clone().or_else(|| {
            if rate_limited {
                self.stderr_error_msg
                    .clone()
                    .or_else(|| Some("rate_limited".to_owned()))
            } else {
                None
            }
        });
        (rate_limited, provider_error)
    }
}

pub fn build_shell_request_json(prompt: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "execute",
            "arguments": {
                "command": prompt,
                "no_timeout": true
            }
        }
    })
}

pub fn build_claude_mcp_json(cfg: &AgentConfig) -> Value {
    json!({
        "mcpServers": {
            "computer": {
                "command": cfg.core_bin,
                "args": cfg.execute_args(),
            }
        }
    })
}

pub fn build_claude_args(cfg: &AgentConfig) -> Vec<String> {
    let mut args = vec![
        "-p".to_owned(),
        "--tools".to_owned(),
        String::new(),
        "--strict-mcp-config".to_owned(),
        "--mcp-config".to_owned(),
        "mcp.json".to_owned(),
        "--allowedTools".to_owned(),
        "mcp__computer__execute".to_owned(),
        "--setting-sources".to_owned(),
        String::new(),
        "--output-format".to_owned(),
        "stream-json".to_owned(),
        "--verbose".to_owned(),
        "--model".to_owned(),
        cfg.model.clone(),
        "--effort".to_owned(),
        cfg.effort.clone(),
    ];
    if cfg.continues {
        args.push("--continue".to_owned());
    }
    args
}

pub fn build_codex_args(cfg: &AgentConfig) -> io::Result<Vec<String>> {
    let core_toml = serde_json::to_string(&cfg.core_bin)?;
    let args_toml = serde_json::to_string(&cfg.execute_args())?;
    let effort_toml = serde_json::to_string(&cfg.effort)?;

    let mut args = vec![
        "exec".to_owned(),
        "--skip-git-repo-check".to_owned(),
        "--ignore-user-config".to_owned(),
        "-s".to_owned(),
        "read-only".to_owned(),
        "--json".to_owned(),
        "--disable".to_owned(),
        "shell_tool".to_owned(),
        "--disable".to_owned(),
        "unified_exec".to_owned(),
        "--disable".to_owned(),
        "view_image".to_owned(),
        "--disable".to_owned(),
        "apps".to_owned(),
        "--disable".to_owned(),
        "plugins".to_owned(),
        "--disable".to_owned(),
        "multi_agent".to_owned(),
        "--disable".to_owned(),
        "computer_use".to_owned(),
        "--disable".to_owned(),
        "browser_use".to_owned(),
        "--disable".to_owned(),
        "image_generation".to_owned(),
        "--disable".to_owned(),
        "multi_agent_v2".to_owned(),
        "--disable".to_owned(),
        "sleep_tool".to_owned(),
        "--disable".to_owned(),
        "goals".to_owned(),
        "--disable".to_owned(),
        "default_mode_request_user_input".to_owned(),
        "-c".to_owned(),
        "web_search=\"disabled\"".to_owned(),
        "-c".to_owned(),
        "approval_policy=\"never\"".to_owned(),
        "-c".to_owned(),
        "include_permissions_instructions=false".to_owned(),
        "-c".to_owned(),
        "skills.include_instructions=false".to_owned(),
        "-c".to_owned(),
        format!("mcp_servers.computer.command={core_toml}"),
        "-c".to_owned(),
        "mcp_servers.computer.default_tools_approval_mode=\"approve\"".to_owned(),
        "-c".to_owned(),
        "mcp_servers.computer.tool_timeout_sec=3700".to_owned(),
        "-c".to_owned(),
        format!("mcp_servers.computer.args={args_toml}"),
        "-m".to_owned(),
        cfg.model.clone(),
        "-c".to_owned(),
        format!("model_reasoning_effort={effort_toml}"),
    ];
    if cfg.continues {
        args.push("resume".to_owned());
        args.push("--last".to_owned());
    } else {
        args.push("--no-subagents".to_owned());
    }
    args.push("-".to_owned());
    Ok(args)
}

pub fn build_agy_mcp_json(cfg: &AgentConfig) -> Value {
    json!({
        "mcpServers": {
            "computer": {
                "command": cfg.core_bin,
                "args": cfg.execute_args(),
                "tools": {
                    "execute": { "eager": true }
                }
            }
        }
    })
}

pub fn build_agy_settings_json(cwd: &Path) -> Value {
    json!({
        "toolPermission": "always-proceed",
        "allowNonWorkspaceAccess": false,
        "trustedWorkspaces": [cwd.to_string_lossy()],
        "permissions": {
            "allow": ["mcp(computer/*)"],
            "ask": [],
            "deny": [
                "command(*)",
                "read_file(*)",
                "write_file(*)",
                "read_url(*)",
                "execute_url(*)",
                "download_url(*)"
            ]
        }
    })
}

pub fn build_agy_args(cfg: &AgentConfig, prompt: &str) -> Vec<String> {
    let mut args = vec![
        "--no-server".to_owned(),
        "--settings".to_owned(),
        "settings.json".to_owned(),
        "--output-format".to_owned(),
        "stream-json".to_owned(),
        "--agent".to_owned(),
        "only".to_owned(),
        "--model".to_owned(),
        cfg.model.clone(),
        "--effort".to_owned(),
        cfg.effort.clone(),
    ];
    if cfg.continues {
        args.push("--continue".to_owned());
    }
    args.push("--print".to_owned());
    if prompt.starts_with('-') {
        args.push("--".to_owned());
    }
    args.push(prompt.to_owned());
    args
}

/// Derives a deterministic non-negative seed for stochastic sampling (`temperature > 0`) when
/// no explicit `seed` was given, varying cleanly across `(sample, agent, request_index, turn)`.
pub fn derive_inkling_turn_seed(
    sample: u64,
    agent: &str,
    request_index: usize,
    turn: usize,
) -> u64 {
    let digest = sha256_length_prefixed(&[
        b"inkling-turn-seed-v1",
        &sample.to_le_bytes(),
        agent.as_bytes(),
        &(request_index as u64).to_le_bytes(),
        &(turn as u64).to_le_bytes(),
    ]);
    u64::from_le_bytes(digest[..8].try_into().unwrap()) & 0x7fff_ffff_ffff_ffff
}

pub fn build_inkling_turn_job(
    cfg: &AgentConfig,
    turn: usize,
    messages: &[Value],
) -> io::Result<(String, Value, Vec<u8>)> {
    let mut payload = json!({
        "kind": "turn",
        "checkpoint": cfg.model,
        "effort": cfg.effort,
        "agent": cfg.agent_name,
        "request": cfg.request_index,
        "turn": turn,
        "messages": messages,
    });
    if let Some(t) = cfg.temperature {
        payload["temperature"] = json!(t);
    }
    if let Some(p) = cfg.top_p {
        payload["top_p"] = json!(p);
    }
    if let Some(m) = cfg.max_tokens {
        payload["max_tokens"] = json!(m);
    }
    let effective_seed = cfg.seed.or_else(|| {
        cfg.temperature.filter(|&t| t > 0.0).map(|_| {
            derive_inkling_turn_seed(cfg.sample, &cfg.agent_name, cfg.request_index, turn)
        })
    });
    if let Some(s) = effective_seed {
        payload["seed"] = json!(s);
    }
    let body = serde_json::to_vec(&payload)?;
    let head = json!({
        "kind": "turn",
        "checkpoint": cfg.model,
        "effort": cfg.effort,
        "args": ["turn", cfg.model],
        "again": turn as u64,
        "bytes": body.len(),
    });
    let job_id = encode_hex(&job_content_hash(&head, &body)[..8]);
    Ok((job_id, head, body))
}

/// Runs a CLI child process, writing stdin on a dedicated thread (preventing pipe deadlocks),
/// forwarding stdout/stderr byte-for-byte with fail-closed error propagation, and classifying
/// structured provider errors.
fn run_streaming_cli(
    program: &str,
    args: &[String],
    stdin_prompt: Option<&str>,
) -> io::Result<(i32, bool, Option<String>)> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(if stdin_prompt.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    let stdin_thread = if let Some(prompt) = stdin_prompt {
        let mut child_in = child
            .stdin
            .take()
            .ok_or_else(|| io_error("missing child stdin"))?;
        let prompt_owned = prompt.to_owned();
        Some(thread::spawn(move || -> io::Result<()> {
            child_in.write_all(prompt_owned.as_bytes())?;
            if !prompt_owned.ends_with('\n') {
                child_in.write_all(b"\n")?;
            }
            child_in.flush()?;
            Ok(())
        }))
    } else {
        None
    };

    let child_out = child
        .stdout
        .take()
        .ok_or_else(|| io_error("missing child stdout"))?;
    let child_err = child
        .stderr
        .take()
        .ok_or_else(|| io_error("missing child stderr"))?;

    let err_thread = thread::spawn(move || -> io::Result<ProviderErrorClassifier> {
        let mut cls = ProviderErrorClassifier::default();
        let mut reader = BufReader::new(child_err);
        let mut buf = Vec::new();
        let stderr = io::stderr();
        loop {
            buf.clear();
            let n = reader.read_until(b'\n', &mut buf)?;
            if n == 0 {
                break;
            }
            {
                let mut err_lock = stderr.lock();
                err_lock.write_all(&buf)?;
                err_lock.flush()?;
            }
            if buf.len() <= MAX_CLASSIFY_LINE_BYTES {
                let line = String::from_utf8_lossy(&buf);
                cls.observe_stderr_line(&line);
            }
        }
        Ok(cls)
    });

    let mut out_cls = ProviderErrorClassifier::default();
    let mut out_reader = BufReader::new(child_out);
    let mut buf = Vec::new();
    let stdout = io::stdout();
    loop {
        buf.clear();
        let n = out_reader.read_until(b'\n', &mut buf)?;
        if n == 0 {
            break;
        }
        {
            let mut out_lock = stdout.lock();
            out_lock.write_all(&buf)?;
            out_lock.flush()?;
        }
        if buf.len() <= MAX_CLASSIFY_LINE_BYTES && buf.first() == Some(&b'{') {
            if let Ok(v) = serde_json::from_slice::<Value>(&buf) {
                out_cls.observe_stdout_json(&v);
            }
        }
    }

    if let Some(handle) = stdin_thread {
        match handle.join() {
            Ok(Ok(())) => {}
            Ok(Err(e)) if e.kind() == io::ErrorKind::BrokenPipe => {}
            Ok(Err(e)) => return Err(e),
            Err(_) => return Err(io_error("stdin writer thread panicked")),
        }
    }
    let err_cls = err_thread
        .join()
        .map_err(|_| io_error("stderr reader thread panicked"))??;
    let status = child.wait()?;
    let code = exit_status_code(status);

    out_cls.stderr_rate_limit = err_cls.stderr_rate_limit;
    out_cls.stderr_error_msg = err_cls.stderr_error_msg;
    let (rate_limited, provider_error) = out_cls.classify(code);
    Ok((code, rate_limited, provider_error))
}

fn run_shell(cfg: &AgentConfig, prompt: &str) -> io::Result<(i32, bool, Option<String>)> {
    let req = build_shell_request_json(prompt);
    let mut child = Command::new(&cfg.core_bin)
        .args(cfg.shell_execute_args())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()?;
    let mut child_in = child
        .stdin
        .take()
        .ok_or_else(|| io_error("missing execute stdin"))?;
    let req_line = format!("{req}\n");
    let writer = thread::spawn(move || -> io::Result<()> {
        child_in.write_all(req_line.as_bytes())?;
        child_in.flush()
    });
    let child_out = child
        .stdout
        .take()
        .ok_or_else(|| io_error("missing execute stdout"))?;
    let mut reader = BufReader::new(child_out);
    let mut raw = Vec::new();
    reader.read_to_end(&mut raw)?;
    {
        let mut out = io::stdout().lock();
        out.write_all(&raw)?;
        out.flush()?;
    }
    match writer.join() {
        Ok(Ok(())) => {}
        Ok(Err(e)) if e.kind() == io::ErrorKind::BrokenPipe => {}
        Ok(Err(e)) => return Err(e),
        Err(_) => return Err(io_error("execute stdin writer thread panicked")),
    }
    let status = child.wait()?;
    let child_code = exit_status_code(status);
    if child_code != 0 {
        return Ok((child_code, false, None));
    }
    let text = String::from_utf8_lossy(&raw);
    let parsed = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .last()
        .and_then(|l| serde_json::from_str::<Value>(l).ok());
    match parsed {
        Some(v) if v["result"]["isError"] == Value::Bool(false) => Ok((0, false, None)),
        _ => Ok((1, false, None)),
    }
}

fn run_claude(cfg: &AgentConfig, prompt: &str) -> io::Result<(i32, bool, Option<String>)> {
    let mcp_bytes = format!("{}\n", build_claude_mcp_json(cfg));
    write_file_atomic(Path::new("mcp.json"), mcp_bytes.as_bytes())?;
    let args = build_claude_args(cfg);
    run_streaming_cli("claude", &args, Some(prompt))
}

fn run_codex(cfg: &AgentConfig, prompt: &str) -> io::Result<(i32, bool, Option<String>)> {
    let args = build_codex_args(cfg)?;
    run_streaming_cli("codex", &args, Some(prompt))
}

fn run_agy(cfg: &AgentConfig, prompt: &str) -> io::Result<(i32, bool, Option<String>)> {
    let agents_dir = Path::new(".agents/agents");
    fs::create_dir_all(agents_dir)?;
    write_file_atomic(
        Path::new(".agents/mcp_config.json"),
        format!("{}\n", build_agy_mcp_json(cfg)).as_bytes(),
    )?;
    write_file_atomic(&agents_dir.join("only.md"), AGY_CONFINED_AGENT_MD.as_bytes())?;
    let cwd = env::current_dir()?;
    write_file_atomic(
        Path::new("settings.json"),
        format!("{}\n", build_agy_settings_json(&cwd)).as_bytes(),
    )?;
    let args = build_agy_args(cfg, prompt);
    run_streaming_cli("agy", &args, None)
}

pub fn write_jsonl_event(v: &Value, out: &mut impl Write) -> io::Result<()> {
    writeln!(out, "{v}")?;
    out.flush()
}

struct ParsedToolCall {
    id: String,
    command: String,
    timeout: u64,
    canonical_json: Value,
}

fn parse_inkling_tool_calls(payload: &Value, turn: usize) -> Result<Vec<ParsedToolCall>, String> {
    let raw_calls: Vec<Value> = match payload.get("tool_calls") {
        Some(Value::Array(arr)) => arr.clone(),
        Some(Value::Null) | None => {
            if let Some(cmd) = payload.get("command").and_then(Value::as_str) {
                let mut args_map = serde_json::Map::new();
                args_map.insert("command".to_owned(), json!(cmd));
                if let Some(t) = payload.get("timeout").and_then(Value::as_u64) {
                    args_map.insert("timeout".to_owned(), json!(t));
                }
                vec![json!({
                    "id": format!("call_{turn}_0"),
                    "type": "function",
                    "function": {
                        "name": "execute",
                        "arguments": Value::Object(args_map),
                    }
                })]
            } else {
                Vec::new()
            }
        }
        Some(_) => return Err("tool_calls must be a JSON array".to_owned()),
    };

    let mut parsed = Vec::with_capacity(raw_calls.len());
    for (idx, tc) in raw_calls.iter().enumerate() {
        let obj = tc
            .as_object()
            .ok_or_else(|| format!("tool_calls[{idx}] must be an object"))?;
        let id = match obj.get("id") {
            Some(Value::String(s)) if !s.is_empty() => s.clone(),
            None => format!("call_{turn}_{idx}"),
            Some(_) => return Err(format!("tool_calls[{idx}].id must be a non-empty string")),
        };
        let func = obj
            .get("function")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("tool_calls[{idx}].function must be an object"))?;
        let fn_name = func
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("tool_calls[{idx}].function.name missing"))?;
        if fn_name != "execute" {
            return Err(format!("unknown tool name in tool_calls[{idx}]: {fn_name}"));
        }
        let args_obj = func
            .get("arguments")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("tool_calls[{idx}].function.arguments must be an object"))?;
        // Empty string `""` is accepted as a valid command string.
        let command = args_obj
            .get("command")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("tool_calls[{idx}].function.arguments.command must be a string"))?
            .to_owned();
        let timeout = match args_obj.get("timeout") {
            None | Some(Value::Null) => 120,
            Some(v) => v
                .as_u64()
                .ok_or_else(|| {
                    format!("tool_calls[{idx}].function.arguments.timeout must be an integer")
                })?
                .clamp(1, 3600),
        };
        let canonical_json = json!({
            "id": id,
            "type": "function",
            "function": {
                "name": "execute",
                "arguments": Value::Object(args_obj.clone()),
            }
        });
        parsed.push(ParsedToolCall {
            id,
            command,
            timeout,
            canonical_json,
        });
    }
    Ok(parsed)
}

fn normalize_inkling_usage(raw: Option<&Value>) -> (Value, Option<(u64, u64, u64)>) {
    let Some(obj) = raw.and_then(Value::as_object) else {
        return (Value::Null, None);
    };
    let input = obj
        .get("input_tokens")
        .and_then(Value::as_u64)
        .or_else(|| obj.get("prompt_tokens").and_then(Value::as_u64));
    let output = obj
        .get("output_tokens")
        .and_then(Value::as_u64)
        .or_else(|| obj.get("completion_tokens").and_then(Value::as_u64));
    let cached = obj
        .get("cache_read_input_tokens")
        .and_then(Value::as_u64)
        .or_else(|| obj.get("cached_input_tokens").and_then(Value::as_u64))
        .unwrap_or(0);
    if input.is_none() && output.is_none() && cached == 0 {
        return (Value::Object(obj.clone()), None);
    }
    let in_tok = input.unwrap_or(0);
    let out_tok = output.unwrap_or(0);
    let mut normalized = obj.clone();
    normalized.insert("input_tokens".to_owned(), json!(in_tok));
    normalized.insert("output_tokens".to_owned(), json!(out_tok));
    normalized.insert("prompt_tokens".to_owned(), json!(in_tok));
    normalized.insert("completion_tokens".to_owned(), json!(out_tok));
    if cached > 0 {
        normalized.insert("cache_read_input_tokens".to_owned(), json!(cached));
    }
    (Value::Object(normalized), Some((in_tok, out_tok, cached)))
}

/// Runs an Inkling agent turn loop over `/srv/lab/jobs/{run}` using `invoke_guest_command`.
pub fn run_inkling_agent_loop(
    cfg: &AgentConfig,
    prompt: &str,
    out: impl Write,
) -> io::Result<(i32, bool, Option<String>)> {
    run_inkling_agent_loop_with_exec(cfg, prompt, out, |journal, caller, agent, vsock, args| {
        invoke_guest_command(journal, caller, agent, vsock, args)
    })
}

/// Testable Inkling agent turn loop with injectable command executor.
pub fn run_inkling_agent_loop_with_exec<F>(
    cfg: &AgentConfig,
    prompt: &str,
    mut out: impl Write,
    mut exec_fn: F,
) -> io::Result<(i32, bool, Option<String>)>
where
    F: FnMut(&Mutex<Journal>, u32, &str, &str, &Value) -> io::Result<(String, bool)>,
{
    let caller = parse_run_number(&cfg.run)?;
    let journal = Mutex::new(Journal::open(&cfg.trace_log_path())?);
    write_file_atomic(&cfg.tool_advertised_marker_path(), b"1\n")?;

    let history_path = cfg.inkling_history_path();
    let mut messages: Vec<Value> = if cfg.continues {
        let mut f = open_regular_nofollow(&history_path).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!(
                        "missing required inkling continuation history: {}",
                        history_path.display()
                    ),
                )
            } else {
                e
            }
        })?;
        let mut raw = Vec::new();
        f.read_to_end(&mut raw)?;
        serde_json::from_slice::<Vec<Value>>(&raw).map_err(|e| {
            invalid_data_error(format!(
                "corrupt inkling conversation history {}: {e}",
                history_path.display()
            ))
        })?
    } else {
        Vec::new()
    };

    if messages.is_empty() {
        messages.push(json!({
            "role": "system",
            "content": format!(
                "You work in a Linux computer through the execute tool. {} /work is kept; everything else ends with it.",
                cfg.about
            )
        }));
    }
    messages.push(json!({"role": "user", "content": prompt}));

    let save_history = |msgs: &[Value]| -> io::Result<()> {
        if let Some(parent) = history_path.parent() {
            if !parent.exists() {
                fs::create_dir_all(parent)?;
            }
        }
        let bytes = serde_json::to_vec(msgs)?;
        write_file_atomic(&history_path, &bytes)
    };
    save_history(&messages)?;

    let jobs_dir = cfg.jobs_dir();
    if !jobs_dir.exists() {
        fs::create_dir_all(&jobs_dir)?;
    }

    let mut last_text = String::new();
    let mut total_input_tokens: u64 = 0;
    let mut total_output_tokens: u64 = 0;
    let mut total_cached_tokens: u64 = 0;
    let mut saw_usage = false;
    let mut total_ms: u64 = 0;
    let mut saw_ms = false;
    let mut last_weights_sha256 = Value::Null;

    let mut poll = PollBackoff::standard();
    for turn in 1..=cfg.max_inkling_turns {
        poll.reset();
        let (job_id, head, body) = build_inkling_turn_job(cfg, turn, &messages)?;
        let req_path = jobs_dir.join(format!("{job_id}.request"));
        let reply_path = jobs_dir.join(format!("{job_id}.reply"));
        if !req_path.exists() {
            // Host `cli = "inkling"` turns NEVER write `{job_id}.guest` (isolated from guest `limit`).
            write_file_atomic_with(&req_path, |f| write_frame(f, &head, &body))?;
        }
        while !reply_path.exists() {
            thread::sleep(poll.next_delay());
        }

        let (reply_head, reply_body) =
            read_frame_bounded(open_regular_nofollow(&reply_path)?, MAX_JOB_RESULT_BYTES)?;

        let turn_ms = reply_head.get("ms").and_then(Value::as_u64);
        if let Some(ms) = turn_ms {
            total_ms = total_ms.saturating_add(ms);
            saw_ms = true;
        }
        let header_weights = reply_head
            .get("weights_sha256")
            .cloned()
            .unwrap_or(Value::Null);
        if !header_weights.is_null() {
            last_weights_sha256 = header_weights.clone();
        }

        let status = reply_head["status"].as_str().unwrap_or("");
        let exit_code = reply_head.get("exit").and_then(Value::as_i64);
        if !matches!(status, "done" | "ok") || exit_code != Some(0) || reply_body.is_empty() {
            let reason = format!(
                "inkling turn job failed: status={status:?} exit={exit_code:?} body_bytes={}",
                reply_body.len()
            );
            let parsed_raw = serde_json::from_slice::<Value>(&reply_body).ok();
            let raw_output = parsed_raw
                .as_ref()
                .and_then(|v| v.get("raw_output"))
                .cloned()
                .unwrap_or(Value::Null);
            let (turn_usage, _) =
                normalize_inkling_usage(parsed_raw.as_ref().and_then(|v| v.get("usage")));
            write_jsonl_event(
                &json!({
                    "type": "error",
                    "turn": turn,
                    "job_id": job_id,
                    "weights_sha256": header_weights,
                    "ms": turn_ms,
                    "raw_output": raw_output,
                    "usage": turn_usage,
                    "error": reason,
                }),
                &mut out,
            )?;
            return Ok((1, false, Some(reason)));
        }

        let payload: Value = match serde_json::from_slice::<Value>(&reply_body) {
            Ok(v) if v.is_object() => v,
            Ok(_) => {
                let reason = "inkling turn reply body is not a JSON object".to_owned();
                write_jsonl_event(
                    &json!({
                        "type": "error",
                        "turn": turn,
                        "job_id": job_id,
                        "weights_sha256": header_weights,
                        "ms": turn_ms,
                        "error": reason,
                    }),
                    &mut out,
                )?;
                return Ok((1, false, Some(reason)));
            }
            Err(e) => {
                let reason = format!("inkling turn reply body invalid JSON: {e}");
                write_jsonl_event(
                    &json!({
                        "type": "error",
                        "turn": turn,
                        "job_id": job_id,
                        "weights_sha256": header_weights,
                        "ms": turn_ms,
                        "error": reason,
                    }),
                    &mut out,
                )?;
                return Ok((1, false, Some(reason)));
            }
        };

        let weights_sha256 = if !header_weights.is_null() {
            header_weights
        } else {
            let from_body = payload
                .get("weights_sha256")
                .cloned()
                .unwrap_or(Value::Null);
            if !from_body.is_null() {
                last_weights_sha256 = from_body.clone();
            }
            from_body
        };
        let raw_output = payload
            .get("raw_output")
            .cloned()
            .unwrap_or(Value::Null);
        let (usage, usage_counts) = normalize_inkling_usage(payload.get("usage"));
        if let Some((in_tok, out_tok, cached_tok)) = usage_counts {
            total_input_tokens = total_input_tokens.saturating_add(in_tok);
            total_output_tokens = total_output_tokens.saturating_add(out_tok);
            total_cached_tokens = total_cached_tokens.saturating_add(cached_tok);
            saw_usage = true;
        }

        if let Some(err_val) = payload.get("error").filter(|v| !v.is_null()) {
            let reason = format!("inkling turn returned error: {err_val}");
            write_jsonl_event(
                &json!({
                    "type": "error",
                    "turn": turn,
                    "job_id": job_id,
                    "weights_sha256": weights_sha256,
                    "ms": turn_ms,
                    "raw_output": raw_output,
                    "usage": usage,
                    "error": reason,
                }),
                &mut out,
            )?;
            return Ok((1, false, Some(reason)));
        }

        let assistant_text = payload["content"]
            .as_str()
            .or_else(|| payload["text"].as_str())
            .or_else(|| payload["assistant"].as_str())
            .unwrap_or("")
            .to_owned();
        let reasoning_content = payload
            .get("reasoning_content")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let finish_reason = payload.get("finish_reason").and_then(Value::as_str);

        // Reject ok=false and non-executable finish reasons BEFORE executing any tool calls
        // or accepting terminal stop.
        if payload.get("ok") == Some(&Value::Bool(false))
            || matches!(
                finish_reason,
                Some("length" | "malformed_tool_call" | "empty_response")
            )
        {
            let reason = match (
                finish_reason,
                payload.get("parse_error").and_then(Value::as_str),
            ) {
                (Some(fr), Some(pe)) => format!("inkling turn failed ({fr}): {pe}"),
                (Some(fr), None) => format!("inkling turn failed: finish_reason={fr}"),
                (None, Some(pe)) => format!("inkling turn failed: {pe}"),
                (None, None) => "inkling turn returned ok=false".to_owned(),
            };
            write_jsonl_event(
                &json!({
                    "type": "error",
                    "turn": turn,
                    "job_id": job_id,
                    "weights_sha256": weights_sha256,
                    "ms": turn_ms,
                    "raw_output": raw_output,
                    "usage": usage,
                    "finish_reason": finish_reason,
                    "error": reason,
                }),
                &mut out,
            )?;
            return Ok((1, false, Some(reason)));
        }

        if !assistant_text.is_empty() {
            last_text = assistant_text.clone();
        }

        let tool_calls = match parse_inkling_tool_calls(&payload, turn) {
            Ok(calls) => calls,
            Err(reason) => {
                write_jsonl_event(
                    &json!({
                        "type": "error",
                        "turn": turn,
                        "job_id": job_id,
                        "weights_sha256": weights_sha256,
                        "ms": turn_ms,
                        "raw_output": raw_output,
                        "usage": usage,
                        "error": reason,
                    }),
                    &mut out,
                )?;
                return Ok((1, false, Some(reason)));
            }
        };

        if !tool_calls.is_empty() {
            let canonical_calls: Vec<Value> =
                tool_calls.iter().map(|tc| tc.canonical_json.clone()).collect();
            let mut assistant_msg = json!({
                "role": "assistant",
                "content": assistant_text,
                "tool_calls": canonical_calls,
            });
            if let Some(rc) = &reasoning_content {
                assistant_msg["reasoning_content"] = json!(rc);
            }
            messages.push(assistant_msg);
            save_history(&messages)?;

            write_jsonl_event(
                &json!({
                    "type": "assistant",
                    "turn": turn,
                    "job_id": job_id,
                    "weights_sha256": weights_sha256,
                    "ms": turn_ms,
                    "raw_output": raw_output,
                    "text": assistant_text,
                    "content": assistant_text,
                    "reasoning_content": reasoning_content,
                    "tool_calls": canonical_calls,
                    "finish_reason": finish_reason,
                    "usage": usage,
                }),
                &mut out,
            )?;

            for tc in tool_calls {
                let (output, is_error) = exec_fn(
                    &journal,
                    caller,
                    &cfg.agent_name,
                    &cfg.vsock_path,
                    &json!({"command": tc.command, "timeout": tc.timeout}),
                )
                .unwrap_or_else(|e| (format!("The computer could not be used: {e}"), true));

                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": "execute",
                    "content": output,
                    "is_error": is_error,
                }));
                save_history(&messages)?;

                write_jsonl_event(
                    &json!({
                        "type": "tool_result",
                        "turn": turn,
                        "tool_call_id": tc.id,
                        "tool": "execute",
                        "command": tc.command,
                        "output": output,
                        "is_error": is_error,
                    }),
                    &mut out,
                )?;
            }
        } else {
            let mut assistant_msg = json!({
                "role": "assistant",
                "content": assistant_text,
            });
            if let Some(rc) = &reasoning_content {
                assistant_msg["reasoning_content"] = json!(rc);
            }
            messages.push(assistant_msg);
            save_history(&messages)?;

            write_jsonl_event(
                &json!({
                    "type": "assistant",
                    "turn": turn,
                    "job_id": job_id,
                    "weights_sha256": weights_sha256,
                    "ms": turn_ms,
                    "raw_output": raw_output,
                    "text": assistant_text,
                    "content": assistant_text,
                    "reasoning_content": reasoning_content,
                    "finish_reason": finish_reason,
                    "usage": usage,
                }),
                &mut out,
            )?;

            let clean_stop = finish_reason == Some("stop")
                || (finish_reason.is_none()
                    && payload.get("finished") == Some(&Value::Bool(true)));
            if clean_stop {
                if assistant_text.trim().is_empty() {
                    let reason = "inkling turn returned empty terminal response".to_owned();
                    write_jsonl_event(
                        &json!({
                            "type": "error",
                            "turn": turn,
                            "job_id": job_id,
                            "weights_sha256": weights_sha256,
                            "ms": turn_ms,
                            "raw_output": raw_output,
                            "usage": usage,
                            "finish_reason": finish_reason,
                            "error": reason,
                        }),
                        &mut out,
                    )?;
                    return Ok((1, false, Some(reason)));
                }
                let result_usage = if saw_usage {
                    let mut u = json!({
                        "input_tokens": total_input_tokens,
                        "output_tokens": total_output_tokens,
                        "prompt_tokens": total_input_tokens,
                        "completion_tokens": total_output_tokens,
                    });
                    if total_cached_tokens > 0 {
                        u["cache_read_input_tokens"] = json!(total_cached_tokens);
                    }
                    u
                } else {
                    Value::Null
                };
                write_jsonl_event(
                    &json!({
                        "type": "result",
                        "turns": turn,
                        "finished": true,
                        "finish_reason": finish_reason.unwrap_or("stop"),
                        "text": last_text,
                        "ms": if saw_ms { json!(total_ms) } else { Value::Null },
                        "weights_sha256": last_weights_sha256,
                        "usage": result_usage,
                    }),
                    &mut out,
                )?;
                return Ok((0, false, None));
            } else {
                let reason = match finish_reason {
                    Some(fr) => format!("inkling turn terminated without stop: finish_reason={fr}"),
                    None => "inkling turn missing terminal finish_reason=stop".to_owned(),
                };
                write_jsonl_event(
                    &json!({
                        "type": "error",
                        "turn": turn,
                        "job_id": job_id,
                        "weights_sha256": weights_sha256,
                        "ms": turn_ms,
                        "raw_output": raw_output,
                        "usage": usage,
                        "finish_reason": finish_reason,
                        "error": reason,
                    }),
                    &mut out,
                )?;
                return Ok((1, false, Some(reason)));
            }
        }
    }

    let reason = "inkling turn cap exhausted".to_owned();
    write_jsonl_event(
        &json!({
            "type": "error",
            "turns": cfg.max_inkling_turns,
            "finished": false,
            "hit_turn_cap": true,
            "error": reason,
            "text": last_text,
        }),
        &mut out,
    )?;
    Ok((1, false, Some(reason)))
}

/// Entrypoint for `lab-host agent`.
pub fn run_agent() -> io::Result<()> {
    let cfg = AgentConfig::from_env()?;
    let _ = fs::remove_file(cfg.tool_advertised_marker_path());
    let mut guard = AgentExitGuard::new(&cfg);

    let mut raw_prompt = String::new();
    io::stdin().read_to_string(&mut raw_prompt)?;
    let prompt = raw_prompt.trim_end_matches('\n');

    let outcome = match cfg.cli.as_str() {
        "shell" => run_shell(&cfg, prompt),
        "claude" => run_claude(&cfg, prompt),
        "codex" => run_codex(&cfg, prompt),
        "agy" => run_agy(&cfg, prompt),
        "inkling" => run_inkling_agent_loop(&cfg, prompt, io::stdout().lock()),
        _ => Err(io_error(format!("unsupported CLI: {}", cfg.cli))),
    };

    match outcome {
        Ok((code, rate_limited, provider_error)) => {
            guard.set_outcome(code, rate_limited, provider_error);
            let final_code = guard.finish()?;
            if final_code == 0 {
                Ok(())
            } else {
                Err(io_error(format!("agent exited with code {final_code}")))
            }
        }
        Err(e) => {
            guard.set_outcome(1, false, Some(e.to_string()));
            let _ = guard.finish();
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lab_primitives::journal::JournalAdmission;
    use std::fs::File;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = env::temp_dir().join(format!(
                "lab-host-agent-{label}-{}-{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn sample_cfg(cli: &str, continues: bool) -> AgentConfig {
        AgentConfig {
            run: "r0001".to_owned(),
            agent_name: "a".to_owned(),
            request_index: 1,
            cli: cli.to_owned(),
            model: "test-model".to_owned(),
            effort: "high".to_owned(),
            continues,
            about: "It has 4 processors. \"Quotes\" stay safe.".to_owned(),
            core_bin: DEFAULT_CORE_BIN.to_owned(),
            runs_root: PathBuf::from("/srv/lab/runs"),
            vsock_path: "/run/lab/r0001/vsock".to_owned(),
            jobs_root: PathBuf::from("/srv/lab/jobs"),
            max_inkling_turns: 8,
            sample: 1,
            temperature: None,
            top_p: None,
            max_tokens: None,
            seed: None,
        }
    }

    #[test]
    fn structured_configs_and_per_agent_trace_paths_and_agy_leading_dash() {
        let claude = sample_cfg("claude", true);
        assert_eq!(claude.trace_dir(), PathBuf::from("/srv/lab/runs/r0001/trace/a"));
        assert_eq!(
            claude.trace_log_path(),
            PathBuf::from("/srv/lab/runs/r0001/trace/a/a.jsonl")
        );
        assert_eq!(
            claude.exit_path(),
            PathBuf::from("/srv/lab/runs/r0001/trace/a/a-1.exit")
        );
        let mcp = build_claude_mcp_json(&claude);
        assert_eq!(mcp["mcpServers"]["computer"]["command"], DEFAULT_CORE_BIN);

        let agy = sample_cfg("agy", false);
        let normal = build_agy_args(&agy, "hello");
        assert_eq!(&normal[normal.len() - 2..], &["--print", "hello"]);
        let dash = build_agy_args(&agy, "-flag-like-prompt");
        assert_eq!(&dash[dash.len() - 3..], &["--print", "--", "-flag-like-prompt"]);
    }

    #[test]
    fn rate_limit_classifier_ignores_prose_and_catches_structured_errors() {
        let mut prose = ProviderErrorClassifier::default();
        prose.observe_stdout_json(&json!({
            "type": "assistant",
            "message": {"content": [{"type": "text", "text": "HTTP 429 rate_limit_error"}]}
        }));
        assert_eq!(prose.classify(0), (false, None));
        assert_eq!(prose.classify(1), (false, None));

        let mut rl = ProviderErrorClassifier::default();
        rl.observe_stdout_json(&json!({
            "type": "error",
            "error": {"type": "rate_limit_error", "status": 429, "message": "rate limited"}
        }));
        assert_eq!(rl.classify(1), (true, Some("rate limited".to_owned())));
    }

    #[test]
    fn exit_guard_enforces_given_and_sync_codes() {
        let dir = TempDir::new("guard");
        let mut cfg = sample_cfg("claude", false);
        cfg.runs_root = dir.0.clone();
        fs::create_dir_all(cfg.trace_dir()).unwrap();

        let mut g1 = AgentExitGuard::new(&cfg);
        g1.set_outcome(0, false, None);
        assert_eq!(g1.finalize_with(|_| Ok(())).unwrap(), 69);

        cfg.request_index = 2;
        File::create(cfg.tool_advertised_marker_path()).unwrap();
        let mut g2 = AgentExitGuard::new(&cfg);
        g2.set_outcome(0, false, None);
        assert_eq!(g2.finalize_with(|_| Ok(())).unwrap(), 0);

        cfg.request_index = 3;
        File::create(cfg.tool_advertised_marker_path()).unwrap();
        let mut g3 = AgentExitGuard::new(&cfg);
        g3.set_outcome(0, false, None);
        assert_eq!(g3.finalize_with(|_| Err(io_error("sync failed"))).unwrap(), 75);

        // Real stdout fsync I/O failure MUST fail exit code to 1 before writing .exit!
        cfg.request_index = 4;
        File::create(cfg.tool_advertised_marker_path()).unwrap();
        let mut g4 = AgentExitGuard::new(&cfg);
        g4.set_outcome(0, false, None);
        assert_eq!(
            g4.finalize_with_hooks(
                |_| Ok(()),
                || Err(io::Error::from_raw_os_error(libc::EIO)),
            )
            .unwrap(),
            1
        );
        assert_eq!(fs::read_to_string(cfg.exit_path()).unwrap().trim(), "1");

        // fsync_fd_ignore_nonfile ignores EBADF and succeeds on regular files.
        fsync_fd_ignore_nonfile(-1).unwrap();
        let reg = File::create(dir.0.join("sync-me.txt")).unwrap();
        fsync_fd_ignore_nonfile(std::os::fd::AsRawFd::as_raw_fd(&reg)).unwrap();
    }

    fn spawn_turn_worker(
        jobs_dir: PathBuf,
        replies: Vec<(Value, Vec<u8>)>,
    ) -> thread::JoinHandle<()> {
        thread::spawn(move || {
            let mut idx = 0usize;
            while idx < replies.len() {
                for entry in fs::read_dir(&jobs_dir).unwrap().flatten() {
                    let fname = entry.file_name();
                    let Some(id) = fname.to_str().and_then(|s| s.strip_suffix(".request")) else {
                        continue;
                    };
                    let reply_path = jobs_dir.join(format!("{id}.reply"));
                    if reply_path.exists() {
                        continue;
                    }
                    let (mut h, b) = replies[idx].clone();
                    h["bytes"] = json!(b.len());
                    write_file_atomic_with(&reply_path, |f| write_frame(f, &h, &b)).unwrap();
                    idx += 1;
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
        })
    }

    #[test]
    fn inkling_loop_preserves_multi_tool_calls_reasoning_and_fails_closed_on_errors() {
        let dir = TempDir::new("inkling-full");
        let mut cfg = sample_cfg("inkling", false);
        cfg.agent_name = "i".to_owned();
        cfg.model = "base".to_owned();
        cfg.effort = "high".to_owned();
        cfg.runs_root = dir.0.join("runs");
        cfg.jobs_root = dir.0.join("jobs");
        fs::create_dir_all(cfg.trace_dir()).unwrap();
        fs::create_dir_all(cfg.inkling_history_path().parent().unwrap()).unwrap();
        fs::create_dir_all(cfg.jobs_dir()).unwrap();

        // Turn 1: two tool calls (including empty command `""`) + reasoning_content + metadata/usage.
        // Turn 2: clean finish_reason="stop" + metadata/usage.
        let turn1 = serde_json::to_vec(&json!({
            "content": "running two tools",
            "reasoning_content": "plan: step 1 and step 2",
            "raw_output": "<|content_thinking|>plan: step 1 and step 2<|end_message|><|content_text|>running two tools<|end_message|>",
            "finish_reason": "tool_calls",
            "usage": {"prompt_tokens": 120, "completion_tokens": 35},
            "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "execute", "arguments": {"command": "echo one"}}},
                {"id": "call_b", "type": "function", "function": {"name": "execute", "arguments": {"command": ""}}}
            ]
        }))
        .unwrap();
        let turn2 = serde_json::to_vec(&json!({
            "content": "all done",
            "reasoning_content": "verified both outputs",
            "raw_output": "<|content_text|>all done<|end_message|><|content_model_end_sampling|>",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 210, "completion_tokens": 45},
            "tool_calls": []
        }))
        .unwrap();

        let weights_map = json!({"base": "deadbeef"});
        let worker = spawn_turn_worker(
            cfg.jobs_dir(),
            vec![
                (json!({"status": "done", "exit": 0, "ms": 340, "weights_sha256": weights_map}), turn1),
                (json!({"status": "done", "exit": 0, "ms": 260, "weights_sha256": weights_map}), turn2),
            ],
        );

        let mut seen_cmds = Vec::new();
        let mut out_buf = Vec::new();
        let outcome = run_inkling_agent_loop_with_exec(
            &cfg,
            "run two",
            &mut out_buf,
            |journal, caller, _agent, _vsock, args| {
                let cmd = args["command"].as_str().unwrap().to_owned();
                seen_cmds.push(cmd.clone());
                let mut j = journal.lock().unwrap();
                let key = j.next_key();
                let JournalAdmission::Fresh(p) = j.admit(
                    caller,
                    key,
                    &sha256_length_prefixed(&[cmd.as_bytes()]),
                    json!({"command": cmd}),
                )?
                else {
                    panic!()
                };
                j.record_reply(p, json!({"exit": 0, "output": format!("out:{cmd}")}))?;
                Ok((format!("out:{cmd}"), false))
            },
        )
        .unwrap();
        worker.join().unwrap();

        assert_eq!(outcome, (0, false, None));
        assert_eq!(seen_cmds, vec!["echo one".to_owned(), "".to_owned()]);
        // Verify JSONL conversation events preserve raw_output, job_id, weights_sha256, ms, and usage!
        let events: Vec<Value> = String::from_utf8(out_buf)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let assistants: Vec<&Value> = events.iter().filter(|e| e["type"] == "assistant").collect();
        assert_eq!(assistants.len(), 2);
        assert!(assistants[0]["job_id"].as_str().is_some_and(|s| s.len() == 16));
        assert_eq!(assistants[0]["weights_sha256"], weights_map);
        assert_eq!(assistants[0]["ms"], json!(340));
        assert!(assistants[0]["raw_output"].as_str().unwrap().contains("running two tools"));
        assert_eq!(assistants[0]["usage"]["input_tokens"], json!(120));
        assert_eq!(assistants[0]["usage"]["output_tokens"], json!(35));
        assert_eq!(assistants[1]["ms"], json!(260));
        assert!(assistants[1]["raw_output"].as_str().unwrap().contains("all done"));
        let result_ev = events.last().unwrap();
        assert_eq!(result_ev["type"], json!("result"));
        assert_eq!(result_ev["ms"], json!(600));
        assert_eq!(result_ev["weights_sha256"], weights_map);
        assert_eq!(result_ev["usage"]["input_tokens"], json!(330));
        assert_eq!(result_ev["usage"]["output_tokens"], json!(80));
        assert_eq!(result_ev["usage"]["prompt_tokens"], json!(330));
        assert_eq!(result_ev["usage"]["completion_tokens"], json!(80));
        // Zero `.guest` markers written by host inkling turns!
        assert!(!fs::read_dir(cfg.jobs_dir())
            .unwrap()
            .flatten()
            .any(|e| e.file_name().to_string_lossy().ends_with(".guest")));

        let saved: Vec<Value> =
            serde_json::from_slice(&fs::read(cfg.inkling_history_path()).unwrap()).unwrap();
        assert_eq!(saved[2]["reasoning_content"], "plan: step 1 and step 2");
        assert_eq!(saved[2]["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(saved[3]["role"], "tool");
        assert_eq!(saved[3]["tool_call_id"], "call_a");
        assert_eq!(saved[4]["role"], "tool");
        assert_eq!(saved[4]["tool_call_id"], "call_b");

        // Failure cases:
        // 1. Corrupt history on CONTINUE=yes must fail closed.
        fs::write(cfg.inkling_history_path(), b"{corrupt json").unwrap();
        cfg.continues = true;
        assert_eq!(
            run_inkling_agent_loop_with_exec(&cfg, "next", &mut Vec::new(), |_, _, _, _, _| Ok((
                String::new(),
                false
            )))
            .unwrap_err()
            .kind(),
            io::ErrorKind::InvalidData
        );

        // 1b. Missing history on CONTINUE=yes must fail closed (never silently start fresh!).
        fs::remove_file(cfg.inkling_history_path()).unwrap();
        assert_eq!(
            run_inkling_agent_loop_with_exec(&cfg, "next", &mut Vec::new(), |_, _, _, _, _| Ok((
                String::new(),
                false
            )))
            .unwrap_err()
            .kind(),
            io::ErrorKind::NotFound
        );

        // 2. Non-zero exit in reply header -> non-zero agent exit.
        cfg.continues = false;
        cfg.request_index = 2;
        let w2 = spawn_turn_worker(
            cfg.jobs_dir(),
            vec![(
                json!({"status": "done", "exit": 1}),
                serde_json::to_vec(&json!({"content": "x", "finish_reason": "stop"})).unwrap(),
            )],
        );
        let (code, _, _) =
            run_inkling_agent_loop_with_exec(&cfg, "fail-exit", &mut Vec::new(), |_, _, _, _, _| {
                Ok((String::new(), false))
            })
            .unwrap();
        w2.join().unwrap();
        assert_ne!(code, 0);

        // 3. finish_reason == "length" -> non-zero agent exit.
        cfg.request_index = 3;
        let w3 = spawn_turn_worker(
            cfg.jobs_dir(),
            vec![(
                json!({"status": "done", "exit": 0}),
                serde_json::to_vec(&json!({"content": "cut off", "finish_reason": "length"}))
                    .unwrap(),
            )],
        );
        let (code, _, _) = run_inkling_agent_loop_with_exec(
            &cfg,
            "fail-length",
            &mut Vec::new(),
            |_, _, _, _, _| Ok((String::new(), false)),
        )
        .unwrap();
        w3.join().unwrap();
        assert_ne!(code, 0);

        // 4. Unknown tool name -> non-zero agent exit.
        cfg.request_index = 4;
        let w4 = spawn_turn_worker(
            cfg.jobs_dir(),
            vec![(
                json!({"status": "done", "exit": 0}),
                serde_json::to_vec(&json!({
                    "content": "",
                    "finish_reason": "tool_calls",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": {"q": "x"}}}]
                }))
                .unwrap(),
            )],
        );
        let (code, _, _) = run_inkling_agent_loop_with_exec(
            &cfg,
            "fail-unknown-tool",
            &mut Vec::new(),
            |_, _, _, _, _| Ok((String::new(), false)),
        )
        .unwrap();
        w4.join().unwrap();
        assert_ne!(code, 0);

        // 5. Turn cap exhausted without terminal "stop" -> non-zero exit!
        cfg.request_index = 5;
        cfg.max_inkling_turns = 1;
        let w5 = spawn_turn_worker(
            cfg.jobs_dir(),
            vec![(
                json!({"status": "done", "exit": 0}),
                serde_json::to_vec(&json!({
                    "content": "looping",
                    "finish_reason": "tool_calls",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "execute", "arguments": {"command": "true"}}}]
                }))
                .unwrap(),
            )],
        );
        let (code, _, err_msg) = run_inkling_agent_loop_with_exec(
            &cfg,
            "fail-turn-cap",
            &mut Vec::new(),
            |_, _, _, _, _| Ok(("ok".to_owned(), false)),
        )
        .unwrap();
        w5.join().unwrap();
        assert_ne!(code, 0);
        assert!(err_msg.as_deref().unwrap_or("").contains("turn cap"));

        // 6. finish_reason == "length" WITH tool_calls MUST fail BEFORE executing any tool call!
        cfg.request_index = 6;
        cfg.max_inkling_turns = 4;
        let w6 = spawn_turn_worker(
            cfg.jobs_dir(),
            vec![(
                json!({"status": "done", "exit": 0}),
                serde_json::to_vec(&json!({
                    "ok": false,
                    "content": "partial",
                    "finish_reason": "length",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "execute", "arguments": {"command": "echo should-not-run"}}}]
                }))
                .unwrap(),
            )],
        );
        let mut ran_on_length = 0usize;
        let (code, _, _) = run_inkling_agent_loop_with_exec(
            &cfg,
            "fail-length-with-tool",
            &mut Vec::new(),
            |_, _, _, _, _| {
                ran_on_length += 1;
                Ok(("ran".to_owned(), false))
            },
        )
        .unwrap();
        w6.join().unwrap();
        assert_ne!(code, 0);
        assert_eq!(ran_on_length, 0, "length-truncated turn must never execute tool calls");

        // 7. Empty or whitespace-only terminal stop response MUST fail non-zero!
        cfg.request_index = 7;
        let w7 = spawn_turn_worker(
            cfg.jobs_dir(),
            vec![(
                json!({"status": "done", "exit": 0}),
                serde_json::to_vec(&json!({
                    "ok": true,
                    "content": "   \n\t ",
                    "finish_reason": "stop",
                    "tool_calls": []
                }))
                .unwrap(),
            )],
        );
        let (code, _, err_msg) = run_inkling_agent_loop_with_exec(
            &cfg,
            "fail-empty-stop",
            &mut Vec::new(),
            |_, _, _, _, _| Ok((String::new(), false)),
        )
        .unwrap();
        w7.join().unwrap();
        assert_eq!(code, 1);
        assert_eq!(
            err_msg.as_deref(),
            Some("inkling turn returned empty terminal response")
        );

        // 8. finish_reason == "empty_response" MUST fail non-zero!
        cfg.request_index = 8;
        let w8 = spawn_turn_worker(
            cfg.jobs_dir(),
            vec![(
                json!({"status": "done", "exit": 0}),
                serde_json::to_vec(&json!({
                    "ok": false,
                    "content": "",
                    "finish_reason": "empty_response",
                    "tool_calls": []
                }))
                .unwrap(),
            )],
        );
        let (code, _, _) = run_inkling_agent_loop_with_exec(
            &cfg,
            "fail-empty-reason",
            &mut Vec::new(),
            |_, _, _, _, _| Ok((String::new(), false)),
        )
        .unwrap();
        w8.join().unwrap();
        assert_ne!(code, 0);
    }

    #[test]
    fn build_inkling_turn_job_preserves_default_determinism_and_threads_sampling_and_seeds() {
        let msgs = vec![json!({"role": "user", "content": "hi"})];

        // Default: omits sampling/seed keys so temperature defaults to deterministic 0.0.
        let default_cfg = sample_cfg("inkling", false);
        let (id1, _, body1) = build_inkling_turn_job(&default_cfg, 1, &msgs).unwrap();
        let p1: Value = serde_json::from_slice(&body1).unwrap();
        assert!(p1.get("temperature").is_none());
        assert!(p1.get("top_p").is_none());
        assert!(p1.get("max_tokens").is_none());
        assert!(p1.get("seed").is_none());

        // Same default config repeats identically.
        let (id1_again, _, body1_again) = build_inkling_turn_job(&default_cfg, 1, &msgs).unwrap();
        assert_eq!(id1, id1_again);
        assert_eq!(body1, body1_again);

        // Explicit sampling + explicit seed threaded directly.
        let mut explicit = sample_cfg("inkling", false);
        explicit.temperature = Some(0.7);
        explicit.top_p = Some(0.9);
        explicit.max_tokens = Some(2048);
        explicit.seed = Some(42);
        let (_, _, body_exp) = build_inkling_turn_job(&explicit, 1, &msgs).unwrap();
        let p_exp: Value = serde_json::from_slice(&body_exp).unwrap();
        assert_eq!(p_exp["temperature"], json!(0.7));
        assert_eq!(p_exp["top_p"], json!(0.9));
        assert_eq!(p_exp["max_tokens"], json!(2048));
        assert_eq!(p_exp["seed"], json!(42));

        // temperature > 0.0 without explicit seed derives deterministic per-sample/request/turn seed!
        let mut sample1 = sample_cfg("inkling", false);
        sample1.sample = 1;
        sample1.temperature = Some(0.8);
        let mut sample2 = sample1.clone();
        sample2.sample = 2;

        let (id_s1, _, body_s1) = build_inkling_turn_job(&sample1, 1, &msgs).unwrap();
        let (id_s1_rep, _, body_s1_rep) = build_inkling_turn_job(&sample1, 1, &msgs).unwrap();
        let (id_s2, _, body_s2) = build_inkling_turn_job(&sample2, 1, &msgs).unwrap();
        let (_, _, body_s1_t2) = build_inkling_turn_job(&sample1, 2, &msgs).unwrap();

        let p_s1: Value = serde_json::from_slice(&body_s1).unwrap();
        let p_s2: Value = serde_json::from_slice(&body_s2).unwrap();
        let p_s1_t2: Value = serde_json::from_slice(&body_s1_t2).unwrap();
        assert_eq!(id_s1, id_s1_rep);
        assert_eq!(body_s1, body_s1_rep);
        assert!(p_s1["seed"].as_u64().is_some());
        assert_ne!(p_s1["seed"], p_s2["seed"], "different samples must derive distinct seeds");
        assert_ne!(p_s1["seed"], p_s1_t2["seed"], "different turns must derive distinct seeds");
        assert_ne!(id_s1, id_s2, "different samples must hash to distinct job IDs");

        // temperature == 0.0 without explicit seed omits seed (greedy determinism).
        let mut greedy = sample_cfg("inkling", false);
        greedy.temperature = Some(0.0);
        let (_, _, body_greedy) = build_inkling_turn_job(&greedy, 1, &msgs).unwrap();
        let p_greedy: Value = serde_json::from_slice(&body_greedy).unwrap();
        assert_eq!(p_greedy["temperature"], json!(0.0));
        assert!(p_greedy.get("seed").is_none());
    }

    #[test]
    fn shell_execute_uses_unbounded_while_llm_agents_stay_bounded() {
        let shell_cfg = sample_cfg("shell", false);
        assert_eq!(shell_cfg.shell_execute_args()[0], "execute");
        assert_eq!(shell_cfg.shell_execute_args()[1], "--unbounded");
        let req = build_shell_request_json("model in out base run.py");
        assert_eq!(req["params"]["arguments"]["no_timeout"], true);
        assert!(req["params"]["arguments"].get("timeout").is_none());

        for cli in ["claude", "codex", "agy"] {
            let cfg = sample_cfg(cli, false);
            assert!(
                !cfg.execute_args().iter().any(|a| a == "--unbounded"),
                "LLM CLI {cli} must never receive --unbounded"
            );
        }
    }
}
