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

use crate::daemons::{invoke_guest_command_with_mode, sync_guest_work_disk};
use lab_primitives::{
    constants::{
        DEFAULT_CORE_BIN, LAB_RUNTIME_ROOT, LAB_STATE_ROOT, MAX_JOB_RESULT_BYTES,
        MAX_REQUESTS_PER_AGENT,
    },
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
    collections::{BTreeMap, BTreeSet},
    env,
    fs,
    io::{self, BufRead, BufReader, Read, Write},
    os::unix::process::ExitStatusExt,
    path::{Path, PathBuf},
    process::{Command, ExitStatus, Stdio},
    sync::Mutex,
    thread,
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
    pub board_turn: Option<u64>,
}

fn parse_board_turn_env(raw: Option<&str>) -> io::Result<Option<u64>> {
    match raw {
        None | Some("") => Ok(None),
        Some(s) => {
            let parsed = s
                .parse::<u64>()
                .map_err(|_| io_error(format!("invalid BOARD_TURN: {s}")))?;
            if !(1..=MAX_REQUESTS_PER_AGENT as u64).contains(&parsed) {
                return Err(io_error(format!("BOARD_TURN out of range: {s}")));
            }
            Ok(Some(parsed))
        }
    }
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
        let board_turn = parse_board_turn_env(env::var("BOARD_TURN").ok().as_deref())?;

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
            board_turn,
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
        let mut args = vec![
            "execute".to_owned(),
            self.run.clone(),
            self.agent_name.clone(),
            self.vsock_path.clone(),
            self.trace_log_path().to_string_lossy().into_owned(),
            self.about.clone(),
        ];
        if let Some(turn) = self.board_turn {
            args.push("--board-turn".to_owned());
            args.push(turn.to_string());
        }
        args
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
    served_models: Option<ClaudeServedModelReport>,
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
            served_models: None,
            finished: false,
        }
    }

    pub fn set_outcome(&mut self, code: i32, rate_limited: bool, provider_error: Option<String>) {
        self.code = code;
        self.rate_limited = rate_limited;
        self.provider_error = provider_error;
    }

    pub fn set_served_models(&mut self, report: ClaudeServedModelReport) {
        self.served_models = Some(report);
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

        let mut exit_obj = json!({
            "code": self.code,
            "rate_limited": self.rate_limited,
            "provider_error": self.provider_error,
        });
        if let Some(report) = &self.served_models {
            let map = exit_obj
                .as_object_mut()
                .expect("exit_json root must be a JSON object");
            map.insert("requested_model".to_owned(), json!(report.requested_model));
            map.insert(
                "served_models".to_owned(),
                json!(report.observed_models.iter().collect::<Vec<_>>()),
            );
            map.insert(
                "mismatched_models".to_owned(),
                json!(report.mismatched_models.iter().collect::<Vec<_>>()),
            );
            map.insert("model_downgraded".to_owned(), json!(report.downgraded));
            map.insert("model_verified".to_owned(), json!(report.verified));
            map.insert(
                "assistant_model_counts".to_owned(),
                json!(report.assistant_model_counts),
            );
            map.insert(
                "synthetic_assistant_events".to_owned(),
                json!(report.synthetic_assistant_events),
            );
            map.insert(
                "refusal_fallback_events".to_owned(),
                json!(report.refusal_fallback_events),
            );
            map.insert("malformed_jsonl_lines".to_owned(), json!(report.malformed_lines));
        }
        let exit_json = format!("{exit_obj}\n");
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

/// Returns true iff an observed Claude served model ID matches `requested_model`
/// (exact case-insensitive match, or `requested_model` followed by a `-YYYYMMDD` dated snapshot suffix).
pub fn claude_model_matches_requested(requested_model: &str, served_model: &str) -> bool {
    let req = requested_model.trim().to_ascii_lowercase();
    let obs = served_model.trim().to_ascii_lowercase();
    if req.is_empty() || req == "none" {
        return true;
    }
    if obs.is_empty() {
        return false;
    }
    if obs == req {
        return true;
    }
    if let Some(suffix) = obs
        .strip_prefix(&req)
        .and_then(|rest| rest.strip_prefix('-'))
    {
        return suffix.len() == 8 && suffix.bytes().all(|b| b.is_ascii_digit());
    }
    false
}

pub fn requires_model_verification(model: &str) -> bool {
    claude_model_matches_requested("claude-opus-5-6", model)
}

fn is_synthetic_claude_model(model: &str) -> bool {
    model.eq_ignore_ascii_case("<synthetic>")
}

/// Structural per-turn served-model audit derived from a Claude `stream-json` transcript.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClaudeServedModelReport {
    pub requested_model: String,
    /// Distinct non-synthetic served model IDs observed across `assistant` (`message.model`),
    /// `result` (`modelUsage` / `model_usage_since_last_result` keys and `canonicalModel`),
    /// and `system` (`subtype == "model_refusal_fallback"` `fallback_model`).
    pub observed_models: BTreeSet<String>,
    /// Subset of `observed_models` that do not match `requested_model`.
    pub mismatched_models: BTreeSet<String>,
    /// Per-model count of `assistant` events carrying a non-synthetic `message.model`.
    pub assistant_model_counts: BTreeMap<String, usize>,
    /// Count of `assistant` events carrying `<synthetic>` (CLI-generated local error notices).
    pub synthetic_assistant_events: usize,
    /// Count of `system` events with `subtype == "model_refusal_fallback"`.
    pub refusal_fallback_events: usize,
    /// Count of non-empty lines that failed JSON object parsing.
    pub malformed_lines: usize,
    /// True iff `mismatched_models` is non-empty (at least one served model differed from `requested_model`).
    pub downgraded: bool,
    /// Positive assistant AND result evidence for this request, not just absence of mismatch.
    pub verified: bool,
}

/// Streaming tracker shared by `run_streaming_cli` and `check_claude_served_models`.
#[derive(Clone, Debug, Default)]
pub struct ClaudeServedModelTracker {
    has_usage: bool,
    missing_assistant_model: bool,
    observed_models: BTreeSet<String>,
    assistant_model_counts: BTreeMap<String, usize>,
    synthetic_assistant_events: usize,
    refusal_fallback_events: usize,
    malformed_lines: usize,
}

impl ClaudeServedModelTracker {
    fn record_served_model(&mut self, raw: &str) {
        let trimmed = raw.trim();
        if trimmed.is_empty() || is_synthetic_claude_model(trimmed) {
            return;
        }
        self.observed_models.insert(trimmed.to_owned());
    }

    fn record_model_usage_map(&mut self, map: &serde_json::Map<String, Value>) {
        for (model_key, entry) in map {
            if !model_key.trim().is_empty() && !is_synthetic_claude_model(model_key.trim()) && entry.is_object() {
                self.has_usage = true;
            } else {
                self.malformed_lines += 1;
            }
            self.record_served_model(model_key);
            if let Some(canonical) = entry
                .as_object()
                .and_then(|o| o.get("canonicalModel"))
                .and_then(Value::as_str)
            {
                self.record_served_model(canonical);
            }
        }
    }

    pub fn observe_json(&mut self, v: &Value) {
        let Some(obj) = v.as_object() else {
            self.malformed_lines += 1;
            return;
        };
        let ev_type = obj.get("type").and_then(Value::as_str).unwrap_or("");
        match ev_type {
            "assistant" => {
                if let Some(model) = obj
                    .get("message")
                    .and_then(Value::as_object)
                    .and_then(|m| m.get("model"))
                    .and_then(Value::as_str)
                {
                    let trimmed = model.trim();
                    if trimmed.is_empty() {
                        self.missing_assistant_model = true;
                        return;
                    }
                    if is_synthetic_claude_model(trimmed) {
                        self.synthetic_assistant_events += 1;
                    } else {
                        self.observed_models.insert(trimmed.to_owned());
                        *self
                            .assistant_model_counts
                            .entry(trimmed.to_owned())
                            .or_insert(0) += 1;
                    }
                } else {
                    self.missing_assistant_model = true;
                }
            }
            "result" => {
                for key in ["modelUsage", "model_usage_since_last_result"] {
                    if let Some(map) = obj.get(key).and_then(Value::as_object) {
                        self.record_model_usage_map(map);
                    }
                }
            }
            "system"
                if obj.get("subtype").and_then(Value::as_str) == Some("model_refusal_fallback") =>
            {
                self.refusal_fallback_events += 1;
                if let Some(fallback) = obj.get("fallback_model").and_then(Value::as_str) {
                    self.record_served_model(fallback);
                }
            }
            _ => {}
        }
    }

    pub fn observe_malformed_line(&mut self) {
        self.malformed_lines += 1;
    }

    pub fn observe_line(&mut self, line: &str) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return;
        }
        match serde_json::from_str::<Value>(trimmed) {
            Ok(v) => self.observe_json(&v),
            Err(_) => self.observe_malformed_line(),
        }
    }

    pub fn finish(self, requested_model: &str) -> ClaudeServedModelReport {
        let mismatched_models: BTreeSet<String> = self
            .observed_models
            .iter()
            .filter(|m| !claude_model_matches_requested(requested_model, m))
            .cloned()
            .collect();
        let downgraded = !mismatched_models.is_empty();
        debug_assert_eq!(downgraded, !mismatched_models.is_empty());
        ClaudeServedModelReport {
            verified: !downgraded && self.has_usage && !self.missing_assistant_model
                && !self.assistant_model_counts.is_empty()
                && self.refusal_fallback_events == 0 && self.malformed_lines == 0,
            requested_model: requested_model.to_owned(),
            observed_models: self.observed_models,
            mismatched_models,
            assistant_model_counts: self.assistant_model_counts,
            synthetic_assistant_events: self.synthetic_assistant_events,
            refusal_fallback_events: self.refusal_fallback_events,
            malformed_lines: self.malformed_lines,
            downgraded,
        }
    }
}

/// Inspects every `assistant` (`message.model`), `result` (`modelUsage` / `model_usage_since_last_result`
/// keys and `canonicalModel`), and `system` (`model_refusal_fallback`) event across a Claude `stream-json`
/// turn without mutating raw evidence, returning observed served models and silent-downgrade status.
pub fn check_claude_served_models(requested_model: &str, jsonl: &str) -> ClaudeServedModelReport {
    let mut tracker = ClaudeServedModelTracker::default();
    for line in jsonl.lines() {
        tracker.observe_line(line);
    }
    tracker.finish(requested_model)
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

fn stream_cli_stdout<R: BufRead, W: Write>(
    mut reader: R,
    mut writer: W,
    claude_requested_model: Option<&str>,
) -> io::Result<(ProviderErrorClassifier, Option<ClaudeServedModelReport>)> {
    let mut out_cls = ProviderErrorClassifier::default();
    let mut model_tracker = claude_requested_model.map(|_| ClaudeServedModelTracker::default());
    let mut buf = Vec::new();
    loop {
        buf.clear();
        let n = reader.read_until(b'\n', &mut buf)?;
        if n == 0 {
            break;
        }
        writer.write_all(&buf)?;
        writer.flush()?;

        let trimmed = buf.trim_ascii();
        if buf.len() > MAX_CLASSIFY_LINE_BYTES {
            if let Some(tracker) = model_tracker.as_mut() {
                tracker.observe_malformed_line();
            }
            continue;
        }
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_slice::<Value>(trimmed) {
            Ok(v) => {
                out_cls.observe_stdout_json(&v);
                if let Some(tracker) = model_tracker.as_mut() {
                    tracker.observe_json(&v);
                }
            }
            Err(_) => {
                if let Some(tracker) = model_tracker.as_mut() {
                    tracker.observe_malformed_line();
                }
            }
        }
    }
    let report = match (claude_requested_model, model_tracker) {
        (Some(req), Some(tracker)) => Some(tracker.finish(req)),
        _ => None,
    };
    Ok((out_cls, report))
}

/// Runs a CLI child process, writing stdin on a dedicated thread (preventing pipe deadlocks),
/// forwarding stdout/stderr byte-for-byte with fail-closed error propagation, classifying
/// structured provider errors, and (for Claude) auditing per-turn served models.
fn run_streaming_cli(
    program: &str,
    args: &[String],
    stdin_prompt: Option<&str>,
    claude_requested_model: Option<&str>,
) -> io::Result<(i32, bool, Option<String>, Option<ClaudeServedModelReport>)> {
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

    let (mut out_cls, served_models) = stream_cli_stdout(
        BufReader::new(child_out),
        io::stdout(),
        claude_requested_model,
    )?;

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
    Ok((code, rate_limited, provider_error, served_models))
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

fn run_claude(
    cfg: &AgentConfig,
    prompt: &str,
) -> io::Result<(i32, bool, Option<String>, Option<ClaudeServedModelReport>)> {
    let mcp_bytes = format!("{}\n", build_claude_mcp_json(cfg));
    write_file_atomic(Path::new("mcp.json"), mcp_bytes.as_bytes())?;
    let args = build_claude_args(cfg);
    let (code, rate_limited, provider_error, served) =
        run_streaming_cli("claude", &args, Some(prompt), Some(&cfg.model))?;
    if let Some(report) = &served {
        if report.downgraded {
            let observed: Vec<&str> = report.observed_models.iter().map(String::as_str).collect();
            let mismatched: Vec<&str> =
                report.mismatched_models.iter().map(String::as_str).collect();
            eprintln!(
                "lab-host: warning: claude served model mismatch for {}/{}-{}: requested={} observed={:?} mismatched={:?} refusal_fallbacks={}",
                cfg.run,
                cfg.agent_name,
                cfg.request_index,
                report.requested_model,
                observed,
                mismatched,
                report.refusal_fallback_events,
            );
        }
        if report.malformed_lines > 0 {
            eprintln!(
                "lab-host: warning: claude stream had {} malformed jsonl line(s) for {}/{}-{}",
                report.malformed_lines, cfg.run, cfg.agent_name, cfg.request_index,
            );
        }
    }
    if requires_model_verification(&cfg.model) && !served.as_ref().is_some_and(|r| r.verified) {
        let why = format!("unverified Claude served model for {}/{}-{}: expected {} in assistant and modelUsage",
            cfg.run, cfg.agent_name, cfg.request_index, cfg.model);
        eprintln!("lab-host: {why}");
        return Ok((if code == 0 { 1 } else { code }, rate_limited, Some(why), served));
    }
    Ok((code, rate_limited, provider_error, served))
}

fn run_codex(
    cfg: &AgentConfig,
    prompt: &str,
) -> io::Result<(i32, bool, Option<String>, Option<ClaudeServedModelReport>)> {
    let args = build_codex_args(cfg)?;
    run_streaming_cli("codex", &args, Some(prompt), None)
}

fn run_agy(
    cfg: &AgentConfig,
    prompt: &str,
) -> io::Result<(i32, bool, Option<String>, Option<ClaudeServedModelReport>)> {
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
    run_streaming_cli("agy", &args, None, None)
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

/// Runs an Inkling agent turn loop over `/srv/lab/jobs/{run}` using `invoke_guest_command_with_mode`.
pub fn run_inkling_agent_loop(
    cfg: &AgentConfig,
    prompt: &str,
    out: impl Write,
) -> io::Result<(i32, bool, Option<String>)> {
    run_inkling_agent_loop_with_exec(cfg, prompt, out, |journal, caller, agent, vsock, args| {
        invoke_guest_command_with_mode(journal, caller, agent, vsock, args, false, cfg.board_turn)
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
        "shell" => run_shell(&cfg, prompt).map(|(c, r, e)| (c, r, e, None)),
        "claude" => run_claude(&cfg, prompt),
        "codex" => run_codex(&cfg, prompt),
        "agy" => run_agy(&cfg, prompt),
        "inkling" => run_inkling_agent_loop(&cfg, prompt, io::stdout().lock())
            .map(|(c, r, e)| (c, r, e, None)),
        _ => Err(io_error(format!("unsupported CLI: {}", cfg.cli))),
    };

    match outcome {
        Ok((code, rate_limited, provider_error, served_models)) => {
            guard.set_outcome(code, rate_limited, provider_error);
            if let Some(report) = served_models {
                guard.set_served_models(report);
            }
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
    use std::time::Duration;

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
            board_turn: None,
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

    #[test]
    fn claude_served_models_clean_real_stream_json_and_dated_snapshot() {
        // Real Anthropic stream-json shape verified against data/runs/r1659.tar.zst.
        let clean_jsonl = [
            json!({
                "type": "system",
                "subtype": "init",
                "model": "claude-opus-5-6",
                "claude_code_version": "2.1.355",
                "session_id": "c7a89660-9e88-4c57-9beb-e908c4637fef"
            }),
            json!({"type": "system", "subtype": "thinking_tokens", "tokens": 120}),
            json!({
                "type": "assistant",
                "message": {
                    "id": "msg_01",
                    "role": "assistant",
                    "model": "claude-opus-5-6",
                    "content": [{"type": "tool_use", "id": "toolu_1", "name": "mcp__computer__execute", "input": {"command": "ls"}}]
                }
            }),
            json!({
                "type": "user",
                "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"}]}
            }),
            json!({
                "type": "rate_limit_event",
                "rate_limit_info": {"status": "allowed"}
            }),
            json!({
                "type": "assistant",
                "message": {
                    "id": "msg_02",
                    "role": "assistant",
                    "model": "claude-opus-5-6",
                    // Prose mentioning another model must never trigger a false positive.
                    "content": [{"type": "text", "text": "Testing note: claude-sonnet-5-6 and model_refusal_fallback"}]
                }
            }),
            json!({
                "type": "result",
                "subtype": "success",
                "is_error": false,
                "safety_stops": 0,
                "modelUsage": {
                    "claude-opus-5-6": {
                        "inputTokens": 28,
                        "outputTokens": 1200,
                        "canonicalModel": "claude-opus-5-6",
                        "provider": "firstParty"
                    }
                },
                "model_usage_since_last_result": {
                    "claude-opus-5-6": {
                        "inputTokens": 28,
                        "outputTokens": 1200,
                        "canonicalModel": "claude-opus-5-6",
                        "provider": "firstParty"
                    }
                }
            }),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");

        let report = check_claude_served_models("claude-opus-5-6", &clean_jsonl);
        assert_eq!(report.requested_model, "claude-opus-5-6");
        assert_eq!(
            report.observed_models,
            BTreeSet::from(["claude-opus-5-6".to_owned()])
        );
        assert!(report.mismatched_models.is_empty());
        assert!(report.verified);
        for partial in ["", r#"{"type":"assistant","message":{"model":"claude-opus-5-6"}}"#,
                        r#"{"type":"result","modelUsage":{"claude-opus-5-6":{}}}"#] {
            assert!(!check_claude_served_models("claude-opus-5-6", partial).verified);
        }
        assert_eq!(
            report.assistant_model_counts,
            BTreeMap::from([("claude-opus-5-6".to_owned(), 2)])
        );
        assert_eq!(report.synthetic_assistant_events, 0);
        assert_eq!(report.refusal_fallback_events, 0);
        assert_eq!(report.malformed_lines, 0);
        assert!(!report.downgraded);

        // Dated snapshot suffix (YYYYMMDD) matches cleanly; non-date suffixes do NOT.
        let dated_jsonl = [
            json!({"type": "assistant", "message": {"model": "claude-opus-5-6-20260514", "role": "assistant", "content": []}}),
            json!({
                "type": "result",
                "subtype": "success",
                "is_error": false,
                "modelUsage": {
                    "claude-opus-5-6-20260514": {"inputTokens": 10, "outputTokens": 20, "canonicalModel": "claude-opus-5-6-20260514"}
                }
            }),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
        let dated = check_claude_served_models("claude-opus-5-6", &dated_jsonl);
        assert_eq!(
            dated.observed_models,
            BTreeSet::from(["claude-opus-5-6-20260514".to_owned()])
        );
        assert!(!dated.downgraded);
        assert!(dated.mismatched_models.is_empty());

        assert!(claude_model_matches_requested("claude-opus-5-6", "claude-opus-5-6"));
        assert!(claude_model_matches_requested("claude-opus-5-6", "CLAUDE-OPUS-5-6-20261225"));
        assert!(!claude_model_matches_requested("claude-opus-5-6", "claude-opus-5-6-mini"));
        assert!(!claude_model_matches_requested("claude-opus-5-6", "claude-opus-5-6-2026"));
        assert!(!claude_model_matches_requested("claude-opus-5-6", "claude-opus-5-6-202605141"));
        assert!(!claude_model_matches_requested("claude-opus-5-6-20260514", "claude-opus-5-6-20260101"));
        assert!(!claude_model_matches_requested("claude-opus-5-6", "claude-opus-5-5"));
        assert!(!claude_model_matches_requested("claude-opus-5-6", "claude-sonnet-5-6"));
        assert!(!claude_model_matches_requested("claude-opus-5-6", ""));
        assert!(claude_model_matches_requested("none", "claude-opus-5-6"));

        // Real `<synthetic>` local rate-limit assistant message (verified in data/runs/r1634 & r1547)
        // must NOT trigger a false-positive model downgrade.
        let synthetic_jsonl = [
            json!({"type": "assistant", "message": {"model": "claude-opus-5-6", "role": "assistant", "content": []}}),
            json!({
                "type": "assistant",
                "message": {
                    "model": "<synthetic>",
                    "role": "assistant",
                    "stop_reason": "stop_sequence",
                    "content": [{"type": "text", "text": "You've hit your 5-hour limit"}],
                    "usage": {"input_tokens": 0, "output_tokens": 0}
                }
            }),
            json!({
                "type": "result",
                "subtype": "success",
                "is_error": true,
                "api_error_status": 429,
                "modelUsage": {"claude-opus-5-6": {"inputTokens": 12, "outputTokens": 43681, "canonicalModel": "claude-opus-5-6"}}
            }),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
        let synth = check_claude_served_models("claude-opus-5-6", &synthetic_jsonl);
        assert_eq!(synth.synthetic_assistant_events, 1);
        assert_eq!(
            synth.observed_models,
            BTreeSet::from(["claude-opus-5-6".to_owned()])
        );
        assert!(!synth.downgraded);

        // Minimal test-harness CLI stream (`fake-claude.py` emits no model fields): honest empty report.
        let fake_jsonl = [
            json!({"type": "assistant", "message": {"content": [{"type": "text", "text": "I am working"}]}}),
            json!({"type": "result", "finished": true}),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
        let fake = check_claude_served_models("test-model", &fake_jsonl);
        assert!(fake.observed_models.is_empty());
        assert!(!fake.downgraded);
        assert_eq!(fake.malformed_lines, 0);
    }

    #[test]
    fn claude_served_models_silent_single_turn_downgrade_and_refusal_fallback() {
        // 1. Silent single-turn downgrade without any fallback event: system:init echoes requested model,
        //    but assistant.message.model & result.modelUsage reveal claude-sonnet-5-6.
        let silent_jsonl = [
            json!({"type": "system", "subtype": "init", "model": "claude-opus-5-6"}),
            json!({
                "type": "assistant",
                "message": {"model": "claude-sonnet-5-6", "role": "assistant", "content": [{"type": "text", "text": "done"}]}
            }),
            json!({
                "type": "result",
                "subtype": "success",
                "is_error": false,
                "modelUsage": {"claude-sonnet-5-6": {"inputTokens": 50, "outputTokens": 120, "canonicalModel": "claude-sonnet-5-6"}}
            }),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
        let silent = check_claude_served_models("claude-opus-5-6", &silent_jsonl);
        assert!(silent.downgraded);
        assert_eq!(
            silent.observed_models,
            BTreeSet::from(["claude-sonnet-5-6".to_owned()]),
            "system:init echoes --model and must not pollute observed served models"
        );
        assert_eq!(
            silent.mismatched_models,
            BTreeSet::from(["claude-sonnet-5-6".to_owned()])
        );
        assert_eq!(
            silent.assistant_model_counts,
            BTreeMap::from([("claude-sonnet-5-6".to_owned(), 1)])
        );

        // 2. Real Anthropic safeguard refusal fallback verified against data/runs/r0196.tar.zst:
        //    CLI exits 0 with is_error=false while silently switching from claude-opus-5-6 to claude-opus-5-5.
        let fallback_jsonl = [
            json!({"type": "system", "subtype": "init", "model": "claude-opus-5-6"}),
            json!({
                "type": "system",
                "subtype": "model_refusal_fallback",
                "trigger": "refusal",
                "direction": "retry",
                "scope": "session",
                "original_model": "claude-opus-5-6",
                "fallback_model": "claude-opus-5-5",
                "api_refusal_category": "cryptanalysis"
            }),
            json!({"type": "assistant", "message": {"model": "claude-opus-5-5", "role": "assistant", "content": [{"type": "thinking", "thinking": "..."}]}}),
            json!({"type": "assistant", "message": {"model": "claude-opus-5-5", "role": "assistant", "content": [{"type": "text", "text": "answer"}]}}),
            json!({
                "type": "result",
                "subtype": "success",
                "is_error": false,
                "safety_stops": 1,
                "modelUsage": {
                    "claude-opus-5-6": {"inputTokens": 2, "outputTokens": 0, "canonicalModel": "claude-opus-5-6"},
                    "claude-opus-5-5": {"inputTokens": 16, "outputTokens": 14150, "canonicalModel": "claude-opus-5-5"}
                },
                "model_usage_since_last_result": {
                    "claude-opus-5-6": {"inputTokens": 2, "outputTokens": 0, "canonicalModel": "claude-opus-5-6"},
                    "claude-opus-5-5": {"inputTokens": 16, "outputTokens": 14150, "canonicalModel": "claude-opus-5-5"}
                }
            }),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
        let fb = check_claude_served_models("claude-opus-5-6", &fallback_jsonl);
        assert!(fb.downgraded);
        assert_eq!(fb.refusal_fallback_events, 1);
        assert_eq!(
            fb.observed_models,
            BTreeSet::from(["claude-opus-5-5".to_owned(), "claude-opus-5-6".to_owned()])
        );
        assert_eq!(
            fb.mismatched_models,
            BTreeSet::from(["claude-opus-5-5".to_owned()])
        );
        assert_eq!(
            fb.assistant_model_counts,
            BTreeMap::from([("claude-opus-5-5".to_owned(), 2)])
        );

        // 3. Alias-keyed modelUsage whose nested canonicalModel reveals a different served model.
        let alias_jsonl = json!({
            "type": "result",
            "subtype": "success",
            "is_error": false,
            "modelUsage": {
                "claude-opus-5-6": {"inputTokens": 100, "outputTokens": 50, "canonicalModel": "claude-opus-5-5"}
            }
        })
        .to_string();
        let alias = check_claude_served_models("claude-opus-5-6", &alias_jsonl);
        assert!(alias.downgraded);
        assert_eq!(
            alias.mismatched_models,
            BTreeSet::from(["claude-opus-5-5".to_owned()])
        );
    }

    #[test]
    fn claude_served_models_mid_conversation_multi_turn_downgrade() {
        // Turn 1 runs on claude-opus-5-6, turn 2 silently switches to claude-opus-5-5,
        // and turn 3 runs on claude-sonnet-5-6; modelUsage aggregates all served models.
        let multi_jsonl = [
            json!({"type": "system", "subtype": "init", "model": "claude-opus-5-6"}),
            json!({"type": "assistant", "message": {"model": "claude-opus-5-6", "role": "assistant", "content": [{"type": "thinking", "thinking": "step 1"}]}}),
            json!({"type": "assistant", "message": {"model": "claude-opus-5-6", "role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "mcp__computer__execute", "input": {"command": "ls"}}]}}),
            json!({"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}}),
            json!({"type": "assistant", "message": {"model": "claude-opus-5-5", "role": "assistant", "content": [{"type": "tool_use", "id": "t2", "name": "mcp__computer__execute", "input": {"command": "cat a"}}]}}),
            json!({"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "content": "data"}]}}),
            json!({"type": "assistant", "message": {"model": "claude-sonnet-5-6", "role": "assistant", "content": [{"type": "text", "text": "finished"}]}}),
            json!({
                "type": "result",
                "subtype": "success",
                "is_error": false,
                "modelUsage": {
                    "claude-opus-5-6": {"inputTokens": 40, "outputTokens": 200},
                    "claude-opus-5-5": {"inputTokens": 30, "outputTokens": 150},
                    "claude-sonnet-5-6": {"inputTokens": 25, "outputTokens": 100}
                }
            }),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");

        let report = check_claude_served_models("claude-opus-5-6", &multi_jsonl);
        assert!(report.downgraded);
        assert_eq!(
            report.observed_models,
            BTreeSet::from([
                "claude-opus-5-5".to_owned(),
                "claude-opus-5-6".to_owned(),
                "claude-sonnet-5-6".to_owned(),
            ])
        );
        assert_eq!(
            report.mismatched_models,
            BTreeSet::from([
                "claude-opus-5-5".to_owned(),
                "claude-sonnet-5-6".to_owned(),
            ])
        );
        assert_eq!(
            report.assistant_model_counts,
            BTreeMap::from([
                ("claude-opus-5-5".to_owned(), 1),
                ("claude-opus-5-6".to_owned(), 2),
                ("claude-sonnet-5-6".to_owned(), 1),
            ])
        );

        // Even if assistant events all matched, a mismatch only in result.modelUsage or
        // result.model_usage_since_last_result must still be caught.
        let usage_only_jsonl = [
            json!({"type": "assistant", "message": {"model": "claude-opus-5-6", "role": "assistant", "content": []}}),
            json!({
                "type": "result",
                "subtype": "success",
                "is_error": false,
                "modelUsage": {"claude-opus-5-6": {"inputTokens": 10, "outputTokens": 10}},
                "model_usage_since_last_result": {
                    "claude-opus-5-6": {"inputTokens": 10, "outputTokens": 10},
                    "claude-haiku-5-5": {"inputTokens": 5, "outputTokens": 5}
                }
            }),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
        let usage_only = check_claude_served_models("claude-opus-5-6", &usage_only_jsonl);
        assert!(usage_only.downgraded);
        assert_eq!(
            usage_only.mismatched_models,
            BTreeSet::from(["claude-haiku-5-5".to_owned()])
        );
    }

    #[test]
    fn claude_served_models_malformed_and_partial_lines_are_fail_safe_and_lossless() {
        let noisy_jsonl = concat!(
            "\n",
            "   \n",
            "{\"type\":\"assistant\",\"message\":{\"model\":\"claude-opus-5-6\",\"content\":[]}}\n",
            "not json at all\n",
            "{\"type\":\"assistant\",\"message\":{\"model\":\"claude-son\n",
            "[1, 2, 3]\n",
            "42\n",
            "{\"type\":\"assistant\",\"message\":{\"model\":\"claude-sonnet-5-6\",\"content\":[]}}\n",
            "{\"type\":\"result\",\"modelUsage\":{\"claude-opus-5-6\":{},\"claude-sonnet-5-6\":{}}"
        );
        let report = check_claude_served_models("claude-opus-5-6", noisy_jsonl);
        // 5 malformed lines: "not json at all", truncated assistant, "[1, 2, 3]", "42", truncated result.
        assert_eq!(report.malformed_lines, 5);
        assert_eq!(
            report.observed_models,
            BTreeSet::from(["claude-opus-5-6".to_owned(), "claude-sonnet-5-6".to_owned()])
        );
        assert_eq!(
            report.mismatched_models,
            BTreeSet::from(["claude-sonnet-5-6".to_owned()])
        );
        assert!(report.downgraded);

        // Streaming path must forward raw bytes losslessly AND match batch parser identically.
        let mut forwarded = Vec::new();
        let (_, stream_report) = stream_cli_stdout(
            io::Cursor::new(noisy_jsonl.as_bytes()),
            &mut forwarded,
            Some("claude-opus-5-6"),
        )
        .unwrap();
        assert_eq!(
            forwarded,
            noisy_jsonl.as_bytes(),
            "stream_cli_stdout must preserve raw .jsonl bytes losslessly"
        );
        assert_eq!(stream_report.unwrap(), report);

        // Invalid UTF-8 bytes in streaming mode must still forward byte-for-byte and count as malformed.
        let mut bad_utf8 = noisy_jsonl.as_bytes().to_vec();
        bad_utf8.extend_from_slice(b"\n\xff\xfeinvalid\n");
        let mut forwarded_bad = Vec::new();
        let (_, bad_report) = stream_cli_stdout(
            io::Cursor::new(&bad_utf8),
            &mut forwarded_bad,
            Some("claude-opus-5-6"),
        )
        .unwrap();
        assert_eq!(forwarded_bad, bad_utf8);
        assert_eq!(bad_report.unwrap().malformed_lines, 6);

        // Non-Claude streaming path returns None for Claude report while forwarding losslessly.
        let mut forwarded_other = Vec::new();
        let (_, none_report) = stream_cli_stdout(
            io::Cursor::new(noisy_jsonl.as_bytes()),
            &mut forwarded_other,
            None,
        )
        .unwrap();
        assert_eq!(forwarded_other, noisy_jsonl.as_bytes());
        assert!(none_report.is_none());
    }

    #[test]
    fn exit_guard_persists_claude_served_model_report_and_omits_for_other_clis() {
        let dir = TempDir::new("guard-served-model");
        let mut cfg = sample_cfg("claude", false);
        cfg.model = "claude-opus-5-6".to_owned();
        cfg.runs_root = dir.0.clone();
        fs::create_dir_all(cfg.trace_dir()).unwrap();
        File::create(cfg.tool_advertised_marker_path()).unwrap();

        let report = check_claude_served_models(
            "claude-opus-5-6",
            &[
                json!({"type": "system", "subtype": "model_refusal_fallback", "original_model": "claude-opus-5-6", "fallback_model": "claude-opus-5-5"}),
                json!({"type": "assistant", "message": {"model": "claude-opus-5-5", "content": []}}),
                json!({"type": "result", "modelUsage": {"claude-opus-5-6": {}, "claude-opus-5-5": {}}}),
            ]
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("\n"),
        );

        let mut g_claude = AgentExitGuard::new(&cfg);
        g_claude.set_outcome(0, false, None);
        g_claude.set_served_models(report);
        assert_eq!(g_claude.finalize_with(|_| Ok(())).unwrap(), 0);

        let saved: Value =
            serde_json::from_slice(&fs::read(cfg.exit_json_path()).unwrap()).unwrap();
        assert_eq!(saved["code"], json!(0));
        assert_eq!(saved["rate_limited"], json!(false));
        assert_eq!(saved["requested_model"], json!("claude-opus-5-6"));
        assert_eq!(
            saved["served_models"],
            json!(["claude-opus-5-5", "claude-opus-5-6"])
        );
        assert_eq!(saved["mismatched_models"], json!(["claude-opus-5-5"]));
        assert_eq!(saved["model_downgraded"], json!(true));
        assert_eq!(saved["assistant_model_counts"], json!({"claude-opus-5-5": 1}));
        assert_eq!(saved["synthetic_assistant_events"], json!(0));
        assert_eq!(saved["refusal_fallback_events"], json!(1));
        assert_eq!(saved["malformed_jsonl_lines"], json!(0));

        // Non-Claude exit guard omits Claude-specific fields cleanly.
        cfg.request_index = 2;
        File::create(cfg.tool_advertised_marker_path()).unwrap();
        let mut g_other = AgentExitGuard::new(&cfg);
        g_other.set_outcome(0, false, None);
        assert_eq!(g_other.finalize_with(|_| Ok(())).unwrap(), 0);
        let saved_other: Value =
            serde_json::from_slice(&fs::read(cfg.exit_json_path()).unwrap()).unwrap();
        assert!(saved_other.get("model_downgraded").is_none());
        assert!(saved_other.get("served_models").is_none());
    }

    #[test]
    fn board_turn_env_and_execute_args_round_trip_for_all_clis() {
        assert_eq!(parse_board_turn_env(None).unwrap(), None);
        assert_eq!(parse_board_turn_env(Some("")).unwrap(), None);
        assert_eq!(parse_board_turn_env(Some("1")).unwrap(), Some(1));
        assert_eq!(parse_board_turn_env(Some("3")).unwrap(), Some(3));
        assert_eq!(parse_board_turn_env(Some("100")).unwrap(), Some(100));
        for bad in ["0", "101", "-1", "abc", " 3"] {
            assert!(
                parse_board_turn_env(Some(bad)).is_err(),
                "expected BOARD_TURN={bad:?} rejection"
            );
        }

        // When board_turn is None: execute_args & shell_execute_args omit `--board-turn`.
        let solo = sample_cfg("claude", false);
        let solo_exec = solo.execute_args();
        assert!(!solo_exec.iter().any(|a| a == "--board-turn"));
        assert!(!solo.shell_execute_args().iter().any(|a| a == "--board-turn"));
        let solo_exec_refs: Vec<&str> = solo_exec.iter().skip(1).map(String::as_str).collect();
        let parsed_solo = crate::daemons::parse_execute_cli_args(&solo_exec_refs).unwrap();
        assert_eq!(parsed_solo.board_turn, None);
        assert!(!parsed_solo.allow_unbounded);

        // When board_turn is Some(3): appended to execute_args, shell_execute_args, and every CLI MCP config.
        let mut board_cfg = sample_cfg("claude", false);
        board_cfg.board_turn = Some(3);
        let exec_args = board_cfg.execute_args();
        assert_eq!(&exec_args[exec_args.len() - 2..], &["--board-turn", "3"]);
        let exec_refs: Vec<&str> = exec_args.iter().skip(1).map(String::as_str).collect();
        let parsed_exec = crate::daemons::parse_execute_cli_args(&exec_refs).unwrap();
        assert_eq!(parsed_exec.board_turn, Some(3));
        assert!(!parsed_exec.allow_unbounded);

        let sh_args = board_cfg.shell_execute_args();
        assert_eq!(sh_args[1], "--unbounded");
        assert_eq!(&sh_args[sh_args.len() - 2..], &["--board-turn", "3"], "shell lost board turn");
        let sh_refs: Vec<&str> = sh_args.iter().skip(1).map(String::as_str).collect();
        let parsed_sh = crate::daemons::parse_execute_cli_args(&sh_refs).unwrap();
        assert_eq!(parsed_sh.board_turn, Some(3));
        assert!(parsed_sh.allow_unbounded);

        let claude_mcp = build_claude_mcp_json(&board_cfg);
        let claude_args = claude_mcp["mcpServers"]["computer"]["args"]
            .as_array()
            .unwrap();
        assert_eq!(claude_args[claude_args.len() - 2], json!("--board-turn"), "claude lost board turn");
        assert_eq!(claude_args[claude_args.len() - 1], json!("3"));

        let agy_mcp = build_agy_mcp_json(&board_cfg);
        let agy_args = agy_mcp["mcpServers"]["computer"]["args"]
            .as_array()
            .unwrap();
        assert_eq!(agy_args[agy_args.len() - 2], json!("--board-turn"), "agy lost board turn");
        assert_eq!(agy_args[agy_args.len() - 1], json!("3"));

        let codex_args = build_codex_args(&board_cfg).unwrap();
        assert!(codex_args
            .iter()
            .any(|a| a.starts_with("mcp_servers.computer.args=") && a.contains("\"--board-turn\",\"3\"")), "codex lost board turn");
    }

    #[test]
    fn inkling_agent_loop_forwards_board_turn_over_vsock() {
        use lab_primitives::frame::read_json_line;
        use std::os::unix::net::UnixStream;

        // 1. Over UnixStream::pair, verify wire JSON omits `board_turn` when None and sends `3` when Some(3).
        for (label, turn) in [("solo", None), ("board-turn-3", Some(3u64))] {
            let dir = TempDir::new(&format!("inkling-bt-{label}"));
            let mut cfg = sample_cfg("inkling", false);
            cfg.agent_name = "i".to_owned();
            cfg.model = "base".to_owned();
            cfg.effort = "high".to_owned();
            cfg.runs_root = dir.0.join("runs");
            cfg.jobs_root = dir.0.join("jobs");
            cfg.board_turn = turn;
            fs::create_dir_all(cfg.trace_dir()).unwrap();
            fs::create_dir_all(cfg.inkling_history_path().parent().unwrap()).unwrap();
            fs::create_dir_all(cfg.jobs_dir()).unwrap();

            let turn1 = serde_json::to_vec(&json!({
                "content": "checking board",
                "finish_reason": "tool_calls",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "execute", "arguments": {"command": "board read"}}}
                ]
            }))
            .unwrap();
            let turn2 = serde_json::to_vec(&json!({
                "content": "done",
                "finish_reason": "stop",
                "tool_calls": []
            }))
            .unwrap();
            let worker = spawn_turn_worker(
                cfg.jobs_dir(),
                vec![
                    (json!({"status": "done", "exit": 0}), turn1),
                    (json!({"status": "done", "exit": 0}), turn2),
                ],
            );

            let (client, mut server) = UnixStream::pair().unwrap();
            let vsock_srv = thread::spawn(move || {
                let req = read_json_line(&mut BufReader::new(&server)).unwrap();
                server
                    .write_all(b"{\"exit\":0,\"timed_out\":false,\"output\":\"ok\\n\"}\n")
                    .unwrap();
                req
            });

            let outcome = run_inkling_agent_loop_with_exec(
                &cfg,
                "go",
                &mut Vec::new(),
                |journal, caller, agent, _vsock, args| {
                    crate::daemons::invoke_guest_command_over_stream(
                        journal,
                        caller,
                        agent,
                        &client,
                        args,
                        false,
                        cfg.board_turn,
                    )
                },
            )
            .unwrap();
            worker.join().unwrap();
            let observed_req = vsock_srv.join().unwrap();
            assert_eq!(outcome, (0, false, None));
            assert_eq!(observed_req["command"], "board read");
            match turn {
                Some(t) => assert_eq!(observed_req["board_turn"], json!(t)),
                None => assert!(observed_req.get("board_turn").is_none()),
            }
        }

        // 2. Direct proof that `run_inkling_agent_loop` forwards `cfg.board_turn` into
        //    `invoke_guest_command_with_mode`: an out-of-range `Some(101)` is rejected by
        //    `validate_board_turn` BEFORE dialing `vsock_path`.
        let dir = TempDir::new("inkling-bt-direct");
        let mut cfg = sample_cfg("inkling", false);
        cfg.agent_name = "i".to_owned();
        cfg.model = "base".to_owned();
        cfg.effort = "high".to_owned();
        cfg.runs_root = dir.0.join("runs");
        cfg.jobs_root = dir.0.join("jobs");
        cfg.vsock_path = dir.0.join("never-dialed").to_string_lossy().into_owned();
        cfg.board_turn = Some(101);
        fs::create_dir_all(cfg.trace_dir()).unwrap();
        fs::create_dir_all(cfg.inkling_history_path().parent().unwrap()).unwrap();
        fs::create_dir_all(cfg.jobs_dir()).unwrap();

        let turn1 = serde_json::to_vec(&json!({
            "content": "checking board",
            "finish_reason": "tool_calls",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "execute", "arguments": {"command": "board read"}}}
            ]
        }))
        .unwrap();
        let turn2 = serde_json::to_vec(&json!({
            "content": "done",
            "finish_reason": "stop",
            "tool_calls": []
        }))
        .unwrap();
        let worker = spawn_turn_worker(
            cfg.jobs_dir(),
            vec![
                (json!({"status": "done", "exit": 0}), turn1),
                (json!({"status": "done", "exit": 0}), turn2),
            ],
        );
        let mut out_buf = Vec::new();
        let outcome = run_inkling_agent_loop(&cfg, "go", &mut out_buf).unwrap();
        worker.join().unwrap();
        assert_eq!(outcome, (0, false, None));
        let out_txt = String::from_utf8(out_buf).unwrap();
        assert!(
            out_txt.contains("invalid board_turn: 101"),
            "run_inkling_agent_loop must forward cfg.board_turn into invoke_guest_command_with_mode: {out_txt}"
        );
    }
}
