//! Computer definition validation, content-addressed ID, resource budgets, tar exclude
//! formatting, and VM/agent environment rendering.

use crate::{
    board::is_valid_board_name,
    constants::{
        AGENT_CLI_MEMORY_MB, INKLING_EFFORTS, MAX_AGENTS, MAX_EXCLUDES, MAX_EXCLUDE_LEN,
        MAX_REQUEST_BYTES, SUPPORTED_CLIS, VM_DEVICE_OVERHEAD_MB,
    },
    hash::{decode_hex_32, encode_hex},
    io::io_error,
    validate::{
        is_valid_agent_name, is_valid_checkpoint_name, is_valid_cli_token,
        is_valid_filename_component, is_valid_hex16, is_valid_snapshot_name,
    },
};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, io};

/// Content-addressed 16-hex computer ID (identical to `id` in `lib/default.nix`: sorted, compact JSON).
pub fn computer_id(definition: &Value) -> String {
    encode_hex(&Sha256::digest(definition.to_string().as_bytes())[..8])
}

/// What is known of one request asked of an agent. The runner sees no more than this, so an
/// outcome that was cut off is `Unknown` and is never asked again.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RequestState {
    Running,
    Finished,
    /// Exit status of the agent's CLI, never 0.
    Failed(i64),
    Unknown,
}

/// VM memory budget in MiB (`memory` GiB + `VM_DEVICE_OVERHEAD_MB`).
pub fn vm_memory_budget_mb(definition: &Value) -> u64 {
    definition["memory"]
        .as_u64()
        .unwrap_or(1)
        .saturating_mul(1024)
        .saturating_add(VM_DEVICE_OVERHEAD_MB)
}

/// Host agent CLI memory budget in MiB (`AGENT_CLI_MEMORY_MB` per non-`shell` agent).
pub fn agent_cli_memory_budget_mb(definition: &Value) -> u64 {
    definition["agents"].as_object().map_or(0, |agents| {
        agents
            .values()
            .filter(|a| a["cli"] != "shell")
            .count() as u64
            * AGENT_CLI_MEMORY_MB
    })
}

/// Guest `/work` and `/scratch` disk image size in bytes (`disk` GiB).
pub fn disk_size_bytes(definition: &Value) -> u64 {
    definition["disk"].as_u64().unwrap_or(1) << 30
}

fn is_valid_inherit_folder(folder: &str) -> bool {
    folder == "."
        || (!folder.starts_with('-')
            && folder
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
            && is_valid_filename_component(folder))
}

/// Validates and normalizes a single relative path in `inherits.exclude`.
pub fn normalize_exclude_path(raw: &str) -> io::Result<String> {
    if raw.is_empty() || raw.len() > MAX_EXCLUDE_LEN {
        return Err(io_error("exclude path must be 1 to 256 bytes"));
    }
    if raw.starts_with('/') {
        return Err(io_error(format!("exclude path must be relative: {raw}")));
    }
    if raw
        .bytes()
        .any(|b| matches!(b, b'\0' | b'\n' | b'\r' | b'*' | b'?' | b'[' | b']'))
    {
        return Err(io_error(format!(
            "exclude path contains disallowed characters: {raw}"
        )));
    }
    let trimmed = raw.strip_prefix("./").unwrap_or(raw);
    let trimmed = trimmed.strip_suffix('/').unwrap_or(trimmed);
    if trimmed.is_empty() {
        return Err(io_error(format!(
            "exclude path must name a file or folder: {raw}"
        )));
    }
    for part in trimmed.split('/') {
        if part.is_empty() || part == "." || part == ".." {
            return Err(io_error(format!(
                "exclude path has invalid component: {raw}"
            )));
        }
    }
    Ok(trimmed.to_owned())
}

pub fn validate_exclude_list(v: &Value) -> io::Result<Vec<String>> {
    let arr = v
        .as_array()
        .ok_or_else(|| io_error("inherits.exclude must be a list of relative paths"))?;
    if arr.len() > MAX_EXCLUDES {
        return Err(io_error(format!(
            "inherits.exclude may list at most {MAX_EXCLUDES} paths"
        )));
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item
            .as_str()
            .ok_or_else(|| io_error("inherits.exclude entries must be strings"))?;
        out.push(normalize_exclude_path(s)?);
    }
    Ok(out)
}

/// Formats the newline-separated `/tmp/exclude` file packed into `given.tar` for GNU
/// `tar --no-wildcards --exclude-from`.
///
/// Coordinate invariant: every entry in `exclude` is ALWAYS interpreted relative to `folder`
/// (the inherited root), never heuristically stripped or guessed.
pub fn build_exclude_file(folder: &str, exclude: &[String]) -> io::Result<String> {
    if !is_valid_inherit_folder(folder) {
        return Err(io_error(format!("invalid inherit folder: {folder}")));
    }
    let mut lines = BTreeSet::new();
    for raw in exclude {
        let clean = normalize_exclude_path(raw)?;
        let entry = if folder == "." {
            format!("./{clean}")
        } else {
            format!("{folder}/{clean}")
        };
        lines.insert(entry);
    }
    if lines.is_empty() {
        return Ok(String::new());
    }
    let mut out = String::new();
    for line in lines {
        out.push_str(&line);
        out.push('\n');
    }
    Ok(out)
}

fn validate_work_files(files: &Map<String, Value>) -> io::Result<()> {
    for (name, v) in files {
        if !is_valid_filename_component(name) {
            return Err(io_error(format!("not a file name: {name}")));
        }
        match v {
            Value::String(_) => {}
            Value::Object(inner) => validate_work_files(inner)?,
            _ => {
                return Err(io_error(format!(
                    "{name} must be text, a path or a folder"
                )))
            }
        }
    }
    Ok(())
}

fn validate_agent(name: &str, agent: &Value) -> io::Result<()> {
    let wrong = |what: &str| Err(io_error(format!("agent {name}: {what}")));
    if !is_valid_agent_name(name) {
        return wrong("its name must be a short word");
    }
    let fields = agent
        .as_object()
        .ok_or_else(|| io_error("an agent is a set of fields"))?;
    const REQUIRED: [&str; 4] = ["cli", "effort", "model", "requests"];
    const OPTIONAL: [&str; 4] = ["temperature", "top_p", "max_tokens", "seed"];
    if REQUIRED.iter().any(|f| !fields.contains_key(*f))
        || fields
            .keys()
            .any(|k| !REQUIRED.contains(&k.as_str()) && !OPTIONAL.contains(&k.as_str()) && k != "onWake")
    {
        return wrong("it has a cli, a model, an effort and requests");
    }
    let Some(cli) = agent["cli"].as_str().filter(|c| SUPPORTED_CLIS.contains(c)) else {
        return wrong("no such CLI");
    };
    let has_sampling_fields = OPTIONAL.iter().any(|f| fields.contains_key(*f));
    if has_sampling_fields && cli != "inkling" {
        return wrong("temperature, top_p, max_tokens and seed are only supported for cli=inkling");
    }
    if let Some(temp) = fields.get("temperature") {
        let valid = temp
            .as_f64()
            .is_some_and(|t| t.is_finite() && (0.0..=2.0).contains(&t));
        if !valid {
            return wrong("temperature must be a finite number from 0 to 2");
        }
    }
    if let Some(top_p) = fields.get("top_p") {
        let valid = top_p
            .as_f64()
            .is_some_and(|p| p.is_finite() && p > 0.0 && p <= 1.0);
        if !valid {
            return wrong("top_p must be a finite number in (0, 1]");
        }
    }
    if let Some(max_tokens) = fields.get("max_tokens") {
        let valid = max_tokens
            .as_u64()
            .is_some_and(|n| (1..=16_384).contains(&n));
        if !valid {
            return wrong("max_tokens must be an integer from 1 to 16384");
        }
    }
    if let Some(seed) = fields.get("seed") {
        if seed.as_u64().is_none() {
            return wrong("seed must be a non-negative integer");
        }
    }
    let Some(model) = agent["model"].as_str() else {
        return wrong("model is not a name");
    };
    let Some(effort) = agent["effort"].as_str() else {
        return wrong("effort is not a name");
    };
    match cli {
        "shell" => {
            if !is_valid_cli_token(model) {
                return wrong("model is not a name");
            }
            if !is_valid_cli_token(effort) {
                return wrong("effort is not a name");
            }
            if model != "none" || effort != "none" {
                return wrong("a shell must use model=none and effort=none");
            }
        }
        "inkling" => {
            if !is_valid_checkpoint_name(model) {
                return wrong(
                    "inkling model must be a valid checkpoint name ([a-z0-9][a-z0-9._-]{0,63}, not none/both)",
                );
            }
            if !INKLING_EFFORTS.contains(&effort) {
                return wrong(
                    "inkling effort must be one of: none, minimal, low, medium, high, xhigh, max",
                );
            }
        }
        _ => {
            if !is_valid_cli_token(model) {
                return wrong("model is not a name");
            }
            if !is_valid_cli_token(effort) {
                return wrong("effort is not a name");
            }
            if model == "none" {
                return wrong("every CLI but a shell has to name its model");
            }
            if effort == "none" {
                return wrong("every CLI but a shell has to name its effort");
            }
        }
    }
    let requests = agent["requests"]
        .as_array()
        .ok_or_else(|| io_error("requests must be a list"))?;
    if !requests.iter().chain(fields.get("onWake")).all(|r|
        r.as_str().is_some_and(|s| !s.trim().is_empty() && s.len() <= MAX_REQUEST_BYTES))
    {
        return wrong("requests and onWake must be non-empty text within the prompt byte limit");
    }
    Ok(())
}

fn validate_board_binding(board: &Value) -> io::Result<()> {
    let fields = board
        .as_object()
        .ok_or_else(|| io_error("board must be an object with group, member and mode"))?;
    const KEYS: [&str; 3] = ["group", "member", "mode"];
    if fields.len() != KEYS.len() || KEYS.iter().any(|k| !fields.contains_key(*k)) {
        return Err(io_error(
            "board must have exact fields group, member and mode",
        ));
    }
    if !fields["group"]
        .as_str()
        .is_some_and(|g| decode_hex_32(g).is_some())
    {
        return Err(io_error("board.group must be a 64-character lowercase hex digest"));
    }
    if !fields["member"]
        .as_str()
        .is_some_and(is_valid_board_name)
    {
        return Err(io_error(
            "board.member must match [a-z][a-z0-9_]{0,31}",
        ));
    }
    if fields["mode"].as_str() != Some("live") {
        return Err(io_error("board.mode must be 'live'"));
    }
    Ok(())
}

/// Validates a computer definition before any disk or unit is created.
pub fn validate_definition(definition: &Value) -> io::Result<()> {
    let fields = definition
        .as_object()
        .ok_or_else(|| io_error("a definition is a set of fields"))?;
    const KNOWN: [&str; 11] = [
        "agents",
        "conversation",
        "disk",
        "inherits",
        "inkling",
        "memory",
        "minutes",
        "network",
        "processors",
        "sample",
        "work",
    ];
    const OPTIONAL: [&str; 1] = ["board"];
    if let Some(f) = KNOWN.iter().find(|f| !fields.contains_key(**f)) {
        return Err(io_error(format!("{f} is missing")));
    }
    if let Some(f) = fields
        .keys()
        .find(|f| !KNOWN.contains(&f.as_str()) && !OPTIONAL.contains(&f.as_str()))
    {
        return Err(io_error(format!("a computer has no '{f}'")));
    }
    if let Some(board_val) = fields.get("board") {
        validate_board_binding(board_val)?;
    }
    let within = |f: &str, low: u64, high: u64| match definition[f].as_u64() {
        Some(n) if (low..=high).contains(&n) => Ok(()),
        _ => Err(io_error(format!("{f} must be {low} to {high}"))),
    };
    within("processors", 1, 24)?;
    within("memory", 1, 32)?;
    within("disk", 1, 200)?;
    within("inkling", 0, 1000)?;
    within("sample", 1, 1000)?;
    match &definition["minutes"] {
        Value::Null => {}
        v => match v.as_u64() {
            Some(n) if (1..=1440).contains(&n) => {}
            _ => return Err(io_error("minutes must be null or 1 to 1440")),
        },
    }
    if definition["network"] != "none" && definition["network"] != "internet" {
        return Err(io_error("network must be none or internet"));
    }
    let agents = definition["agents"]
        .as_object()
        .ok_or_else(|| io_error("agents must be a set, by name"))?;
    if agents.len() > MAX_AGENTS {
        return Err(io_error(format!("up to {MAX_AGENTS} agents")));
    }
    for (name, agent) in agents {
        validate_agent(name, agent)?;
        if agent.get("onWake").is_some() && (!fields.contains_key("board") || agent["requests"].as_array().unwrap().is_empty()) {
            return Err(io_error("onWake requires a board and an opening request"));
        }
    }
    validate_work_files(
        definition["work"]
            .as_object()
            .ok_or_else(|| io_error("work must be a set of files"))?,
    )?;
    let conversation = definition["conversation"]
        .as_bool()
        .ok_or_else(|| io_error("conversation must be true or false"))?;
    match &definition["inherits"] {
        Value::Null if conversation => Err(io_error("there is no conversation to continue")),
        Value::Null => Ok(()),
        Value::Object(i) => {
            let has_computer = i.contains_key("computer");
            let has_snapshot = i.contains_key("snapshot");
            let has_folder = i.contains_key("folder");
            let has_exclude = i.contains_key("exclude");
            let expected_len = if has_exclude { 3 } else { 2 };
            if !(has_computer ^ has_snapshot) || !has_folder || i.len() != expected_len {
                return Err(io_error(
                    "inherits names a computer or a snapshot, and one folder or '.'",
                ));
            }
            if has_computer
                && !i
                    .get("computer")
                    .and_then(Value::as_str)
                    .is_some_and(is_valid_hex16)
            {
                return Err(io_error(
                    "inherits names a computer or a snapshot, and one folder or '.'",
                ));
            }
            if has_snapshot
                && !i
                    .get("snapshot")
                    .and_then(Value::as_str)
                    .is_some_and(is_valid_snapshot_name)
            {
                return Err(io_error(
                    "inherits names a computer or a snapshot, and one folder or '.'",
                ));
            }
            if !i
                .get("folder")
                .and_then(Value::as_str)
                .is_some_and(is_valid_inherit_folder)
            {
                return Err(io_error(
                    "inherits names a computer or a snapshot, and one folder or '.'",
                ));
            }
            if has_exclude {
                validate_exclude_list(&i["exclude"])?;
            }
            Ok(())
        }
        _ => Err(io_error(
            "inherits names a computer or a snapshot, and one folder or '.'",
        )),
    }
}

/// Number of `/30` subnets inside `10.231.0.0/16` (`256 * 64 = 16,384`).
pub const RUN_IPV4_SLOTS: u32 = 16_384;

/// Maps any run number onto its `/30` subnet slot in `10.231.0.0/16`.
pub fn run_ipv4_slot(run_num: u32) -> u32 {
    run_num % RUN_IPV4_SLOTS
}

/// Returns `(gateway, guest)` IPv4 addresses for `run_num` inside `10.231.0.0/16`.
pub fn run_ipv4_addresses(run_num: u32) -> (String, String) {
    let slot = run_ipv4_slot(run_num);
    let third = slot / 64;
    let base = (slot % 64) * 4;
    (
        format!("10.231.{third}.{}", base + 1),
        format!("10.231.{third}.{}", base + 2),
    )
}

/// Formats `/run/lab/{run}/machine` environment file according to the computer's network mode.
pub fn format_machine_env(definition: &Value, run_num: u32) -> String {
    if definition["network"] == "internet" {
        let (gateway, address) = run_ipv4_addresses(run_num);
        format!(
            "PROCESSORS={}\nMEMORY={}\nNETWORK=internet\nADDRESS={address}\nGATEWAY={gateway}\nTAP=lab{run_num}\nNET_ARG=--net tap=lab{run_num},mac=02:00:00:00:00:02\n",
            definition["processors"],
            definition["memory"],
        )
    } else {
        format!(
            "PROCESSORS={}\nMEMORY={}\nNETWORK=none\nADDRESS=\nGATEWAY=\nTAP=\nNET_ARG=\n",
            definition["processors"],
            definition["memory"],
        )
    }
}

/// Formats `/run/systemd/system/computer@{run}.service.d/limits.conf`.
pub fn format_systemd_limits_conf(definition: &Value) -> String {
    let mut conf = format!(
        "[Service]\nCPUQuota={}%\nMemoryMax={}M\n",
        definition["processors"].as_u64().unwrap_or(1) * 100,
        vm_memory_budget_mb(definition),
    );
    if let Some(m) = definition["minutes"].as_u64() {
        conf.push_str(&format!("RuntimeMaxSec={m}min\n"));
    }
    conf
}

/// What `limits.conf` sets, by the names systemd's D-Bus interface uses. See `systemd_limits`.
pub const SYSTEMD_LIMIT_PROPERTIES: [&str; 3] =
    ["CPUQuotaPerSecUSec", "MemoryMax", "RuntimeMaxUSec"];

/// The values systemd reports for `SYSTEMD_LIMIT_PROPERTIES` once it applies `limits.conf`:
/// microseconds per second, bytes, and microseconds, where `u64::MAX` is no limit.
pub fn systemd_limits(definition: &Value) -> Vec<u64> {
    vec![
        definition["processors"].as_u64().unwrap_or(1) * 1_000_000,
        vm_memory_budget_mb(definition) << 20,
        definition["minutes"]
            .as_u64()
            .map_or(u64::MAX, |m| m * 60_000_000),
    ]
}

/// Formats the agent `about` description, reporting resources, network availability, and peers.
pub fn format_agent_environment_summary(
    definition: &Value,
    agent: &str,
    others: &[&str],
) -> String {
    let net_line = if definition["network"] == "internet" {
        "The internet is reachable."
    } else {
        "There is no internet."
    };
    let peers = if others.is_empty() {
        String::new()
    } else {
        format!(
            " You share it, with everything in it, with {}.",
            others.join(", ")
        )
    };
    let mut summary = match definition["minutes"].as_u64() {
        Some(m) => format!(
            "It has {} processors, {} GB of memory, {} GB of disk and {m} minutes. {net_line} You are agent {agent}.{peers} Every agent's conversation, yours included, can be read in /conversations.",
            definition["processors"], definition["memory"], definition["disk"],
        ),
        None => format!(
            "It has {} processors, {} GB of memory and {} GB of disk. {net_line} You are agent {agent}.{peers} Every agent's conversation, yours included, can be read in /conversations.",
            definition["processors"], definition["memory"], definition["disk"],
        ),
    };
    if let Some(member) = definition
        .get("board")
        .and_then(|b| b.get("member"))
        .and_then(Value::as_str)
    {
        summary.push_str(&format!(
            "\nYou are board member {member}. Use `/usr/local/bin/board` (`read [--after I]`, `get I > FILE`, `post CHANNEL FILE`, `help`) to exchange messages with peer computers.\nThe visible list is fixed during your turn; newer peer posts appear in your next turn if you have one."
        ));
    }
    summary
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn valid_def() -> Value {
        json!({
            "agents": {},
            "conversation": false,
            "disk": 20,
            "inherits": null,
            "inkling": 0,
            "memory": 4,
            "minutes": null,
            "network": "none",
            "processors": 4,
            "sample": 1,
            "work": {}
        })
    }

    #[test]
    fn validate_definition_checks_inkling_models_and_efforts_and_inherit_folder_leading_dash() {
        let mut d = valid_def();
        d["agents"] = json!({
            "a": { "cli": "inkling", "model": "base", "effort": "none", "requests": ["solve it"] },
            "b": { "cli": "inkling", "model": "post", "effort": "xhigh", "requests": ["verify"] },
            "c": { "cli": "inkling", "model": "ckpt-v2_0.1", "effort": "max", "requests": ["test"] }
        });
        assert!(validate_definition(&d).is_ok());
        assert_eq!(agent_cli_memory_budget_mb(&d), 3 * AGENT_CLI_MEMORY_MB);

        for bad_model in ["none", "both", "", "UPPER", "-lead", "../escape", "a..b", "a/b"] {
            let mut bad_d = valid_def();
            bad_d["agents"] = json!({
                "a": { "cli": "inkling", "model": bad_model, "effort": "none", "requests": ["hi"] }
            });
            assert!(
                validate_definition(&bad_d).is_err(),
                "expected inkling model={bad_model:?} to be rejected"
            );
        }

        for bad_effort in ["ultra", "HIGH", "0", "fast", ""] {
            let mut bad_d = valid_def();
            bad_d["agents"] = json!({
                "a": { "cli": "inkling", "model": "base", "effort": bad_effort, "requests": ["hi"] }
            });
            assert!(
                validate_definition(&bad_d).is_err(),
                "expected inkling effort={bad_effort:?} to be rejected"
            );
        }

        // Leading '-' in inherits.folder must be rejected (option injection defense).
        let mut dash_folder = valid_def();
        dash_folder["inherits"] = json!({
            "computer": "0123456789abcdef",
            "folder": "-rf"
        });
        assert!(validate_definition(&dash_folder).is_err());

        dash_folder["inherits"] = json!({
            "computer": "0123456789abcdef",
            "folder": "--checkpoint=1"
        });
        assert!(validate_definition(&dash_folder).is_err());

        // Valid folder still accepted.
        dash_folder["inherits"] = json!({
            "computer": "0123456789abcdef",
            "folder": "left_1-a"
        });
        assert!(validate_definition(&dash_folder).is_ok());
    }

    #[test]
    fn validate_definition_checks_optional_inkling_sampling_and_seed_fields() {
        let mut base_d = valid_def();
        base_d["agents"] = json!({
            "i": { "cli": "inkling", "model": "base", "effort": "none", "requests": ["hi"] }
        });
        validate_definition(&base_d).unwrap();
        let default_id = computer_id(&base_d);

        // Optional sampling & seed fields accepted for cli=inkling and alter computer_id.
        let mut sampled = base_d.clone();
        sampled["agents"]["i"]["temperature"] = json!(0.7);
        sampled["agents"]["i"]["top_p"] = json!(0.9);
        sampled["agents"]["i"]["max_tokens"] = json!(2048);
        sampled["agents"]["i"]["seed"] = json!(42);
        validate_definition(&sampled).unwrap();
        assert_ne!(computer_id(&sampled), default_id);

        // Boundary values accepted (temperature=0, 2.0, top_p=1.0, max_tokens=1, 16384, seed=0).
        let mut edge = base_d.clone();
        edge["agents"]["i"]["temperature"] = json!(0);
        edge["agents"]["i"]["top_p"] = json!(1.0);
        edge["agents"]["i"]["max_tokens"] = json!(16_384);
        edge["agents"]["i"]["seed"] = json!(0);
        validate_definition(&edge).unwrap();

        // Out-of-range or wrong-type optional fields rejected.
        for (field, bad_val) in [
            ("temperature", json!(-0.1)),
            ("temperature", json!(2.5)),
            ("temperature", json!(null)),
            ("temperature", json!("0.5")),
            ("top_p", json!(0.0)),
            ("top_p", json!(-0.5)),
            ("top_p", json!(1.1)),
            ("max_tokens", json!(0)),
            ("max_tokens", json!(16_385)),
            ("max_tokens", json!(100.5)),
            ("seed", json!(-1)),
            ("seed", json!(1.5)),
            ("seed", json!("42")),
            ("unknown_knob", json!(1)),
        ] {
            let mut bad = base_d.clone();
            bad["agents"]["i"][field] = bad_val.clone();
            assert!(
                validate_definition(&bad).is_err(),
                "expected rejection for {field}={bad_val}"
            );
        }

        // Sampling/seed fields on non-inkling CLIs are rejected (never silently ignored).
        for (cli, model, effort) in [
            ("shell", "none", "none"),
            ("claude", "claude-opus-5-6", "high"),
            ("codex", "gpt-6.3-astra", "high"),
            ("agy", "gemini", "high"),
        ] {
            let mut bad = valid_def();
            bad["agents"] = json!({
                "a": { "cli": cli, "model": model, "effort": effort, "requests": ["hi"], "temperature": 0.7 }
            });
            assert!(
                validate_definition(&bad).is_err(),
                "expected sampling fields rejected for cli={cli}"
            );
        }
    }

    #[test]
    fn build_exclude_file_always_resolves_relative_to_folder() {
        assert_eq!(build_exclude_file(".", &[]).unwrap(), "");
        let dot = build_exclude_file(
            ".",
            &[
                "b.txt".into(),
                "a/c.txt".into(),
                "dir/".into(),
                "./b.txt".into(),
            ],
        )
        .unwrap();
        assert_eq!(dot, "./a/c.txt\n./b.txt\n./dir\n");

        // Every exclude entry is strictly relative to `folder` — never heuristically stripped!
        let sub = build_exclude_file(
            "left",
            &["left/secret.txt".into(), "measure".into()],
        )
        .unwrap();
        assert_eq!(sub, "left/left/secret.txt\nleft/measure\n");
    }

    #[test]
    fn machine_env_limits_and_about_match_definition() {
        let mut d = valid_def();
        assert_eq!(vm_memory_budget_mb(&d), 4 * 1024 + VM_DEVICE_OVERHEAD_MB);
        assert_eq!(disk_size_bytes(&d), 20 << 30);

        let env_none = format_machine_env(&d, 5);
        assert!(env_none.contains("NETWORK=none\n"));
        assert!(env_none.contains("ADDRESS=\n"));
        assert!(!format_systemd_limits_conf(&d).contains("RuntimeMaxSec="));
        assert!(format_agent_environment_summary(&d, "a", &[]).contains("There is no internet."));

        d["network"] = json!("internet");
        d["minutes"] = json!(30);
        let env_inet = format_machine_env(&d, 5);
        assert!(env_inet.contains("ADDRESS=10.231.0.22\n"));
        assert!(env_inet.contains("GATEWAY=10.231.0.21\n"));
        // Run numbers past 9999 and across the 16,384 IPv4 wrap stay valid inside 10.231.0.0/16.
        assert_eq!(run_ipv4_addresses(9999), ("10.231.156.61".into(), "10.231.156.62".into()));
        assert_eq!(run_ipv4_addresses(10_000), ("10.231.156.65".into(), "10.231.156.66".into()));
        assert_eq!(run_ipv4_addresses(16_383), ("10.231.255.253".into(), "10.231.255.254".into()));
        assert_eq!(run_ipv4_addresses(16_384), ("10.231.0.1".into(), "10.231.0.2".into()));
        assert_eq!(run_ipv4_addresses(16_385), run_ipv4_addresses(1));
        let env_wrap = format_machine_env(&d, 16_384);
        assert!(env_wrap.contains("ADDRESS=10.231.0.2\n"));
        assert!(env_wrap.contains("GATEWAY=10.231.0.1\n"));
        assert!(env_wrap.contains("TAP=lab16384\n"));
        assert!(format_systemd_limits_conf(&d).contains("RuntimeMaxSec=30min\n"));
        let about = format_agent_environment_summary(&d, "a", &["b"]);
        assert!(about.contains("30 minutes"));
        assert!(about.contains("The internet is reachable."));
        assert!(about.contains("with b."));
        assert!(!about.contains("/usr/local/bin/board"));
    }

    #[test]
    fn validate_definition_and_summary_handle_optional_board_binding() {
        let solo = valid_def();
        validate_definition(&solo).unwrap();
        let solo_id = computer_id(&solo);
        let solo_about = format_agent_environment_summary(&solo, "a", &[]);
        assert!(!solo_about.contains("/usr/local/bin/board"));
        assert!(!solo_about.contains('\n'));

        let group = "a".repeat(64);
        let mut live = solo.clone();
        live["board"] = json!({
            "group": group,
            "member": "neon_1",
            "mode": "live"
        });
        validate_definition(&live).unwrap();
        assert_ne!(computer_id(&live), solo_id);

        let board_about = format_agent_environment_summary(&live, "a", &[]);
        assert!(board_about.starts_with(&solo_about));
        let added = board_about.strip_prefix(&solo_about).unwrap();
        let lines: Vec<&str> = added.strip_prefix('\n').unwrap().lines().collect();
        assert_eq!(lines.len(), 2, "board usage note should be exactly 2 lines");
        assert!(lines[0].contains("neon_1"));
        assert!(lines[0].contains("/usr/local/bin/board"));

        for bad_board in [
            json!(null),
            json!("live"),
            json!({}),
            json!({"group": "a".repeat(64), "member": "neon"}),
            json!({"group": "a".repeat(64), "member": "neon", "mode": "live", "extra": 1}),
            json!({"group": "A".repeat(64), "member": "neon", "mode": "live"}),
            json!({"group": "a".repeat(63), "member": "neon", "mode": "live"}),
            json!({"group": "z".repeat(64), "member": "neon", "mode": "live"}),
            json!({"group": "a".repeat(64), "member": "", "mode": "live"}),
            json!({"group": "a".repeat(64), "member": "1bad", "mode": "live"}),
            json!({"group": "a".repeat(64), "member": "bad-dash", "mode": "live"}),
            json!({"group": "a".repeat(64), "member": "BadUpper", "mode": "live"}),
            json!({"group": "a".repeat(64), "member": "a".repeat(33), "mode": "live"}),
            json!({"group": "a".repeat(64), "member": "neon", "mode": "local"}),
            json!({"group": "a".repeat(64), "member": "neon", "mode": "replay"}),
        ] {
            let mut bad = solo.clone();
            bad["board"] = bad_board.clone();
            assert!(
                validate_definition(&bad).is_err(),
                "expected invalid board binding to fail: {bad_board}"
            );
        }
    }
}
