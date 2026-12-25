//! Pure-Rust mutation test suite for `crates/rules` and `crates/engine`.
//!
//! Verifies that our checkers kill EVERY deliberate bug in `crates/engine/src/runner.rs`
//! (12 mutants), `crates/rules/src/lib.rs` (9 mutants), and `crates/engine/src/engine.rs`
//! (10 mutants) for its exact intended reason — never due to a compile error, empty test filter,
//! stale binary, or unrelated failure.
//!
//! Speed & hygiene:
//! - Only compiles `rules` + `lab-engine` (never `lab-host`, `lab-guest`, or `lab-collect`!).
//! - Pre-seeds a shared scratch `CARGO_TARGET_DIR` once (CoW-cloning existing compiled
//!   dependencies when available) and runs a clean unmutated baseline gate first.
//! - Runs mutants in parallel across a bounded worker pool (`LAB_MUTANTS_JOBS`, default 8).
//! - Purges `lab-engine-*` / `rules-*` fingerprints before every mutant AND asserts Cargo
//!   printed `Compiling lab-engine ` (plus `Compiling rules ` for rules mutants).
//! - Set `LAB_MUTANTS_VERUS=1` to also verify `cargo verus verify -p rules` rejects all 9
//!   `crates/rules/src/lib.rs` mutants with formal verification errors matching the expected
//!   proof obligation (0 errors on baseline).

use std::{
    collections::{BTreeMap, VecDeque},
    env,
    ffi::{OsStr, OsString},
    fs,
    io,
    path::{Path, PathBuf},
    process::Command,
    sync::Mutex,
    thread,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MatchMode {
    PanicLine,
    ReasonLine,
}

#[derive(Clone, Copy, Debug)]
struct Mutant {
    id: &'static str,
    desc: &'static str,
    file: &'static str,
    test_filter: &'static str,
    expected_reason: &'static str,
    real: &'static str,
    wrong: &'static str,
    match_mode: MatchMode,
    verus_target: bool,
    expected_verus_obligations: &'static [&'static str],
}

const RUNNER_MUTANTS: &[Mutant] = &[
    Mutant {
        id: "R1",
        desc: "repeats a request whose outcome is unknown",
        file: "crates/engine/src/runner.rs",
        test_filter: "every_history",
        expected_reason: "asked out of order",
        real: "if asked(a).len() < *n && asked(a).iter().all(|r| *r == RequestState::Finished) {\n                    return Next::Ask(s.run.clone(), a.clone(), asked(a).len() + 1);\n                }",
        wrong: "if asked(a).len() < *n && asked(a).iter().all(|r| *r == RequestState::Finished || *r == RequestState::Unknown) {\n                    return Next::Ask(s.run.clone(), a.clone(), asked(a).len() + 1);\n                }",
        match_mode: MatchMode::PanicLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "R2",
        desc: "asks more of an agent that failed",
        file: "crates/engine/src/runner.rs",
        test_filter: "every_history",
        expected_reason: "asked out of order",
        real: "asked(a).iter().all(|r| *r == RequestState::Finished) {\n                    return Next::Ask",
        wrong: "asked(a).iter().all(|r| *r != RequestState::Running && *r != RequestState::Unknown) {\n                    return Next::Ask",
        match_mode: MatchMode::PanicLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "R3",
        desc: "asks the next request before the last has finished",
        file: "crates/engine/src/runner.rs",
        test_filter: "every_history",
        expected_reason: "asked out of order",
        real: "asked(a).iter().all(|r| *r == RequestState::Finished) {\n                    return Next::Ask",
        wrong: "!asked(a).iter().any(|r| matches!(r, RequestState::Failed(_) | RequestState::Unknown)) {\n                    return Next::Ask",
        match_mode: MatchMode::PanicLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "R4",
        desc: "stops a computer while another of its agents works",
        file: "crates/engine/src/runner.rs",
        test_filter: "every_history",
        expected_reason: "stopped while an agent works",
        real: "if !running {\n                return Next::Stop",
        wrong: "if !running || p.agents.keys().any(|a| asked(a).iter().any(|r| matches!(r, RequestState::Failed(_)))) {\n                return Next::Stop",
        match_mode: MatchMode::PanicLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "R5",
        desc: "never stops a finished computer",
        file: "crates/engine/src/runner.rs",
        test_filter: "every_history",
        expected_reason: "done with one still on",
        real: "if !running {\n                return Next::Stop(s.run.clone());\n            }\n            waiting = true;",
        wrong: "waiting |= running;",
        match_mode: MatchMode::PanicLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "R6",
        desc: "restarts a computer that died",
        file: "crates/engine/src/runner.rs",
        test_filter: "every_history",
        expected_reason: "started again",
        real: "else if p.agents.keys().all(|a| asked(a).is_empty())",
        wrong: "else if p.agents.keys().any(|a| asked(a).is_empty())",
        match_mode: MatchMode::PanicLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "R7",
        desc: "starts again what it could not start",
        file: "crates/engine/src/runner.rs",
        test_filter: "every_history",
        expected_reason: "started again",
        real: "} else if failed.contains(&p.id) {\n        ",
        wrong: "",
        match_mode: MatchMode::PanicLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "R8",
        desc: "creates a computer before the one it inherits from has ended",
        file: "crates/engine/src/runner.rs",
        test_filter: "every_history",
        expected_reason: "hasn't ended",
        real: "p.parent.as_ref().is_none_or(|q| ended.contains(q))",
        wrong: "true",
        match_mode: MatchMode::PanicLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "R9",
        desc: "lets one failure end the whole plan",
        file: "crates/engine/src/runner.rs",
        test_filter: "every_history",
        expected_reason: "it says it is done without",
        real: "        } else {\n            failed.insert(p.id.clone());\n        }",
        wrong: "        } else {\n            return Next::Done;\n        }",
        match_mode: MatchMode::PanicLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "R10",
        desc: "says it is done too early",
        file: "crates/engine/src/runner.rs",
        test_filter: "every_history",
        expected_reason: "done with one still on",
        real: "None if !waiting => Next::Done,",
        wrong: "None => Next::Done,",
        match_mode: MatchMode::PanicLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "R11",
        desc: "waits for what can never be made",
        file: "crates/engine/src/runner.rs",
        test_filter: "every_history",
        expected_reason: "waits for nothing",
        real: "None if !waiting => Next::Done,",
        wrong: "None if !waiting && failed.is_empty() => Next::Done,",
        match_mode: MatchMode::PanicLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "R12",
        desc: "runs one computer at a time",
        file: "crates/engine/src/runner.rs",
        test_filter: "every_history",
        expected_reason: "never two at once",
        real: "Some(step) if !full => step,",
        wrong: "Some(step) if !full && !waiting => step,",
        match_mode: MatchMode::PanicLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
];

const CORE_AND_ENGINE_MUTANTS: &[Mutant] = &[
    Mutant {
        id: "M1",
        desc: "rules::PlanCore::release_active accepts stale attempt",
        file: "crates/rules/src/lib.rs",
        test_filter: "sim::zombie_stale_reply",
        expected_reason: "zombie reply mutated active attempt",
        real: "        match self.states[node] {\n            NodeState::Active { attempt: a } => {\n                if a != attempt {\n                    return false;\n                }\n            }\n            _ => return false,\n        }",
        wrong: "        match self.states[node] {\n            NodeState::Active { attempt: _a } => {\n                if false {\n                    return false;\n                }\n            }\n            _ => return false,\n        }",
        match_mode: MatchMode::ReasonLine,
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied", "assertion failed"],
    },
    Mutant {
        id: "M2",
        desc: "rules::PlanCore::can_admit skips parent Published check",
        file: "crates/rules/src/lib.rs",
        test_filter: "sim::post_effect_crash",
        expected_reason: "child admitted before parent published",
        real: "        if let Some(p) = spec.parent {\n            match self.states[p] {\n                NodeState::Published { .. } => {}\n                _ => return false,\n            }\n        }",
        wrong: "        /* M2: skipped parent Published check */",
        match_mode: MatchMode::ReasonLine,
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
    },
    Mutant {
        id: "M3",
        desc: "rules::PlanCore::pool_fits drops !paused check",
        file: "crates/rules/src/lib.rs",
        test_filter: "sim::claude_429_storm",
        expected_reason: "admitted node while demanded pool paused",
        real: "        if d > 0 && self.paused.get(p) {\n            return false;\n        }",
        wrong: "        /* M3: dropped !paused check */",
        match_mode: MatchMode::ReasonLine,
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
    },
    Mutant {
        id: "M4",
        desc: "rules::PlanCore::release_active leaks vm_ram on release",
        file: "crates/rules/src/lib.rs",
        test_filter: "sim::post_effect_crash",
        expected_reason: "pool conservation mismatch",
        real: "            vm_ram: self.allocated.vm_ram - spec.demands.vm_ram,",
        wrong: "            vm_ram: self.allocated.vm_ram,",
        match_mode: MatchMode::ReasonLine,
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
    },
    Mutant {
        id: "M5",
        desc: "rules::PlanCore::can_admit allows admitting already-Published node",
        file: "crates/rules/src/lib.rs",
        test_filter: "sim::post_effect_crash",
        expected_reason: "published node mutated",
        real: "        match self.states[node] {\n            NodeState::Pending => {}\n            _ => return false,\n        }\n        let spec = self.specs[node];",
        wrong: "        match self.states[node] {\n            NodeState::Pending | NodeState::Published { .. } => {}\n            _ => return false,\n        }\n        let spec = self.specs[node];",
        match_mode: MatchMode::ReasonLine,
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
    },
    Mutant {
        id: "M6",
        desc: "rules::PlanCore::admit fails to increment next_attempt",
        file: "crates/rules/src/lib.rs",
        test_filter: "sim::post_effect_crash",
        expected_reason: "non-monotonic attempt",
        real: "        self.next_attempt = attempt + 1;",
        wrong: "        self.next_attempt = attempt;",
        match_mode: MatchMode::ReasonLine,
        verus_target: true,
        expected_verus_obligations: &["assertion failed", "postcondition not satisfied"],
    },
    Mutant {
        id: "M7",
        desc: "rules::PlanCore::budget_fits ignores budget_spent",
        file: "crates/rules/src/lib.rs",
        test_filter: "sim::budget_cap_enforcement",
        expected_reason: "budget_spent + budget_reserved > budget_cap",
        real: "        match checked_add_u64(self.budget_spent, self.budget_reserved) {",
        wrong: "        match checked_add_u64(0, self.budget_reserved) {",
        match_mode: MatchMode::ReasonLine,
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
    },
    Mutant {
        id: "M8",
        desc: "engine::Engine::reconcile_on_startup skips completed_artifacts promotion",
        file: "crates/engine/src/engine.rs",
        test_filter: "sim::post_effect_crash",
        expected_reason: "double execution after post-effect crash",
        real: "            if let Some(art) = snap.completed_artifacts.get(&(node, attempt)) {",
        wrong: "            if let Some(art) = Option::<&ExitManifestDigest>::None {",
        match_mode: MatchMode::ReasonLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "M9",
        desc: "engine::Engine::on_completion bypasses worker_epoch fence",
        file: "crates/engine/src/engine.rs",
        test_filter: "sim::worker_epoch_fence",
        expected_reason: "stale worker_epoch reply accepted",
        real: "        if self.plan.uses_mac_worker[node] {\n            let current_epoch = self.worker_epoch(&self.config.mac_worker_id);\n            if worker_epoch != current_epoch\n                || self\n                    .active_meta\n                    .get(&node)\n                    .is_some_and(|m| m.worker_epoch != worker_epoch)\n            {\n                self.record_stale_reply(node, attempt, worker_epoch, \"stale_worker_epoch\", now_ms);\n                return Ok(false);\n            }\n        }\n        if self.core.state(node) != (NodeState::Active { attempt })\n            || !self\n                .active_meta\n                .get(&node)\n                .is_some_and(|m| m.attempt == attempt)\n        {\n            self.record_stale_reply(node, attempt, worker_epoch, \"stale_attempt\", now_ms);\n            return Ok(false);\n        }\n        if self\n            .pending_releases\n            .get(&(node, attempt))\n            .is_some_and(|pr| !pr.stop_after_release)\n        {\n            self.record_stale_reply(\n                node,\n                attempt,\n                worker_epoch,\n                \"attempt_pending_release\",\n                now_ms,\n            );\n            return Ok(false);\n        }\n\n        self.publish_verified_artifact(",
        wrong: "        if false && self.plan.uses_mac_worker[node] {\n            let current_epoch = self.worker_epoch(&self.config.mac_worker_id);\n            if worker_epoch != current_epoch\n                || self\n                    .active_meta\n                    .get(&node)\n                    .is_some_and(|m| m.worker_epoch != worker_epoch)\n            {\n                self.record_stale_reply(node, attempt, worker_epoch, \"stale_worker_epoch\", now_ms);\n                return Ok(false);\n            }\n        }\n        if self.core.state(node) != (NodeState::Active { attempt })\n            || !self\n                .active_meta\n                .get(&node)\n                .is_some_and(|m| m.attempt == attempt)\n        {\n            self.record_stale_reply(node, attempt, worker_epoch, \"stale_attempt\", now_ms);\n            return Ok(false);\n        }\n        if self\n            .pending_releases\n            .get(&(node, attempt))\n            .is_some_and(|pr| !pr.stop_after_release)\n        {\n            self.record_stale_reply(\n                node,\n                attempt,\n                worker_epoch,\n                \"attempt_pending_release\",\n                now_ms,\n            );\n            return Ok(false);\n        }\n\n        self.publish_verified_artifact(",
        match_mode: MatchMode::ReasonLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "M10a",
        desc: "engine::Engine::check_disk_floor skips pausing Pool::VmRam below disk_floor_bytes",
        file: "crates/engine/src/engine.rs",
        test_filter: "sim::enospc_floor",
        expected_reason: "admitted below disk floor",
        real: "        if !self.disk_low && free < self.config.disk_floor_bytes {",
        wrong: "        if false && !self.disk_low && free < self.config.disk_floor_bytes {",
        match_mode: MatchMode::ReasonLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "M10b",
        desc: "engine::Engine::admit_and_launch mutates core.admit before wal.append",
        file: "crates/engine/src/engine.rs",
        test_filter: "sim::enospc_floor",
        expected_reason: "Core diverged from WAL",
        real: "            self.wal.append(&admit_ev)?;\n            let got = self.core.admit(node);",
        wrong: "            let got = self.core.admit(node);\n            self.wal.append(&admit_ev)?;",
        match_mode: MatchMode::ReasonLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "M11",
        desc: "rules::PlanCore::release_active drops budget_spent increment",
        file: "crates/rules/src/lib.rs",
        test_filter: "sim::budget_cap_enforcement",
        expected_reason: "budget_spent mismatch",
        real: "        self.budget_spent = saturating_add_u64(self.budget_spent, spent_cost_micros);",
        wrong: "        self.budget_spent = self.budget_spent;",
        match_mode: MatchMode::ReasonLine,
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
    },
    Mutant {
        id: "M12",
        desc: "engine::Engine::flush_unbound_runs mutates meta.run_name before wal.append(BindRun)",
        file: "crates/engine/src/engine.rs",
        test_filter: "sim::bind_run_storage_full",
        expected_reason: "Core diverged from WAL",
        real: "            self.wal.append(&WalEvent::BindRun {\n                node,\n                attempt,\n                run_name: run_name.clone(),\n                ts_ms: now_ms,\n            })?;\n            if let Some(meta) = self.active_meta.get_mut(&node) {\n                meta.run_name = Some(run_name.clone());\n                meta.last_heartbeat_ms = meta.last_heartbeat_ms.max(now_ms);\n            }\n",
        wrong: "            if let Some(meta) = self.active_meta.get_mut(&node) {\n                meta.run_name = Some(run_name.clone());\n                meta.last_heartbeat_ms = meta.last_heartbeat_ms.max(now_ms);\n            }\n            self.wal.append(&WalEvent::BindRun {\n                node,\n                attempt,\n                run_name: run_name.clone(),\n                ts_ms: now_ms,\n            })?;\n",
        match_mode: MatchMode::ReasonLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "M13",
        desc: "engine::Engine::tick skips cascade_failed_parents",
        file: "crates/engine/src/engine.rs",
        test_filter: "sim::mid_cascade_storage_full",
        expected_reason: "with failed ancestor is Pending instead of Failed",
        real: "        // 4. Resume any parent-failure cascade interrupted by a transient WAL failure.\n        report.cascaded_failed += self.cascade_failed_parents(now_ms)?;",
        wrong: "        // 4. M13: skipped cascade_failed_parents in tick",
        match_mode: MatchMode::ReasonLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "M14",
        desc: "engine::Engine::tick skips sweep_stale_mac_epochs",
        file: "crates/engine/src/engine.rs",
        test_filter: "sim::partial_reconnect_storage_full",
        expected_reason: "stale-epoch Mac attempt not swept",
        real: "        // 5. Sweep any stale-epoch Mac attempts left active by a partial on_worker_reconnect.\n        report.cascaded_failed += self.sweep_stale_mac_epochs(now_ms)?;",
        wrong: "        // 5. M14: skipped sweep_stale_mac_epochs in tick",
        match_mode: MatchMode::ReasonLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "M15",
        desc: "rules::PlanCore::set_pool_paused clobbers Pool::Claude when changing another pool",
        file: "crates/rules/src/lib.rs",
        test_filter: "sim::claude_429_storm",
        expected_reason: "pool pause isolation mismatch",
        real: "        self.paused.set(pool, paused);",
        wrong: "        match pool {\n            Pool::Claude => self.paused.set(pool, paused),\n            _ => {\n                self.paused.set(pool, paused);\n                self.paused.claude = false;\n            }\n        }",
        match_mode: MatchMode::ReasonLine,
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
    },
    Mutant {
        id: "M16",
        desc: "engine::Engine::take_launched forgets that a computer came up",
        file: "crates/engine/src/engine.rs",
        test_filter: "sim::chaos_all_7",
        expected_reason: "admitted but never launched",
        real: "self.unbound_runs.insert(key, run_name);\n                    continue;",
        wrong: "let _ = run_name;\n                    continue;",
        match_mode: MatchMode::ReasonLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "M17",
        desc: "engine::Engine::stop_probe_and_release gives up an attempt that is still being launched",
        file: "crates/engine/src/engine.rs",
        test_filter: "sim::an_attempt_being_launched",
        expected_reason: "gave up an attempt being launched",
        real: "if self.launching.contains(&(node, attempt)) {\n                continue;",
        wrong: "if false && self.launching.contains(&(node, attempt)) {\n                continue;",
        match_mode: MatchMode::ReasonLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "M18",
        desc: "engine::Engine::admit_and_launch asks a full host for every node",
        file: "crates/engine/src/engine.rs",
        test_filter: "sim::a_full_host_is_asked",
        expected_reason: "and is still asking",
        real: "if now_ms < full.ask_again_at_ms || full.asking.is_some() {\n            return None;",
        wrong: "if now_ms < full.ask_again_at_ms {\n            return None;",
        match_mode: MatchMode::PanicLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "M19",
        desc: "engine::Engine::admit_and_launch launches more at once than launch_width",
        file: "crates/engine/src/engine.rs",
        test_filter: "sim::launches_overlap",
        expected_reason: "lost track of a launch",
        real: "if self.launching.len() >= self.config.launch_width {",
        wrong: "if self.launching.len() > self.config.launch_width {",
        match_mode: MatchMode::ReasonLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "M20",
        desc: "engine::Engine::take_launched lets a large node without room hide a smaller one",
        file: "crates/engine/src/engine.rs",
        test_filter: "sim::a_large_node_without_room",
        expected_reason: "the smaller one is asked for too",
        real: "self.no_room.take().filter(|_| !asked_again);",
        wrong: "self.no_room.take();",
        match_mode: MatchMode::PanicLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "M21",
        desc: "engine::Engine::reconcile_on_startup charges a retry for a launch that a crash cut off",
        file: "crates/engine/src/engine.rs",
        test_filter: "sim::launches_cut_off_by_crashes",
        expected_reason: "it can be launched again",
        real: "reason != NO_ROOM && reason != LAUNCH_CUT_OFF",
        wrong: "reason != NO_ROOM",
        match_mode: MatchMode::PanicLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "M22",
        desc: "engine::Engine::admit_and_launch always lets the first node in the plan ask a full host",
        file: "crates/engine/src/engine.rs",
        test_filter: "sim::a_node_that_never_has_room",
        expected_reason: "the other one gets its turn",
        real: "next_to_ask: if asked_again { node + 1 } else { turn },",
        wrong: "next_to_ask: turn,",
        match_mode: MatchMode::PanicLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
];

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> io::Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = env::temp_dir().join(format!(
            "lab-mutants-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct RestoreFileGuard {
    path: PathBuf,
    original: Vec<u8>,
}

impl RestoreFileGuard {
    fn new(path: PathBuf, original: Vec<u8>) -> Self {
        Self { path, original }
    }
}

impl Drop for RestoreFileGuard {
    fn drop(&mut self) {
        let _ = fs::write(&self.path, &self.original);
    }
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        if name == "target" {
            continue;
        }
        let from = entry.path();
        let to = dst.join(name);
        let meta = fs::symlink_metadata(&from)?;
        if meta.file_type().is_symlink() {
            let link_target = fs::read_link(&from)?;
            #[cfg(unix)]
            std::os::unix::fs::symlink(&link_target, &to)?;
        } else if meta.is_dir() {
            copy_dir_recursive(&from, &to)?;
        } else if meta.is_file() {
            fs::copy(&from, &to)?;
        }
    }
    Ok(())
}

/// Fast CoW clone of a directory (APFS `cp -cR` on macOS, `--reflink=auto` on Linux,
/// falling back cleanly to pure-Rust recursive copy across filesystems).
fn clone_dir_fast(src: &Path, dst: &Path) -> io::Result<()> {
    if dst.exists() {
        fs::remove_dir_all(dst)?;
    }
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    #[cfg(target_os = "macos")]
    {
        if Command::new("/bin/cp")
            .args(["-cR"])
            .arg(src)
            .arg(dst)
            .status()
            .is_ok_and(|s| s.success())
        {
            return Ok(());
        }
        let _ = fs::remove_dir_all(dst);
    }
    #[cfg(target_os = "linux")]
    {
        if Command::new("cp")
            .args(["-a", "--reflink=auto"])
            .arg(src)
            .arg(dst)
            .status()
            .is_ok_and(|s| s.success())
        {
            return Ok(());
        }
        let _ = fs::remove_dir_all(dst);
    }
    copy_dir_recursive(src, dst)
}

fn copy_workspace_sources(workspace_root: &Path, dst: &Path) -> io::Result<()> {
    fs::create_dir_all(dst)?;
    for name in ["Cargo.toml", "Cargo.lock"] {
        let src = workspace_root.join(name);
        if src.is_file() {
            fs::copy(&src, dst.join(name))?;
        }
    }
    copy_dir_recursive(&workspace_root.join("crates"), &dst.join("crates"))
}

/// Fingerprints removed before every build, so cargo must recompile (or re-verify) these crates.
const MUTATED_CRATES: &[&str] = &["lab-engine-", "rules-"];

fn purge_pkg_fingerprints(target_dir: &Path, profile: &str, prefixes: &[&str]) {
    let fp_dir = target_dir.join(profile).join(".fingerprint");
    let Ok(entries) = fs::read_dir(&fp_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if prefixes.iter().any(|p| s.starts_with(p)) {
            let path = entry.path();
            let _ = if path.is_dir() {
                fs::remove_dir_all(&path)
            } else {
                fs::remove_file(&path)
            };
        }
    }
}

/// True for files in a `deps` directory that were built from this workspace's own crates.
fn is_workspace_artifact(file_name: &OsStr) -> bool {
    let name = file_name.to_string_lossy();
    let name = name.strip_prefix("lib").unwrap_or(&name);
    ["lab_", "rules-", "mutants-"].iter().any(|p| name.starts_with(p))
}

/// Gives a worker its own target directory. Compiled dependencies are hard links to the seed's: cargo
/// only reads them once built, and macOS scans every new copy of a library before its first use, one
/// at a time. Workspace crates are left out, because their file names depend on the worker's path.
fn link_target_from_seed(seed_target: &Path, dst: &Path, profile: &str) -> io::Result<()> {
    let (from, to) = (seed_target.join(profile), dst.join(profile));
    fs::create_dir_all(to.join("deps"))?;
    for entry in fs::read_dir(from.join("deps"))? {
        let entry = entry?;
        if is_workspace_artifact(&entry.file_name()) {
            continue;
        }
        let link = to.join("deps").join(entry.file_name());
        if entry.file_type()?.is_dir() {
            clone_dir_fast(&entry.path(), &link)?; // directories can't be hard-linked
        } else {
            fs::hard_link(entry.path(), &link)?;
        }
    }
    for sub in ["build", ".fingerprint"] {
        clone_dir_fast(&from.join(sub), &to.join(sub))?;
    }
    let rustc_info = seed_target.join(".rustc_info.json");
    if rustc_info.is_file() {
        fs::copy(&rustc_info, dst.join(".rustc_info.json"))?;
    }
    Ok(())
}

fn remove_cargo_locks(target_dir: &Path) {
    for profile in ["release", "debug"] {
        let dir = target_dir.join(profile);
        for lock in [".cargo-lock", ".cargo-build-lock", ".cargo-artifact-lock"] {
            let _ = fs::remove_file(dir.join(lock));
        }
    }
    for lock in [".cargo-lock", ".cargo-build-lock", ".cargo-artifact-lock"] {
        let _ = fs::remove_file(target_dir.join(lock));
    }
}

/// Clones the parent target directory's compiled dependencies for `profile`, so only workspace
/// crates are built (or verified) in the scratch directory. Does nothing if there are none.
fn seed_deps_from_parent(workspace_root: &Path, seed_target: &Path, profile: &str) {
    let parent_target = env::var_os("CARGO_TARGET_DIR")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_root.join("target"));
    let parent_profile = parent_target.join(profile);
    if !parent_profile.join("deps").is_dir() {
        return;
    }
    let dst_profile = seed_target.join(profile);
    if fs::create_dir_all(&dst_profile).is_err() {
        return;
    }
    for sub in ["deps", "build", ".fingerprint"] {
        let src = parent_profile.join(sub);
        if src.is_dir() && clone_dir_fast(&src, &dst_profile.join(sub)).is_err() {
            let _ = fs::remove_dir_all(seed_target);
            return;
        }
    }
    if parent_target.join(".rustc_info.json").is_file() {
        let _ = fs::copy(
            parent_target.join(".rustc_info.json"),
            seed_target.join(".rustc_info.json"),
        );
    }
    purge_pkg_fingerprints(seed_target, profile, &["lab-", "rules-"]);
    remove_cargo_locks(seed_target);
}

fn resolve_verus_path_env() -> Option<OsString> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let check_candidate = |p: PathBuf, dirs: &mut Vec<PathBuf>| -> bool {
        if !p.is_file() {
            return false;
        }
        if let Some(parent) = p.parent() {
            dirs.push(parent.to_path_buf());
        }
        if let Ok(canon) = fs::canonicalize(&p) {
            if let Some(parent) = canon.parent() {
                if !dirs.iter().any(|d| d == parent) {
                    dirs.push(parent.to_path_buf());
                }
            }
        }
        true
    };

    let mut found = false;
    if let Some(explicit) = env::var_os("LAB_VERUS_BIN").filter(|s| !s.is_empty()) {
        found = check_candidate(PathBuf::from(explicit), &mut dirs);
    }
    if !found {
        if let Some(path_os) = env::var_os("PATH") {
            for dir in env::split_paths(&path_os) {
                if check_candidate(dir.join("cargo-verus"), &mut dirs) {
                    found = true;
                    break;
                }
            }
        }
    }
    if !found {
        if let Some(home) = env::var_os("HOME") {
            found = check_candidate(
                PathBuf::from(home).join(".local/bin/cargo-verus"),
                &mut dirs,
            );
        }
    }
    if !found {
        return None;
    }

    if let Some(existing) = env::var_os("PATH") {
        dirs.extend(env::split_paths(&existing));
    }
    env::join_paths(dirs).ok()
}

fn has_rust_error_code(out: &str) -> bool {
    out.lines().any(|line| {
        let Some(rest) = line.strip_prefix("error[E") else {
            return false;
        };
        let digits = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
        digits > 0 && rest[digits..].starts_with("]:")
    })
}

fn has_compile_error(out: &str) -> bool {
    out.contains("could not compile") || has_rust_error_code(out)
}

/// Error count for `rules`, which Verus verifies last: a cold run also reports `vstd` before it.
fn parse_verus_errors(out: &str) -> Option<u64> {
    for line in out.lines().rev() {
        if !line.contains("verification results::") {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        for pair in tokens.windows(2) {
            let word = pair[1].trim_end_matches(|c: char| !c.is_ascii_alphabetic());
            if word == "error" || word == "errors" {
                if let Ok(n) = pair[0].trim_end_matches(',').parse::<u64>() {
                    return Some(n);
                }
            }
        }
    }
    None
}

fn extract_panic_messages(out: &str) -> Vec<&str> {
    let lines: Vec<&str> = out.lines().collect();
    let mut msgs = Vec::new();
    for i in 0..lines.len() {
        let line = lines[i];
        if let Some(idx) = line.find("panicked at ") {
            let after = &line[idx + "panicked at ".len()..];
            if line.trim_end().ends_with(':') {
                if let Some(&next) = lines.get(i + 1) {
                    msgs.push(next.trim());
                }
            } else if let Some((_, inline_msg)) = after.split_once(": ") {
                if !inline_msg.trim().is_empty() {
                    msgs.push(inline_msg.trim());
                }
            }
        }
    }
    msgs
}

fn extract_reason_lines(out: &str) -> Vec<&str> {
    out.lines()
        .filter_map(|line| line.strip_prefix("reason:").map(str::trim))
        .collect()
}

fn tail_snippet(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    let count = trimmed.chars().count();
    if count <= max_chars {
        return trimmed.to_owned();
    }
    trimmed.chars().skip(count - max_chars).collect()
}

fn mutant_jobs(count: usize) -> usize {
    let default_jobs = thread::available_parallelism()
        .map_or(4, |n| n.get().min(8));
    env::var("LAB_MUTANTS_JOBS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default_jobs)
        .clamp(1, count.max(1))
}

fn sim_seeds() -> String {
    env::var("LAB_SIM_SEEDS")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "50".to_owned())
}

/// Mutants are built once and run briefly, so optimizing them costs more than it saves. This leaves
/// the release profile's overflow and debug assertion settings alone, and its compiled dependencies
/// reusable. `cargo test --release` itself covers the optimized build.
const UNOPTIMIZED_WORKSPACE_CRATES: [&str; 6] = [
    "--config",
    "profile.release.package.lab-engine.opt-level=0",
    "--config",
    "profile.release.package.lab-primitives.opt-level=0",
    "--config",
    "profile.release.package.rules.opt-level=0",
];

fn run_cargo_test(
    work_dir: &Path,
    target_dir: &Path,
    filter: &str,
    seeds: &str,
) -> io::Result<(bool, String)> {
    let out = Command::new("cargo")
        .args(["test", "--offline", "--release", "-p", "lab-engine", "--lib", filter])
        .args(UNOPTIMIZED_WORKSPACE_CRATES)
        .current_dir(work_dir)
        .env_remove("RUSTFLAGS")
        .env("CARGO_TARGET_DIR", target_dir)
        .env("LAB_SIM_SEEDS", seeds)
        .output()?;
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    Ok((out.status.success(), combined))
}

fn run_verus_verify(
    work_dir: &Path,
    verus_target: &Path,
    verus_path: &OsString,
) -> io::Result<(bool, String)> {
    let out = Command::new("cargo")
        .args(["verus", "verify", "--offline", "-p", "rules"])
        .current_dir(work_dir)
        .env_remove("RUSTFLAGS")
        .env("CARGO_TARGET_DIR", verus_target)
        .env("PATH", verus_path)
        .output()?;
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    Ok((out.status.success(), combined))
}

struct MutantOutcome {
    id: &'static str,
    desc: &'static str,
    status: String,
    detail: String,
    elapsed_secs: f64,
    killed: bool,
}

/// Runs every mutant on one worker pool. Each `baselines` filter must first pass on unmutated code.
fn run_suite(baselines: &[&str], mutants: &[Mutant], check_verus: bool) {
    let t_suite = Instant::now();
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("crates/engine must live inside workspace/crates/engine")
        .to_path_buf();
    let seeds = sim_seeds();

    let verus_path = if check_verus {
        Some(resolve_verus_path_env().expect(
            "LAB_MUTANTS_VERUS=1 was set, but cargo-verus was not found in LAB_VERUS_BIN, PATH, or ~/.local/bin/cargo-verus",
        ))
    } else {
        None
    };

    let mut originals: BTreeMap<&'static str, String> = BTreeMap::new();
    for m in mutants {
        let src = originals.entry(m.file).or_insert_with(|| {
            fs::read_to_string(workspace_root.join(m.file))
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", m.file))
        });
        let count = src.matches(m.real).count();
        assert_eq!(
            count, 1,
            "mutant {} ({}) target snippet in {} matched {} times (expected 1)",
            m.id, m.desc, m.file, count
        );
    }

    let root = TempDirGuard::new("suite").expect("failed to create scratch root");
    let seed_sys = root.path().join("seed/system");
    let seed_target = root.path().join("seed/target");
    let seed_verus_target = root.path().join("seed/verus-target");

    copy_workspace_sources(&workspace_root, &seed_sys).expect("failed to copy workspace sources");
    seed_deps_from_parent(&workspace_root, &seed_target, "release");
    if verus_path.is_some() {
        seed_deps_from_parent(&workspace_root, &seed_verus_target, "debug");
    }

    // 1. Clean unmutated baseline gate. Tests and Verus use separate target directories.
    let t_base = Instant::now();
    thread::scope(|scope| {
        if let Some(ref vp) = verus_path {
            let (seed_sys, seed_verus_target) = (&seed_sys, &seed_verus_target);
            scope.spawn(move || {
                let (v_ok, v_out) = run_verus_verify(seed_sys, seed_verus_target, vp)
                    .expect("failed to run baseline cargo verus verify");
                assert!(
                    v_ok
                        && v_out.contains("Checking rules ")
                        && parse_verus_errors(&v_out) == Some(0),
                    "baseline Verus verification did not pass with 0 errors:\n{}",
                    tail_snippet(&v_out, 1200)
                );
            });
        }
        for (i, filter) in baselines.iter().enumerate() {
            let (base_ok, base_out) = run_cargo_test(&seed_sys, &seed_target, filter, &seeds)
                .expect("failed to run baseline cargo test");
            assert!(
                base_ok,
                "baseline unmutated test '{filter}' failed:\n{}",
                tail_snippet(&base_out, 1200)
            );
            assert!(
                !base_out.contains("running 0 tests"),
                "baseline filter '{filter}' matched 0 tests"
            );
            assert!(
                i > 0 || base_out.contains("Compiling lab-engine "),
                "baseline did not compile lab-engine cleanly"
            );
        }
    });
    eprintln!(
        "baseline ok{} ({:.1}s)",
        if verus_path.is_some() {
            " + verus(0 errors)"
        } else {
            ""
        },
        t_base.elapsed().as_secs_f64()
    );

    // 2. Parallel mutant execution over a bounded worker pool.
    let workers = mutant_jobs(mutants.len());
    // Mutants of `rules` rebuild more and are also verified, so they go first.
    let mut order: Vec<(usize, &Mutant)> = mutants.iter().enumerate().collect();
    order.sort_by_key(|(_, m)| !m.file.starts_with("crates/rules/"));
    let queue: Mutex<VecDeque<(usize, &Mutant)>> = Mutex::new(order.into());
    let outcomes: Mutex<Vec<(usize, MutantOutcome)>> =
        Mutex::new(Vec::with_capacity(mutants.len()));

    let clone_turn = Mutex::new(());
    thread::scope(|scope| {
        for worker_id in 0..workers {
            let queue = &queue;
            let clone_turn = &clone_turn;
            let outcomes = &outcomes;
            let originals = &originals;
            let seed_sys = &seed_sys;
            let seed_target = &seed_target;
            let seed_verus_target = &seed_verus_target;
            let workers_root = root.path().join("workers");
            let seeds = &seeds;
            let verus_path = &verus_path;

            scope.spawn(move || {
                let w_dir = workers_root.join(format!("w{worker_id}"));
                let w_sys = w_dir.join("system");
                let w_target = w_dir.join("target");
                let w_verus_target = w_dir.join("verus-target");

                // One at a time: APFS clones of the same files contend badly in the kernel.
                let cloning = clone_turn.lock().unwrap();
                copy_dir_recursive(seed_sys, &w_sys)
                    .expect("worker failed to copy seed sources");
                link_target_from_seed(seed_target, &w_target, "release")
                    .expect("worker failed to link seed target");
                remove_cargo_locks(&w_target);
                if verus_path.is_some() {
                    link_target_from_seed(seed_verus_target, &w_verus_target, "debug")
                        .expect("worker failed to link seed verus target");
                    remove_cargo_locks(&w_verus_target);
                }
                drop(cloning);

                loop {
                    let next = queue.lock().unwrap().pop_front();
                    let Some((idx, m)) = next else { break };
                    let t0 = Instant::now();
                    let target_file = w_sys.join(m.file);
                    let orig = &originals[m.file];
                    let _restore =
                        RestoreFileGuard::new(target_file.clone(), orig.as_bytes().to_vec());

                    let mutated = orig.replacen(m.real, m.wrong, 1);
                    assert_ne!(mutated, *orig, "mutant {} produced unchanged source", m.id);
                    fs::write(&target_file, mutated.as_bytes())
                        .expect("worker failed to write mutated file");

                    purge_pkg_fingerprints(&w_target, "release", MUTATED_CRATES);

                    let outcome = match run_cargo_test(&w_sys, &w_target, m.test_filter, seeds) {
                        Err(e) => MutantOutcome {
                            id: m.id,
                            desc: m.desc,
                            status: "EXEC ERROR".to_owned(),
                            detail: e.to_string(),
                            elapsed_secs: t0.elapsed().as_secs_f64(),
                            killed: false,
                        },
                        Ok((passed, out)) => {
                            let recompiled_rules = !m.file.starts_with("crates/rules/")
                                || out.contains("Compiling rules ");
                            if has_compile_error(&out) {
                                MutantOutcome {
                                    id: m.id,
                                    desc: m.desc,
                                    status: "COMPILE ERROR".to_owned(),
                                    detail: tail_snippet(&out, 400),
                                    elapsed_secs: t0.elapsed().as_secs_f64(),
                                    killed: false,
                                }
                            } else if !out.contains("Compiling lab-engine ") || !recompiled_rules {
                                MutantOutcome {
                                    id: m.id,
                                    desc: m.desc,
                                    status: "STALE BINARY".to_owned(),
                                    detail: "cargo did not recompile target crate(s)".to_owned(),
                                    elapsed_secs: t0.elapsed().as_secs_f64(),
                                    killed: false,
                                }
                            } else if out.contains("running 0 tests") {
                                MutantOutcome {
                                    id: m.id,
                                    desc: m.desc,
                                    status: "EMPTY FILTER".to_owned(),
                                    detail: format!("filter '{}' matched 0 tests", m.test_filter),
                                    elapsed_secs: t0.elapsed().as_secs_f64(),
                                    killed: false,
                                }
                            } else if passed {
                                MutantOutcome {
                                    id: m.id,
                                    desc: m.desc,
                                    status: "ACCEPTED".to_owned(),
                                    detail: format!("test '{}' unexpectedly passed!", m.test_filter),
                                    elapsed_secs: t0.elapsed().as_secs_f64(),
                                    killed: false,
                                }
                            } else {
                                let msgs = match m.match_mode {
                                    MatchMode::PanicLine => extract_panic_messages(&out),
                                    MatchMode::ReasonLine => extract_reason_lines(&out),
                                };
                                let matched = msgs
                                    .iter()
                                    .copied()
                                    .find(|msg| msg.contains(m.expected_reason));
                                match matched {
                                    None => {
                                        let got = msgs
                                            .first()
                                            .map(|s| (*s).to_owned())
                                            .unwrap_or_else(|| tail_snippet(&out, 350));
                                        MutantOutcome {
                                            id: m.id,
                                            desc: m.desc,
                                            status: "WRONG REASON".to_owned(),
                                            detail: format!(
                                                "expected '{}' in {}, got: {}",
                                                m.expected_reason, m.test_filter, got
                                            ),
                                            elapsed_secs: t0.elapsed().as_secs_f64(),
                                            killed: false,
                                        }
                                    }
                                    Some(matched_msg) => {
                                        let mut verus_note = "";
                                        let mut verus_fail: Option<(String, String)> = None;
                                        if m.verus_target {
                                            if let Some(ref vp) = verus_path {
                                                purge_pkg_fingerprints(&w_verus_target, "debug", MUTATED_CRATES);
                                                match run_verus_verify(&w_sys, &w_verus_target, vp)
                                                {
                                                    Err(e) => {
                                                        verus_fail = Some((
                                                            "VERUS EXEC ERROR".to_owned(),
                                                            e.to_string(),
                                                        ));
                                                    }
                                                    Ok((v_ok, v_out)) => {
                                                        if !v_out.contains("Checking rules ") {
                                                            verus_fail = Some((
                                                                "VERUS STALE".to_owned(),
                                                                "cargo verus did not re-verify rules".to_owned(),
                                                            ));
                                                        } else if v_ok {
                                                            verus_fail = Some((
                                                                "VERUS ACCEPTED".to_owned(),
                                                                "Verus unexpectedly verified mutated rules!".to_owned(),
                                                            ));
                                                        } else if has_rust_error_code(&v_out)
                                                            || v_out.contains("expected `")
                                                        {
                                                            verus_fail = Some((
                                                                "VERUS SYNTAX/TYPE ERROR".to_owned(),
                                                                tail_snippet(&v_out, 350),
                                                            ));
                                                        } else if !parse_verus_errors(&v_out)
                                                            .is_some_and(|n| n >= 1)
                                                        {
                                                            verus_fail = Some((
                                                                "VERUS WRONG REASON".to_owned(),
                                                                tail_snippet(&v_out, 350),
                                                            ));
                                                        } else if !v_out.contains("src/lib.rs")
                                                            || (!m.expected_verus_obligations.is_empty()
                                                                && !m
                                                                    .expected_verus_obligations
                                                                    .iter()
                                                                    .any(|ob| v_out.contains(ob)))
                                                        {
                                                            verus_fail = Some((
                                                                "VERUS OBLIGATION MISMATCH".to_owned(),
                                                                format!(
                                                                    "expected one of {:?} in src/lib.rs, got:\n{}",
                                                                    m.expected_verus_obligations,
                                                                    tail_snippet(&v_out, 350)
                                                                ),
                                                            ));
                                                        } else {
                                                            verus_note = " + verus";
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        if let Some((status, detail)) = verus_fail {
                                            MutantOutcome {
                                                id: m.id,
                                                desc: m.desc,
                                                status,
                                                detail,
                                                elapsed_secs: t0.elapsed().as_secs_f64(),
                                                killed: false,
                                            }
                                        } else {
                                            MutantOutcome {
                                                id: m.id,
                                                desc: m.desc,
                                                status: format!("rejected{verus_note}"),
                                                detail: matched_msg.to_owned(),
                                                elapsed_secs: t0.elapsed().as_secs_f64(),
                                                killed: true,
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    };
                    outcomes.lock().unwrap().push((idx, outcome));
                }
            });
        }
    });

    let mut results = outcomes.into_inner().unwrap();
    results.sort_by_key(|(idx, _)| *idx);

    let mut failures = Vec::new();
    for (_, r) in &results {
        eprintln!(
            "{:<18} {:<4} ({:4.1}s)  {}",
            r.status, r.id, r.elapsed_secs, r.desc
        );
        if !r.killed {
            eprintln!("    detail: {}", r.detail);
            failures.push(format!("{} [{}]: {} ({})", r.id, r.status, r.desc, r.detail));
        }
    }
    eprintln!(
        "{}/{} mutants rejected for intended reason in {:.1}s",
        results.len() - failures.len(),
        mutants.len(),
        t_suite.elapsed().as_secs_f64()
    );

    assert!(
        failures.is_empty(),
        "{} mutant(s) survived or failed for the wrong reason:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn all_mutants_killed() {
    let check_verus = env::var("LAB_MUTANTS_VERUS").as_deref() == Ok("1");
    let mutants = [RUNNER_MUTANTS, CORE_AND_ENGINE_MUTANTS].concat();
    run_suite(&["every_history", "sim::"], &mutants, check_verus);
}
