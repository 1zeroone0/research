//! Plants deliberate bugs and requires each to be rejected for its exact intended reason: an assertion
//! or proof obligation that names what broke, never a compile error, a timeout, an empty test filter, a
//! stale binary or an unrelated failure.
//!
//! The report keeps three kinds apart. Most bugs are planted in code that production runs. Some are in
//! parts of `Engine` that `lab-host` never puts to use (`UNUSED_BY_HOST`). `R1`-`R12` are planted in
//! `runner.rs`, a reference model that production does not call: they show that the check of the model
//! is sound, and `lockstep.rs` then holds the live `Engine` to that model.
//!
//! Every run also checks itself: a change that breaks nothing must be `ACCEPTED`, a wrong expected
//! reason `WRONG REASON`, and code that doesn't build `COMPILE ERROR`.
//!
//! - Only the crate with the bug, and the one whose tests must catch it, are rebuilt for each mutant,
//!   and cargo's output must say that they were. Mutants whose tests are in the same file share one
//!   build, each as its own copy of that module.
//! - Mutants run in parallel, each worker (`LAB_MUTANTS_JOBS`, default 8) with its own copy of the
//!   sources and of the compiled dependencies. The unmutated code must pass first.
//! - `LAB_MUTANTS_VERUS=1` also requires Verus to refuse each mutant of `crates/rules/src` with the
//!   expected proof obligation.
//! - `LAB_MUTANTS_ONLY=E1,J2` runs only those.

use lab_primitives::io::wait_process_group_timeout;
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    env,
    ffi::{OsStr, OsString},
    fs,
    io,
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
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

/// The file that production does not call.
const REFERENCE_MODEL: &str = "crates/engine/src/runner.rs";

/// Mutants that change nothing `lab-host` does today, as run_plan.rs never lets happen what they need:
/// - `M1`: a reply for an attempt that has ended. Only active attempts are settled.
/// - `M10b`, `M12`, `M13`, `W4`: going on after a failed WAL append. `lab-host` exits, and what was in
///   memory is lost.
const UNUSED_BY_HOST: &[&str] = &["M1", "M10b", "M12", "M13", "W4"];

/// The parts of the report.
const PARTS: [&str; 3] = [
    "code that production runs",
    "Engine code that lab-host never puts to use",
    "the reference model runner.rs, which production does not call",
];

impl Mutant {
    fn planted_in(&self, original: &str) -> String {
        let mutated = original.replacen(self.real, self.wrong, 1);
        assert_ne!(mutated, original, "mutant {} changes nothing", self.id);
        mutated
    }

    /// Its part of the report, in `PARTS`.
    fn part(&self) -> usize {
        match self.id {
            _ if self.file == REFERENCE_MODEL => 2,
            id if UNUSED_BY_HOST.contains(&id) => 1,
            _ => 0,
        }
    }

    /// The package the bug is in.
    fn package(&self) -> &'static str {
        let package = |dir: &str| self.file.strip_prefix(dir).is_some();
        match () {
            _ if package("crates/rules/") => "rules",
            _ if package("crates/primitives/") => "lab-primitives",
            _ if package("crates/engine/") => "lab-engine",
            _ if package("crates/host/") => "lab-host",
            _ if package("crates/guest/") => "lab-guest",
            _ if package("crates/collector/") => "lab-collect",
            _ => panic!("{}: no package for {}", self.id, self.file),
        }
    }

    /// The package whose tests must catch it.
    fn tested_by(&self) -> &'static str {
        match self.package() {
            "rules" if self.test_filter.starts_with("journal::") => "lab-primitives",
            "rules" if self.test_filter.starts_with("tests::") => "rules",
            "rules" => "lab-engine",
            "lab-engine" if self.test_filter.starts_with("run_plan::") => "lab-host",
            package => package,
        }
    }
}

const RUNNER_MUTANTS: &[Mutant] = &[
    Mutant {
        id: "R1",
        desc: "repeats a request whose outcome is unknown",
        file: "crates/engine/src/runner.rs",
        test_filter: "runner::",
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
        test_filter: "runner::",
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
        test_filter: "runner::",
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
        test_filter: "runner::",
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
        test_filter: "runner::",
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
        test_filter: "runner::",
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
        test_filter: "runner::",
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
        test_filter: "runner::",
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
        test_filter: "runner::",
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
        test_filter: "runner::",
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
        test_filter: "runner::",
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
        test_filter: "runner::",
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
        real: "            self.wal.append(&WalEvent::BindRun {\n                node,\n                attempt,\n                run_name: run_name.clone(),\n                ts_ms: now_ms,\n            })?;\n            if let Some(meta) = self.active_meta.get_mut(&node) {\n                meta.run_name = Some(run_name.clone());\n            }\n",
        wrong: "            if let Some(meta) = self.active_meta.get_mut(&node) {\n                meta.run_name = Some(run_name.clone());\n            }\n            self.wal.append(&WalEvent::BindRun {\n                node,\n                attempt,\n                run_name: run_name.clone(),\n                ts_ms: now_ms,\n            })?;\n",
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
        real: "        // 3. Resume any parent-failure cascade interrupted by a transient WAL failure.\n        report.cascaded_failed += self.cascade_failed_parents(now_ms)?;",
        wrong: "        // 4. M13: skipped cascade_failed_parents in tick",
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
    Mutant {
        id: "M40",
        desc: "engine::Engine::reap_or_fail_active logs an end whose computer is still on",
        file: "crates/engine/src/engine.rs",
        test_filter: "sim::chaos_all_7",
        expected_reason: "SimHost.live contains non-active unit",
        real: "        if !self.is_off(node, attempt, now_ms) {\n            // It stays active",
        wrong: "        if false && !self.is_off(node, attempt, now_ms) {\n            // It stays active",
        match_mode: MatchMode::ReasonLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "M41",
        desc: "engine::Engine::publish_verified_artifact logs a result whose computer is still on",
        file: "crates/engine/src/engine.rs",
        test_filter: "sim::no_end_is_logged",
        expected_reason: "assertion failed",
        real: "        if !self.is_off(node, attempt, now_ms) {\n            return Ok(false);",
        wrong: "        if false && !self.is_off(node, attempt, now_ms) {\n            return Ok(false);",
        match_mode: MatchMode::PanicLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "M42",
        desc: "engine::Engine::is_off believes a stop that failed",
        file: "crates/engine/src/engine.rs",
        test_filter: "sim::chaos_all_7",
        expected_reason: "SimHost.live contains non-active unit",
        real: "json!({\"error\": e.to_string()}));\n        false\n",
        wrong: "json!({\"error\": e.to_string()}));\n        true\n",
        match_mode: MatchMode::ReasonLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "M43",
        desc: "engine::uses_retry counts waiting for someone else as a failed try",
        file: "crates/engine/src/engine.rs",
        test_filter: "sim::a_computer_that_someone_else_has_on",
        expected_reason: "it is asked for every five seconds",
        real: " && reason != BUSY",
        wrong: "",
        match_mode: MatchMode::PanicLine,
        verus_target: false,
        expected_verus_obligations: &[],
    },
    Mutant {
        id: "M44",
        desc: "rules::on::start hands out a computer that someone else has on",
        file: "crates/rules/src/on.rs",
        test_filter: "tests::start_rule_protects_computers_on_for_another_plan",
        expected_reason: "computer on for another plan must be Busy",
        real: "pub fn start(on: bool, mine: bool, room: bool) -> (r: Start)\n    ensures r == start_rule(on, mine, room),\n{\n    if on { if mine { Start::Ours } else { Start::Busy } } else if room { Start::Go } else { Start::NoRoom }\n}",
        wrong: "pub fn start(on: bool, mine: bool, room: bool) -> (r: Start)\n    ensures r == start_rule(on, mine, room),\n{\n    if on { Start::Ours } else if room { Start::Go } else { Start::NoRoom }\n}",
        match_mode: MatchMode::PanicLine,
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
    },
];

/// What most mutants share: they are caught by a panic, and Verus has no part in it.
const PLAIN: Mutant = Mutant {
    id: "",
    desc: "",
    file: "",
    test_filter: "",
    expected_reason: "",
    real: "",
    wrong: "",
    match_mode: MatchMode::PanicLine,
    verus_target: false,
    expected_verus_obligations: &[],
};

const ENGINE: &str = "crates/engine/src/engine.rs";

/// Recovery, ownership and several computers at once. `lockstep::` compares with the reference model.
const RECOVERY_MUTANTS: &[Mutant] = &[
    Mutant {
        id: "E2",
        desc: "recovery gives up a computer that was started but not yet in the WAL",
        file: ENGINE,
        test_filter: "lockstep::",
        expected_reason: "the engine stopped",
        real: "                !self.plan.uses_mac_worker[node]\n                    || (u.worker_epoch == current_mac_epoch && meta_epoch_ok)\n",
        wrong: "                self.active_meta.get(&node).is_some_and(|m| m.run_name.as_ref() == Some(&u.run_name))\n                    && (u.worker_epoch == current_mac_epoch && meta_epoch_ok)\n",
        ..PLAIN
    },
    Mutant {
        id: "E3",
        desc: "recovery adopts a computer without writing its name to the WAL",
        file: ENGINE,
        test_filter: "sim::bind_run_storage_full",
        expected_reason: "Core diverged from WAL",
        real: "                if !already_bound {\n",
        wrong: "                if false && !already_bound {\n",
        match_mode: MatchMode::ReasonLine,
        ..PLAIN
    },
    Mutant {
        id: "E5",
        desc: "waiting for room uses up the retries",
        file: ENGINE,
        test_filter: "lockstep::",
        expected_reason: "the model started",
        real: "if retryable && (!uses_retry || self.retry_counts[node] < self.config.max_retries) {",
        wrong: "if retryable && self.retry_counts[node] < self.config.max_retries {",
        ..PLAIN
    },
    Mutant {
        id: "E6",
        desc: "replay counts waiting for room as a retry",
        file: ENGINE,
        test_filter: "sim::would_block",
        expected_reason: "Core diverged from WAL",
        real: "                        if uses_retry(&reason) {\n                            retry_counts[node] = retry_counts[node].saturating_add(1);\n                        }",
        wrong: "                        retry_counts[node] = retry_counts[node].saturating_add(1);",
        match_mode: MatchMode::ReasonLine,
        ..PLAIN
    },
    Mutant {
        id: "E7",
        desc: "gives up on a computer because the one it inherits from hasn't ended yet",
        file: ENGINE,
        test_filter: "lockstep::",
        expected_reason: "the model started",
        real: "                        if matches!(self.core.state(p), NodeState::Failed { .. }) {",
        wrong: "                        if !matches!(self.core.state(p), NodeState::Active { .. } | NodeState::Published { .. }) {",
        ..PLAIN
    },
    Mutant {
        id: "W1",
        desc: "two coordinators can hold one plan's WAL",
        file: ENGINE,
        test_filter: "tests::file_wal_store_flock",
        expected_reason: "flock must reject second writer",
        real: "libc::LOCK_EX | libc::LOCK_NB\n",
        wrong: "libc::LOCK_SH | libc::LOCK_NB\n",
        ..PLAIN
    },
    Mutant {
        id: "W2",
        desc: "a torn last record is left in the WAL, and the next one is written after it",
        file: ENGINE,
        test_filter: "sim::wal_torn_cut_every_byte",
        expected_reason: "torn tail must be cleanly truncated",
        real: "                    store.truncate_and_sync(out.good_offset)?;",
        wrong: "",
        ..PLAIN
    },
    Mutant {
        id: "W3",
        desc: "replay doesn't check the hash chain",
        file: ENGINE,
        test_filter: "sim::wal_torn_cut_every_byte",
        expected_reason: "tampered WAL line must fail verification",
        real: "        if hash_bytes != computed {",
        wrong: "        if hash_bytes.len() != computed.len() {",
        ..PLAIN
    },
    Mutant {
        id: "W4",
        desc: "the WAL moves to the next sequence number though the disk was full",
        file: ENGINE,
        test_filter: "sim::would_block",
        expected_reason: "Core diverged from WAL",
        real: "        if let Err(err) = self.store.append_and_sync(line.as_bytes()) {\n            if self.store.is_poisoned() || err.kind() != io::ErrorKind::StorageFull {\n                self.poisoned = true;\n            }\n            return Err(err);\n        }\n        self.next_seq += 1;\n        self.last_hash = hash;\n        Ok(())",
        wrong: "        self.next_seq += 1;\n        self.last_hash = hash;\n        if let Err(err) = self.store.append_and_sync(line.as_bytes()) {\n            if self.store.is_poisoned() || err.kind() != io::ErrorKind::StorageFull {\n                self.poisoned = true;\n            }\n            return Err(err);\n        }\n        Ok(())",
        match_mode: MatchMode::ReasonLine,
        ..PLAIN
    },
];

const JOURNAL: &str = "crates/primitives/src/journal.rs";

/// The write-ahead log of the collector's jobs and of a guest's requests.
const JOURNAL_MUTANTS: &[Mutant] = &[
    Mutant {
        id: "J1",
        desc: "a permit from another journal is accepted",
        file: JOURNAL,
        test_filter: "journal::tests::cross_journal_permit",
        expected_reason: "a permit from another journal settled a request of this one",
        real: r#"    pub fn record_reply(&mut self, permit: JournalPermit, payload: Value) -> io::Result<()> {
        if self.poisoned {
            return Err(io_error("journal is poisoned after a persistence failure"));
        }
        if permit.journal_id != self.journal_id || !self.table.permit_is_open(&permit.inner) {"#,
        wrong: r#"    pub fn record_reply(&mut self, permit: JournalPermit, payload: Value) -> io::Result<()> {
        if self.poisoned {
            return Err(io_error("journal is poisoned after a persistence failure"));
        }
        if !self.table.permit_is_open(&permit.inner) {"#,
        ..PLAIN
    },
    Mutant {
        id: "J2",
        desc: "a key used again for another input gets the first one's outcome",
        file: JOURNAL,
        test_filter: "journal::tests::permit_binding",
        expected_reason: "mismatched input hash on Replied must fail",
        real: "            if !self.table.input_matches(caller, key, h) {",
        wrong: "            if self.table.get(i).caller != caller {",
        ..PLAIN
    },
    Mutant {
        id: "J3",
        desc: "a request is in the table before it is on the disk",
        file: JOURNAL,
        test_filter: "journal::tests::wal_before_table",
        expected_reason: "a request that never reached the disk counts as made",
        real: r#"        self.write_record(json!({
            "event": "invoke",
            "time": unix_timestamp_secs_f64(),
            "caller": caller,
            "key": key,
            "input": encode_hex(input_hash),
            "what": payload,
        }))?;
        match self.table.invoke(caller, key, h) {"#,
        wrong: r#"        let admission = self.table.invoke(caller, key, h);
        self.write_record(json!({
            "event": "invoke",
            "time": unix_timestamp_secs_f64(),
            "caller": caller,
            "key": key,
            "input": encode_hex(input_hash),
            "what": payload,
        }))?;
        match admission {"#,
        ..PLAIN
    },
    Mutant {
        id: "J4",
        desc: "a torn last record is left in the journal, and the next one is written after it",
        file: JOURNAL,
        test_filter: "journal::tests::wal_before_table",
        expected_reason: "a torn record was left in front of the next one",
        real: "        store.set_len(good)?;\n",
        wrong: "",
        ..PLAIN
    },
    Mutant {
        id: "J5",
        desc: "a record is reported as written before it is synced",
        file: JOURNAL,
        test_filter: "journal::tests::a_power_cut",
        expected_reason: "a power cut forgot a request that had started",
        real: "        if let Err(sync_err) = self.store.sync_all() {",
        wrong: "        if let Err(sync_err) = self.store.seek_end() {",
        ..PLAIN
    },
    Mutant {
        id: "J6",
        desc: "the journal goes on after a failed fsync",
        file: JOURNAL,
        test_filter: "journal::tests::wal_before_table",
        expected_reason: "the journal went on after a failed fsync",
        real: "            self.poisoned = true;\n            return Err(sync_err);",
        wrong: "            return Err(sync_err);",
        ..PLAIN
    },
    Mutant {
        id: "J7",
        desc: "an unknown outcome is read back as a reply",
        file: JOURNAL,
        test_filter: "journal::tests::a_power_cut",
        expected_reason: "an unknown outcome was read back as something else",
        real: "                        table.mark_unknown(permit),",
        wrong: "                        table.mark_replied(permit),",
        ..PLAIN
    },
    Mutant {
        id: "J8",
        desc: "rules::RequestTable::find gives a computer the request of another",
        file: "crates/rules/src/lib.rs",
        test_filter: "journal::tests::a_key_belongs",
        expected_reason: "a computer's request was taken for another's",
        real: "            if self.records[i].caller == caller && self.records[i].key == key {\n                return Some(i);",
        wrong: "            if self.records[i].key == key {\n                return Some(i);",
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
        ..PLAIN
    },
];

const COLLECTOR: &str = "crates/collector/src/collector.rs";

const COLLECTOR_MUTANTS: &[Mutant] = &[
    Mutant {
        id: "C1",
        desc: "a saved reply is sent under the epoch it was made in",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_finished_job",
        expected_reason: "a saved reply was sent under the epoch it was made in",
        real: "let fenced = stamp_worker_fence_header(saved_head, &self.config.worker_id, epoch);",
        wrong: "let fenced = saved_head;",
        ..PLAIN
    },
    Mutant {
        id: "C2",
        desc: "a saved reply is sent without checking it against the journal",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_saved_reply_that_changed",
        expected_reason: "a saved reply that is not what the journal recorded was sent",
        real: "                verify_saved_reply_digest(&self.journal_path(), caller, key, &saved_body)?;\n",
        wrong: "",
        ..PLAIN
    },
    Mutant {
        id: "C3",
        desc: "a script whose outcome is unknown is run again",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_job_left_unfinished",
        expected_reason: "a job whose outcome is unknown was run again",
        real: "            JournalAdmission::Unknown => {\n",
        wrong: r#"            JournalAdmission::Unknown if matches!(mode, JobMode::Script { .. }) => {
                let JobMode::Script {
                    primary_checkpoint: first,
                    secondary_checkpoint: second,
                    checkpoint_spec: spec,
                    script,
                    rest,
                } = &mode
                else {
                    unreachable!()
                };
                let (h, out) = self.execute_script_job(first, second, spec, script, rest, &body)?;
                let mut b = Vec::new();
                write_frame(&mut b, &stamp_worker_fence_header(h, &self.config.worker_id, epoch), &out)?;
                b
            }
            JournalAdmission::Unknown => {
"#,
        ..PLAIN
    },
    Mutant {
        id: "C4",
        desc: "a reply that couldn't be saved is recorded as given",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_reply_that_was_not_saved",
        expected_reason: "the journal says a reply was given that was never saved",
        real: "write_file_atomic_with(&saved, |f| write_frame(f, &fenced, &out))?;",
        wrong: r#"if let Err(e) = write_file_atomic_with(&saved, |f| write_frame(f, &fenced, &out)) {
                            eprintln!("{run} {id} not saved: {e}");
                        }"#,
        ..PLAIN
    },
    Mutant {
        id: "C5",
        desc: "a job runs though its weights could not be verified",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_job_is_not_started_on_weights",
        expected_reason: "a job was started on weights that could not be verified",
        real: "let verified = self.verify_weights()?;",
        wrong: "let verified = self.verify_weights().unwrap_or_default();",
        ..PLAIN
    },
    Mutant {
        id: "C6",
        desc: "a job's name isn't checked against its content",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_job_that_does_not_match",
        expected_reason: "a job was answered under the name of another",
        real: "        if encode_hex(&input[..8]) != id {",
        wrong: "        if id.len() != 16 {",
        ..PLAIN
    },
    Mutant {
        id: "C7",
        desc: "an epoch older than the last is believed",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::an_epoch_older",
        expected_reason: "job-fence went back to an older epoch and was believed",
        real: "        if epoch < min_epoch {",
        wrong: "        if epoch == 0 {",
        ..PLAIN
    },
    Mutant {
        id: "C8",
        desc: "a reply that lab refused is taken for delivered",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_reply_that_is_refused",
        expected_reason: "a reply that lab refused was taken for delivered",
        real: "            return Err(err);\n        }\n        put_res\n",
        wrong: r#"            return Err(err);
        }
        if let Err(e) = put_res {
            eprintln!("{run} {id} job-put failed: {e}");
        }
        Ok(())
"#,
        ..PLAIN
    },
    Mutant {
        id: "C9",
        desc: "verify_checkpoint_weights skips comparing digests against published",
        file: COLLECTOR,
        test_filter: "collector::tests::verify_checkpoint_weights_enforces_published_digests",
        expected_reason: "swapped base and post directories must be refused",
        real: "        if &found_hex != expected {",
        wrong: "        if false && &found_hex != expected {",
        ..PLAIN
    },
    Mutant {
        id: "C10",
        desc: "a job that can't be answered holds up those after it",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_job_that_keeps_failing",
        expected_reason: "a job waits behind one that can't be answered",
        real: "            failed = Some(e);\n            *epoch = self.fence(*epoch)?;",
        wrong: "            failed = Some(e);\n            break;",
        ..PLAIN
    },
    Mutant {
        id: "C11",
        desc: "a job that outlived its collector goes on",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_job_that_outlived",
        expected_reason: "a job was left running",
        real: r#"        kill_leftover_job(&config.state.canonicalize()?)?;"#,
        wrong: r#"        let _ = kill_leftover_job;"#,
        ..PLAIN
    },
    Mutant {
        id: "C12",
        desc: "saved inputs are kept among the replies",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_saved_input",
        expected_reason: "experiments read every file here as a reply",
        real: r#"    state.join("inputs").join("#,
        wrong: r#"    state.join("results").join("#,
        ..PLAIN
    },
    Mutant {
        id: "C13",
        desc: "a warm turn worker is never put back",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::two_turns_of_a_run_share_a_worker",
        expected_reason: "two turns of one run did not share a worker",
        real: "        if keep {\n            self.worker.set(Some(worker));\n        } else {",
        wrong: "        if keep {\n            drop(worker);\n        } else {",
        ..PLAIN
    },
    Mutant {
        id: "C14",
        desc: "a script job does not evict a live turn worker first",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_script_never_meets_a_worker",
        expected_reason: "the worker was still alive when the script ran",
        real: "        self.evict_worker();\n        let weights = self",
        wrong: "        let weights = self",
        ..PLAIN
    },
    Mutant {
        id: "C15",
        desc: "run is left out of the turn worker scope key",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_turn_of_another_run_gets_a_new_worker",
        expected_reason: "another run reused the previous run's worker",
        real: "            run: run_name.to_owned(),",
        wrong: "            run: String::new(),",
        ..PLAIN
    },
    Mutant {
        id: "C16",
        desc: "worker fingerprint covers .safetensors only and ignores tokenizer changes",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_changed_tokenizer_gets_a_new_worker",
        expected_reason: "a changed tokenizer reused the old worker",
        real: "            collect_all_files(dir, dir, 0, &mut visited, &mut files)?;",
        wrong: "            collect_safetensors(dir, dir, 0, &mut visited, &mut files)?;",
        ..PLAIN
    },
    Mutant {
        id: "C17",
        desc: "turn worker uses another cost path hidden from kill_leftover_job",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_worker_that_outlived_its_collector_is_killed",
        expected_reason: "a worker was left running",
        real: "fn worker_cost_path(state: &Path) -> io::Result<PathBuf> {\n    Ok(state.canonicalize()?.join(\"cost\"))\n}",
        wrong: "fn worker_cost_path(state: &Path) -> io::Result<PathBuf> {\n    Ok(state.canonicalize()?.join(\"worker-cost\"))\n}",
        ..PLAIN
    },
    Mutant {
        id: "C18",
        desc: "memory pressure loop sleeps without evicting a parked turn worker",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::memory_is_not_awaited_while_a_worker_holds_it",
        expected_reason: "waited for memory while holding a worker",
        real: "                if let Some(w) = self.worker.take() {\n                    drop(w);\n                    continue;\n                }",
        wrong: "                /* C18: kept worker while sleeping on memory pressure */",
        ..PLAIN
    },
    Mutant {
        id: "C19",
        desc: "a failed turn puts the broken worker back unconditionally",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_failed_turn_keeps_its_exit_code_and_ends_the_worker",
        expected_reason: "a failed turn kept the broken worker",
        real: "        let keep = run.acked && !run.timed_out && !out.is_empty() && worker.memory_is_steady(run.mlx_active_mb);",
        wrong: "        let keep = run.acked && !run.timed_out;",
        ..PLAIN
    },
    Mutant {
        id: "C20",
        desc: "worker acknowledgement sequence number is not checked",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::an_answer_to_another_request_is_refused",
        expected_reason: "an answer for another request was accepted",
        real: "                if ack.seq != seq {",
        wrong: "                if false && ack.seq != seq {",
        ..PLAIN
    },
    Mutant {
        id: "C21",
        desc: "turn response is opened by path instead of from the held output directory handle",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_response_behind_a_link_is_refused",
        expected_reason: "a response behind a symlinked OUT was accepted",
        real: "        let open_res = open_regular_at_nofollow(out_dir, resp_name);",
        wrong: "        let open_res = open_regular_nofollow(&out_path.join(resp_name));",
        ..PLAIN
    },
    Mutant {
        id: "C22",
        desc: "worker log is not truncated between turns",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_turn_logs_only_itself",
        expected_reason: "a turn's log included an earlier turn",
        real: "            self.log_file.set_len(0)?;",
        wrong: "            let _ = &self.log_file;",
        ..PLAIN
    },
    Mutant {
        id: "C23",
        desc: "idle turn worker past turn_idle_secs is reused",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_worker_past_its_idle_limit_is_not_used",
        expected_reason: "a worker past its idle limit was reused",
        real: "            Some(w) if w.key == key && w.is_quiet() && w.idle_since.elapsed() < idle => Some(w),",
        wrong: "            Some(w) if w.key == key && w.is_quiet() && true => Some(w),",
        ..PLAIN
    },
    Mutant {
        id: "C24",
        desc: "a timed-out turn puts the worker back instead of killing it",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_late_turn_is_killed_and_the_next_is_answered",
        expected_reason: "a timed-out worker was kept alive",
        real: "        let keep = run.acked && !run.timed_out && !out.is_empty() && worker.memory_is_steady(run.mlx_active_mb);",
        wrong: "        let keep = run.timed_out || (run.acked && !out.is_empty() && worker.memory_is_steady(run.mlx_active_mb));",
        ..PLAIN
    },
    Mutant {
        id: "C25",
        desc: "open_regular_at_nofollow omits O_NOFOLLOW when opening turn response files",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_symlink_response_file_is_refused",
        expected_reason: "a symlink response file was accepted",
        real: "            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK,",
        wrong: "            libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NONBLOCK,",
        ..PLAIN
    },
    Mutant {
        id: "C26",
        desc: "turn_idle_secs defaults to persistent workers instead of 0",
        file: COLLECTOR,
        test_filter: "collector::tests::turn_idle_secs_defaults_to_zero_and_rejects_excessive_values",
        expected_reason: "turn_idle_secs must default to 0",
        real: "pub const INKLING_TURN_IDLE_SECS: u64 = 0;",
        wrong: "pub const INKLING_TURN_IDLE_SECS: u64 = 120;",
        ..PLAIN
    },
    Mutant {
        id: "C27",
        desc: "turn_idle_secs=0 still routes turns to a persistent worker",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::turn_idle_zero_uses_oneshot_without_parking_worker",
        expected_reason: "turn_idle_secs=0 used a persistent worker",
        real: "        if self.config.turn_idle_secs > 0 && self.config.turn_script.is_none() {",
        wrong: "        if true && self.config.turn_script.is_none() {",
        ..PLAIN
    },
    Mutant {
        id: "C28",
        desc: "unacked exit-0 worker turn is accepted instead of refused",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::an_unacked_exit_zero_is_refused_and_ends_the_worker",
        expected_reason: "an unacked exit-0 turn was accepted or parked",
        real: "        let missing_ack = !run.acked && !run.timed_out && run.status.is_some_and(|s| s.success());",
        wrong: "        let missing_ack = false;",
        ..PLAIN
    },
    Mutant {
        id: "C29",
        desc: "TurnWorker::is_quiet treats dead workers as quiet",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::a_dead_worker_is_not_treated_as_quiet",
        expected_reason: "a dead worker was treated as quiet",
        real: "            return rc == 0 && pfd.revents == 0;",
        wrong: "            return true;",
        ..PLAIN
    },
    Mutant {
        id: "C30",
        desc: "Collector::new skips removing leftover Metal cache directories for state",
        file: COLLECTOR,
        test_filter: "collector::crash_tests::leftover_metal_cache_dirs_are_removed_at_startup",
        expected_reason: "leftover metal cache directory was not removed at startup",
        real: "        cleanup_metal_cache_for_state(&config.state);",
        wrong: "        let _ = cleanup_metal_cache_for_state;",
        ..PLAIN
    },
];

const RUN_PLAN: &str = "crates/host/src/run_plan.rs";
const COMPUTER: &str = "crates/host/src/computer.rs";
const LAB: &str = "crates/host/src/lab.rs";
const EVIDENCE: &str = "crates/host/src/evidence.rs";
const OWNER: &str = "crates/host/src/owner.rs";
const DAEMONS: &str = "crates/host/src/daemons.rs";

/// What `lab-host` does outside the engine. The tests of `run_plan.rs` and `computer.rs` run it on a
/// made-up machine (`test_machine.rs`), which there is on a Mac only.
const HOST_MUTANTS: &[Mutant] = &[
    Mutant {
        id: "M23",
        desc: "a plan takes over a computer that another plan has on",
        file: COMPUTER,
        test_filter: "run_plan::machine_tests::a_computer_that_another_plan",
        expected_reason: "a plan used a computer that another plan works in",
        real: "    let mine = by.is_none_or(|by| owner.as_ref().is_some_and(|o| o.plan_id == by.plan_id));",
        wrong: "    let mine = true;",
        ..PLAIN
    },
    Mutant {
        id: "M24",
        desc: "after a restart, a plan adopts a computer that another plan works in",
        file: RUN_PLAN,
        test_filter: "run_plan::machine_tests::a_computer_that_another_plan",
        expected_reason: "a plan used a computer that another plan works in",
        real: "            if lab::has_runtime_dir(&c.run) && !is_on_for(&c.run, plan_id)? {",
        wrong: "            if false && lab::has_runtime_dir(&c.run) && !is_on_for(&c.run, plan_id)? {",
        ..PLAIN
    },
    Mutant {
        id: "M25",
        desc: "a claim is written in place, so a crash can leave half of it",
        file: OWNER,
        test_filter: "run_plan::machine_tests::a_claim_that_was_cut_off",
        expected_reason: "a claim that was cut off is still there",
        real: "        let v = json!({\"plan_id\": plan_id, \"node\": node, \"attempt\": attempt});\n        write_file_atomic(&path, format!(\"{v}\\n\").as_bytes())",
        wrong: "        let v = json!({\"plan_id\": plan_id, \"node\": node, \"attempt\": attempt});\n        fs::write(&path, format!(\"{v}\\n\").as_bytes())",
        ..PLAIN
    },
    Mutant {
        id: "M26",
        desc: "a launch goes on although its share didn't start",
        file: RUN_PLAN,
        test_filter: "run_plan::machine_tests::no_agent_is_asked",
        expected_reason: "an agent was asked while its computer's share was off",
        real: "        ensure_share_active(&run_name)?;",
        wrong: "        if let Err(e) = ensure_share_active(&run_name) {\n            eprintln!(\"{run_name}: {e}\");\n        }",
        ..PLAIN
    },
    Mutant {
        id: "M27",
        desc: "the next request is made although the share died and didn't start again",
        file: RUN_PLAN,
        test_filter: "run_plan::machine_tests::no_agent_is_asked",
        expected_reason: "an agent was asked while its computer's share was off",
        real: "                return if next.is_empty() {
                    Asked::Nothing
                } else {
                    Asked::WaitForShare
                };
",
        wrong: "                if next.is_empty() {
                    return Asked::Nothing;
                }
",
        ..PLAIN
    },
    Mutant {
        id: "M28",
        desc: "stop_computer_of swallows a failed stop",
        file: RUN_PLAN,
        test_filter: "run_plan::machine_tests::a_failed_launch",
        expected_reason: "the plan ended and left on",
        real: "        if on.node == node && on.attempt == attempt {\n            lab::stop_run(&on.run_name, Some(plan_id))?;\n        }",
        wrong: "        if on.node == node && on.attempt == attempt {\n            let _ = lab::stop_run(&on.run_name, Some(plan_id));\n        }",
        ..PLAIN
    },
    Mutant {
        id: "M29",
        desc: "evidence::list skips the trace directory",
        file: EVIDENCE,
        test_filter: "evidence::tests::a_seal_shows_every_change",
        expected_reason: "called `Result::unwrap_err()` on an `Ok` value",
        real: "    for dir in [\"conversations\", \"trace\"] {",
        wrong: "    for dir in [\"conversations\"] {",
        ..PLAIN
    },
    Mutant {
        id: "M38",
        desc: "evidence::is_as_sealed ignores an added file",
        file: EVIDENCE,
        test_filter: "evidence::tests::a_seal_shows_every_change",
        expected_reason: "called `Result::unwrap_err()` on an `Ok` value",
        real: "    if now != sealed {\n        return Err(invalid_data_error(\"a file was added since the evidence was sealed\"));\n    }",
        wrong: "    let _ = now;",
        ..PLAIN
    },
    Mutant {
        id: "M39",
        desc: "lab::stop_run leaves auxiliary units running when stopping a cut-off computer",
        file: LAB,
        test_filter: "run_plan::machine_tests::a_stop_that_was_cut_off",
        expected_reason: "the plan ended and left on",
        real: "    exec_checked(\n        \"systemctl\",\n        [\n            \"stop\",\n            &format!(\"queue@{run}.socket\"),\n            &format!(\"queue@{run}\"),\n            &format!(\"trace@{run}.socket\"),\n            &format!(\"trace@{run}\"),\n            &format!(\"net@{run}\"),\n        ],\n    )?;",
        wrong: "    let _ = run;",
        ..PLAIN
    },
    Mutant {
        id: "M30",
        desc: "nobody looks whether the same computer was made meanwhile",
        file: COMPUTER,
        test_filter: "computer::machine_tests::a_computer_asked_for_twice",
        expected_reason: "one computer was made more than once",
        real: "    if let Some(run) = find(&id, Some(&name))? {
        // Another caller made the same computer meanwhile. There is only ever one.
        return Ok(run);
    }
",
        wrong: "",
        ..PLAIN
    },
    Mutant {
        id: "M31",
        desc: "a computer is put in its place once its disk is made, and then completed there",
        file: COMPUTER,
        test_filter: "computer::machine_tests::a_computer_is_seen_only_whole",
        expected_reason: "a computer can be seen before it is whole",
        real: r#"    for dir in ["conversations", "trace"] {"#,
        wrong: r#"    fs::rename(&new, state_path("runs").join(&name))?;
    let new = state_path("runs").join(&name);
    for dir in ["conversations", "trace"] {"#,
        ..PLAIN
    },
    Mutant {
        id: "M32",
        desc: "the lab lock is let go before memory is promised",
        file: COMPUTER,
        test_filter: "computer::machine_tests::memory_is_promised",
        expected_reason: "memory was promised without the lab lock",
        real: "    let _lock = acquire_lab_lock()?;\n    let run_dir = state_path(\"runs\").join(run_name);",
        wrong: "    let _ = acquire_lab_lock()?;\n    let run_dir = state_path(\"runs\").join(run_name);",
        ..PLAIN
    },
    Mutant {
        id: "M33",
        desc: "a computer that systemd is yet to start isn't counted as having memory",
        file: COMPUTER,
        test_filter: "computer::machine_tests::a_computer_that_systemd",
        expected_reason: "memory was promised twice",
        real: "    if some_not_on {",
        wrong: "    if some_not_on && !found.is_empty() {",
        ..PLAIN
    },
    Mutant {
        id: "M34",
        desc: "nobody asks systemd whether reloading gave it the limits",
        file: COMPUTER,
        test_filter: "computer::machine_tests::a_computer_never_starts",
        expected_reason: "a computer was started without its limits",
        real: "    if loaded != wanted {",
        wrong: "    if loaded.len() != wanted.len() {",
        ..PLAIN
    },
    Mutant {
        id: "M35",
        desc: "job-put takes a reply from a later worker epoch",
        file: LAB,
        test_filter: "lab::tests::write_job_reply",
        expected_reason: "a reply from a worker epoch that has not begun was taken",
        real: "    if worker_epoch != current_epoch {",
        wrong: "    if worker_epoch < current_epoch {",
        ..PLAIN
    },
    Mutant {
        id: "M36",
        desc: "job-put takes a reply from an earlier worker epoch",
        file: LAB,
        test_filter: "lab::tests::write_job_reply",
        expected_reason: "a reply from an earlier worker epoch was taken",
        real: "    if worker_epoch != current_epoch {",
        wrong: "    if worker_epoch > current_epoch {",
        ..PLAIN
    },
    Mutant {
        id: "M37",
        desc: "job-put replaces a reply that is there",
        file: LAB,
        test_filter: "lab::tests::write_job_reply",
        expected_reason: "a reply was replaced",
        real: "libc::linkat(dir_fd, tmp_c.as_ptr(), dir_fd, reply_c.as_ptr(), 0)",
        wrong: "libc::renameat(dir_fd, tmp_c.as_ptr(), dir_fd, reply_c.as_ptr())",
        ..PLAIN
    },
    Mutant {
        id: "M45",
        desc: "a computer that ended by itself counts as on",
        file: COMPUTER,
        test_filter: "run_plan::machine_tests::a_computer_that_ended_by_itself",
        expected_reason: "the plan didn't finish 1",
        real: r#"    if lab::has_runtime_dir(run_name) && !holding.contains(&unit) {"#,
        wrong: r#"    if false && !holding.contains(&unit) {"#,
        ..PLAIN
    },
    Mutant {
        id: "M46",
        desc: "an agent that couldn't be asked is never asked again",
        file: RUN_PLAN,
        test_filter: "run_plan::machine_tests::an_agent_that_could_not_be_asked",
        expected_reason: "the plan didn't finish 1",
        real: r#"!self.unaskable.contains(&(at.node, at.attempt, agent.clone()))"#,
        wrong: r#"!self.unaskable.iter().any(|(node, _, a)| *node == at.node && a == agent)"#,
        ..PLAIN
    },
    Mutant {
        id: "M47",
        desc: "a restart counts a computer that someone has on as a failure",
        file: RUN_PLAN,
        test_filter: "run_plan::machine_tests::a_restart_does_not_count",
        expected_reason: "the plan didn't finish 1",
        real: r#"                snap.taken.insert((node, attempt)); // it went off, and someone else turned it on since
"#,
        wrong: r#""#,
        ..PLAIN
    },
    Mutant {
        id: "M48",
        desc: "evidence is sealed without the lock",
        file: RUN_PLAN,
        test_filter: "run_plan::machine_tests::evidence_is_sealed_by_one",
        expected_reason: "two sealed at once",
        real: r#"    let _one_at_a_time = computer::acquire_run_lock(run_name)?;"#,
        wrong: r#""#,
        ..PLAIN
    },
    Mutant {
        id: "M49",
        desc: "a computer is turned on while its evidence is sealed",
        file: COMPUTER,
        test_filter: "run_plan::machine_tests::evidence_is_sealed_by_one",
        expected_reason: "a computer was turned on while it was being sealed",
        real: "    let _not_while_sealing = lock(File::open(&run_dir)?, libc::LOCK_NB)?.ok_or_else(|| {",
        wrong: "    let _not_while_sealing = Some(()).ok_or_else(|| {",
        ..PLAIN
    },
    Mutant {
        id: "M55",
        desc: "a computer that finished in the old layout counts as failed",
        file: COMPUTER,
        test_filter: "run_plan::machine_tests::a_computer_that_finished_in_the_old_layout",
        expected_reason: "the plan didn't finish 1",
        real: "    if own.is_dir() { own } else { run_dir.join(\"trace\") }",
        wrong: "    own",
        ..PLAIN
    },
    Mutant {
        id: "M56",
        desc: "a lock lasts until every copy of its descriptor is closed",
        file: COMPUTER,
        test_filter: "computer::tests::a_lock_ends_though",
        expected_reason: "the lock outlived its holder",
        real: "        unsafe { libc::flock(self.0.as_raw_fd(), libc::LOCK_UN) };",
        wrong: "        let _ = self.0.as_raw_fd();",
        ..PLAIN
    },
    Mutant {
        id: "M57",
        desc: "a plan guesses the size of a slice that it can't read",
        file: RUN_PLAN,
        test_filter: "run_plan::machine_tests::a_plan_does_not_guess",
        expected_reason: "a plan guessed the size of agents.slice",
        real: "computer::slice_memory_max_mb(\"agents.slice\")?;",
        wrong: "computer::slice_memory_max_mb(\"agents.slice\").unwrap_or(12 * 1024);",
        ..PLAIN
    },
    Mutant {
        id: "M50",
        desc: "evidence is sealed while its computer is on",
        file: RUN_PLAN,
        test_filter: "run_plan::machine_tests::evidence_is_sealed_by_one",
        expected_reason: "evidence was sealed while on",
        real: r#"    if lab::has_runtime_dir(run_name) {
        let why"#,
        wrong: r#"    if false {
        let why"#,
        ..PLAIN
    },
    Mutant {
        id: "M51",
        desc: "a child fails because someone looks at its parent",
        file: COMPUTER,
        test_filter: "run_plan::machine_tests::a_child_waits_for_a_parent",
        expected_reason: "the plan didn't finish 2",
        real: r#"            if p.active && is_run_complete(&p) {"#,
        wrong: r#"            if false {"#,
        ..PLAIN
    },
    Mutant {
        id: "M52",
        desc: "a plan that no longer fits leaves its computers on",
        file: RUN_PLAN,
        test_filter: "run_plan::machine_tests::a_plan_that_no_longer_fits",
        expected_reason: "the plan ended and left on",
        real: r#"                lab::stop_run(&on.run_name, Some(&plan_id))?;
            }
            return Err(e);"#,
        wrong: r#"                let _ = on;
            }
            return Err(e);"#,
        ..PLAIN
    },
    Mutant {
        id: "M53",
        desc: "a scratch disk that was cut off keeps its size",
        file: COMPUTER,
        test_filter: "computer::machine_tests::a_scratch_disk",
        expected_reason: "with a scratch disk of another size",
        real: r#"    create.open(&scratch)?.set_len(disk_size_bytes(d))?;"#,
        wrong: r#"    if !scratch.exists() {
        create.open(&scratch)?.set_len(disk_size_bytes(d))?;
    }"#,
        ..PLAIN
    },
    Mutant {
        id: "M54",
        desc: "a job is taken that may not read back under its name",
        file: DAEMONS,
        test_filter: "daemons::tests::a_job_reads_back",
        expected_reason: "a job was taken that may not read back under its name",
        real: r#"    if !head["args"].as_array().is_some_and(are_words) || !head["again"].is_u64() {"#,
        wrong: r#"    if false && !head["args"].as_array().is_some_and(are_words) {"#,
        ..PLAIN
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

/// Removes the fingerprints of these packages, so that cargo must recompile (or verify) them.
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
const UNOPTIMIZED_WORKSPACE_CRATES: [&str; 12] = [
    "--config",
    "profile.release.package.lab-engine.opt-level=0",
    "--config",
    "profile.release.package.lab-primitives.opt-level=0",
    "--config",
    "profile.release.package.rules.opt-level=0",
    "--config",
    "profile.release.package.lab-collect.opt-level=0",
    "--config",
    "profile.release.package.lab-host.opt-level=0",
    "--config",
    "profile.release.package.lab-guest.opt-level=0",
];

/// A mutant whose tests take longer than this is stuck in a loop. Building and testing one takes seconds.
const MUTANT_TIME_LIMIT: Duration = Duration::from_secs(120);

/// Runs `cmd` and returns whether it succeeded, or `None` if it was killed at the limit, with its output.
fn run_logged(cmd: &mut Command, log: &Path, limit: Duration) -> io::Result<(Option<bool>, String)> {
    let file = fs::File::create(log)?;
    let child = cmd
        .stdin(Stdio::null())
        .stdout(file.try_clone()?)
        .stderr(file)
        .process_group(0)
        .spawn()?;
    let (status, _) = wait_process_group_timeout(child, limit)?;
    let out = String::from_utf8_lossy(&fs::read(log)?).into_owned();
    Ok((status.map(|s| s.success()), out))
}

/// Builds the tests of `package` and runs those that match one of `filters`, or none if it is empty.
fn run_cargo_test(
    work_dir: &Path,
    target_dir: &Path,
    package: &str,
    filters: &[&str],
    seeds: &str,
    limit: Duration,
) -> io::Result<(Option<bool>, String)> {
    let target = if ["lab-collect", "lab-host", "lab-guest"].contains(&package) { "--bins" } else { "--lib" };
    let tmp = target_dir.join("tmp"); // a test that fails may leave files, which go with the suite's own
    fs::create_dir_all(&tmp)?;
    let mut cmd = Command::new("cargo");
    cmd.args(["test", "--offline", "--release", "-p", package, target])
        .args(UNOPTIMIZED_WORKSPACE_CRATES)
        .args(if filters.is_empty() { &["--no-run"][..] } else { &["--"] })
        .args(filters)
        .current_dir(work_dir)
        .env_remove("RUSTFLAGS")
        .env("CARGO_TARGET_DIR", target_dir)
        .env("TMPDIR", tmp)
        .env("LAB_SIM_SEEDS", seeds);
    // Tests of one build run side by side, each with a filter of its own.
    let log = format!("test-{}.log", filters.last().unwrap_or(&"none"));
    run_logged(&mut cmd, &target_dir.join(log), limit)
}

fn run_verus_verify(
    work_dir: &Path,
    verus_target: &Path,
    verus_path: &OsString,
    limit: Duration,
) -> io::Result<(Option<bool>, String)> {
    let mut cmd = Command::new("cargo");
    cmd.args(["verus", "verify", "--offline", "-p", "rules"])
        .current_dir(work_dir)
        .env_remove("RUSTFLAGS")
        .env("CARGO_TARGET_DIR", verus_target)
        .env("PATH", verus_path);
    run_logged(&mut cmd, &verus_target.join("verus.log"), limit)
}

struct Outcome {
    /// `rejected` for a mutant caught for its intended reason, else what went wrong.
    status: &'static str,
    detail: String,
    elapsed_secs: f64,
}

const REJECTED: &str = "rejected";
const REJECTED_BY_VERUS_TOO: &str = "rejected + verus";

/// Where one worker builds: its own sources, and its own directories for compiled code.
struct Workspace<'a> {
    sources: PathBuf,
    target: PathBuf,
    verus_target: PathBuf,
    seeds: &'a str,
    /// Set when mutants of `rules` are to be verified too.
    verus_path: Option<&'a OsString>,
}

type Ran = io::Result<(Option<bool>, String)>;

/// The name of the module `m` is in, if its tests are in the same file. Then it can be built as a copy
/// of that module, next to the original.
fn own_module(m: &Mutant) -> Option<&'static str> {
    let module = Path::new(m.file).file_stem()?.to_str()?;
    let own_tests = m.package() == m.tested_by() && m.test_filter.strip_prefix(module)?.starts_with("::");
    own_tests.then_some(module)
}

/// What is wrong with a build of `m`, if anything.
fn build_problem(m: &Mutant, ran: &Ran) -> Option<(&'static str, String)> {
    let out = match ran {
        Err(e) => return Some(("EXEC ERROR", e.to_string())),
        Ok((None, out)) => return Some(("TIMEOUT", tail_snippet(out, 400))),
        Ok((_, out)) => out,
    };
    if has_compile_error(out) {
        return Some(("COMPILE ERROR", tail_snippet(out, 400)));
    }
    let rebuilt = |package: &str| out.contains(&format!("Compiling {package} "));
    if !rebuilt(m.package()) || !rebuilt(m.tested_by()) {
        return Some(("STALE BINARY", "cargo did not recompile the target crates".to_owned()));
    }
    None
}

/// Whether the tests caught `m`, and for its intended reason.
fn judge(m: &Mutant, ran: &Ran) -> (&'static str, String) {
    let (passed, out) = match ran {
        Err(e) => return ("EXEC ERROR", e.to_string()),
        Ok((None, out)) => return ("TIMEOUT", tail_snippet(out, 400)),
        Ok((Some(passed), out)) => (*passed, out),
    };
    if out.contains("running 0 tests") {
        return ("EMPTY FILTER", format!("filter '{}' matched 0 tests", m.test_filter));
    }
    if passed {
        return ("ACCEPTED", format!("test '{}' unexpectedly passed!", m.test_filter));
    }
    let reasons = match m.match_mode {
        MatchMode::PanicLine => extract_panic_messages(out),
        MatchMode::ReasonLine => extract_reason_lines(out),
    };
    if let Some(reason) = reasons.iter().find(|r| r.contains(m.expected_reason)) {
        return (REJECTED, (*reason).to_owned());
    }
    let got = reasons.first().map_or_else(|| tail_snippet(out, 350), |r| (*r).to_owned());
    let detail = format!("expected '{}' in {}, got: {got}", m.expected_reason, m.test_filter);
    ("WRONG REASON", detail)
}

/// Plants `m` in the sources, builds them and runs its test, and has Verus verify them if it should.
fn try_alone(m: &Mutant, w: &Workspace, original: &str) -> (&'static str, String) {
    let file = w.sources.join(m.file);
    let _restore = RestoreFileGuard::new(file.clone(), original.as_bytes().to_vec());
    fs::write(&file, m.planted_in(original)).expect("worker failed to write mutated file");
    let filter = [m.test_filter];
    let ran = run_cargo_test(&w.sources, &w.target, m.tested_by(), &filter, w.seeds, MUTANT_TIME_LIMIT);
    let (status, detail) = build_problem(m, &ran).unwrap_or_else(|| judge(m, &ran));
    match w.verus_path.filter(|_| m.verus_target && status == REJECTED) {
        None => (status, detail),
        Some(verus_path) => match judge_by_verus(m, w, verus_path) {
            Ok(()) => (REJECTED_BY_VERUS_TOO, detail),
            Err(wrong) => wrong,
        },
    }
}

/// Builds all of `mutants` into one test binary, each in its own copy of their `module`, and then runs
/// each one's test. macOS takes a quarter of a second to scan a new binary, one at a time.
fn try_together(
    mutants: &[&Mutant],
    module: &str,
    w: &Workspace,
    original: &str,
) -> Vec<(&'static str, String)> {
    let first = mutants[0];
    let dir = w.sources.join(first.file).parent().unwrap().to_path_buf();
    let root = ["lib.rs", "main.rs"].map(|f| dir.join(f)).into_iter().find(|f| f.exists()).unwrap();
    let mut root_text = fs::read_to_string(&root).unwrap();
    let _restore = RestoreFileGuard::new(root.clone(), root_text.clone().into_bytes());
    let copy_name = |m: &Mutant| format!("{module}_{}", m.id.to_lowercase());
    for m in mutants {
        let copy = copy_name(m);
        root_text += &format!("#[cfg(test)]\nmod {copy};\n");
        fs::write(dir.join(format!("{copy}.rs")), m.planted_in(original)).unwrap();
    }
    fs::write(&root, root_text).unwrap();

    let test = |filters: &[&str]| {
        run_cargo_test(&w.sources, &w.target, first.tested_by(), filters, w.seeds, MUTANT_TIME_LIMIT)
    };
    if let Some(problem) = build_problem(first, &test(&[])) {
        return vec![problem; mutants.len()];
    }
    let run = |m: &Mutant| {
        judge(m, &test(&[m.test_filter.replacen(module, &copy_name(m), 1).as_str()]))
    };
    thread::scope(|s| {
        let runs: Vec<_> = mutants.iter().map(|&m| s.spawn(move || run(m))).collect();
        runs.into_iter().map(|r| r.join().unwrap()).collect()
    })
}

/// `Ok` if Verus refuses `m` with one of its expected proof obligations.
fn judge_by_verus(m: &Mutant, w: &Workspace, path: &OsString) -> Result<(), (&'static str, String)> {
    purge_pkg_fingerprints(&w.verus_target, "debug", &["rules-"]);
    let (verified, out) = run_verus_verify(&w.sources, &w.verus_target, path, MUTANT_TIME_LIMIT)
        .map_err(|e| ("VERUS EXEC ERROR", e.to_string()))?;
    let verified = verified.ok_or_else(|| ("VERUS TIMEOUT", tail_snippet(&out, 350)))?;
    if !out.contains("Checking rules ") {
        return Err(("VERUS STALE", "cargo verus did not re-verify rules".to_owned()));
    }
    if verified {
        return Err(("VERUS ACCEPTED", "Verus unexpectedly verified mutated rules!".to_owned()));
    }
    if has_rust_error_code(&out) || out.contains("expected `") {
        return Err(("VERUS SYNTAX/TYPE ERROR", tail_snippet(&out, 350)));
    }
    if !parse_verus_errors(&out).is_some_and(|n| n >= 1) {
        return Err(("VERUS WRONG REASON", tail_snippet(&out, 350)));
    }
    let expected = m.expected_verus_obligations;
    let rel = m.file.strip_prefix("crates/rules/").unwrap_or(m.file);
    if !out.contains(rel) || !expected.iter().any(|ob| out.contains(ob)) {
        let got = tail_snippet(&out, 350);
        let detail = format!("expected one of {expected:?} in {rel}, got:\n{got}");
        return Err(("VERUS OBLIGATION MISMATCH", detail));
    }
    Ok(())
}

/// Judges every mutant on one worker pool, after the tests they name have passed on the unmutated code.
/// Returns the outcomes in the order given.
fn run_suite(mutants: &[Mutant], check_verus: bool) -> Vec<Outcome> {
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
        assert!(!m.expected_reason.is_empty(), "{}: any reason contains an empty one", m.id);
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

    let mut tests: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for m in mutants {
        tests.entry(m.tested_by()).or_default().push(m.test_filter);
    }

    // 1. Build the unmutated code, and with it the dependencies that the workers share, and verify it.
    let t_base = Instant::now();
    thread::scope(|scope| {
        if let Some(ref vp) = verus_path {
            let (seed_sys, seed_verus_target) = (&seed_sys, &seed_verus_target);
            scope.spawn(move || {
                fs::create_dir_all(seed_verus_target).unwrap();
                let (v_ok, v_out) = run_verus_verify(seed_sys, seed_verus_target, vp, Duration::MAX)
                    .expect("failed to run baseline cargo verus verify");
                assert!(
                    v_ok == Some(true)
                        && v_out.contains("Checking rules ")
                        && parse_verus_errors(&v_out) == Some(0),
                    "baseline Verus verification did not pass with 0 errors:\n{}",
                    tail_snippet(&v_out, 1200)
                );
            });
        }
        fs::create_dir_all(&seed_target).unwrap();
        for package in tests.keys() {
            let (built, out) =
                run_cargo_test(&seed_sys, &seed_target, package, &[], &seeds, Duration::MAX)
                    .expect("failed to run cargo test");
            assert!(
                built == Some(true) && out.contains(&format!("Compiling {package} ")),
                "{package} does not build without any mutant:\n{}",
                tail_snippet(&out, 1200)
            );
        }
    });
    let verified = if verus_path.is_some() { " and verified (0 errors)" } else { "" };
    eprintln!("unmutated code built{verified} ({:.1}s)", t_base.elapsed().as_secs_f64());

    // 2. Mutants, on a bounded pool of workers. Those whose tests are in their own file go together.
    let mut together: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    let mut batches: Vec<Vec<usize>> = Vec::new();
    for (idx, m) in mutants.iter().enumerate() {
        match own_module(m) {
            Some(_) => together.entry(m.file).or_default().push(idx),
            None => batches.push(vec![idx]),
        }
    }
    batches.extend(together.into_values());
    // What takes longest goes first: large batches, and mutants of `rules`, which are verified too.
    batches.sort_by_key(|b| (b.len() == 1, mutants[b[0]].package() != "rules"));
    let workers = mutant_jobs(batches.len());
    let queue: Mutex<VecDeque<Vec<usize>>> = Mutex::new(batches.into());
    let outcomes: Mutex<Vec<(usize, Outcome)>> = Mutex::new(Vec::with_capacity(mutants.len()));

    let clone_turn = Mutex::new(());
    thread::scope(|scope| {
        // Without this, a test that fails anyway would look like it had caught something.
        scope.spawn(|| {
            for (package, filters) in &tests {
                let (passed, out) =
                    run_cargo_test(&seed_sys, &seed_target, package, filters, &seeds, Duration::MAX)
                        .expect("failed to run cargo test");
                assert!(
                    passed == Some(true),
                    "tests of {package} fail without any mutant:\n{}",
                    tail_snippet(&out, 1200)
                );
            }
            eprintln!("unmutated code passes its tests ({:.1}s)", t_base.elapsed().as_secs_f64());
        });
        for worker_id in 0..workers {
            let (queue, clone_turn, outcomes, originals) =
                (&queue, &clone_turn, &outcomes, &originals);
            let (seed_sys, seed_target, seed_verus_target) =
                (&seed_sys, &seed_target, &seed_verus_target);
            let dir = root.path().join(format!("workers/w{worker_id}"));
            let w = Workspace {
                sources: dir.join("system"),
                target: dir.join("target"),
                verus_target: dir.join("verus-target"),
                seeds: &seeds,
                verus_path: verus_path.as_ref(),
            };

            scope.spawn(move || {
                // One at a time: APFS clones of the same files contend badly in the kernel.
                let cloning = clone_turn.lock().unwrap();
                copy_dir_recursive(seed_sys, &w.sources)
                    .expect("worker failed to copy seed sources");
                link_target_from_seed(seed_target, &w.target, "release")
                    .expect("worker failed to link seed target");
                remove_cargo_locks(&w.target);
                if w.verus_path.is_some() {
                    link_target_from_seed(seed_verus_target, &w.verus_target, "debug")
                        .expect("worker failed to link seed verus target");
                    remove_cargo_locks(&w.verus_target);
                }
                drop(cloning);

                // Rebuilt from the original source before the next mutant is tried.
                let mut last_mutated = "rules";
                loop {
                    let next = queue.lock().unwrap().pop_front();
                    let Some(batch) = next else { break };
                    let t0 = Instant::now();
                    let planted: Vec<&Mutant> = batch.iter().map(|&idx| &mutants[idx]).collect();
                    let m = planted[0];
                    let rebuild = [last_mutated, m.package(), m.tested_by()].map(|p| format!("{p}-"));
                    let rebuild = rebuild.each_ref().map(String::as_str);
                    purge_pkg_fingerprints(&w.target, "release", &rebuild);
                    last_mutated = m.package();

                    let judged = match own_module(m) {
                        Some(module) => try_together(&planted, module, &w, &originals[m.file]),
                        None => vec![try_alone(m, &w, &originals[m.file])],
                    };
                    let elapsed_secs = t0.elapsed().as_secs_f64() / batch.len() as f64;
                    let judged = judged.into_iter().map(|(status, detail)| Outcome { status, detail, elapsed_secs });
                    outcomes.lock().unwrap().extend(batch.iter().copied().zip(judged));
                }
            });
        }
    });

    let mut results = outcomes.into_inner().unwrap();
    results.sort_by_key(|(idx, _)| *idx);
    assert_eq!(results.len(), mutants.len(), "a mutant was not judged");
    results.into_iter().map(|(_, r)| r).collect()
}

/// Mutants the suite must not call rejected, with what it must say instead.
fn self_checks() -> [(Mutant, &'static str); 3] {
    let done = "None if !waiting => Next::Done,";
    let r10 = *RUNNER_MUTANTS.iter().find(|m| m.id == "R10").unwrap();
    assert_eq!(r10.real, done);
    let no_op = Mutant { id: "S1", desc: "changes nothing", wrong: "None if !(waiting) => Next::Done,", ..r10 };
    let wrong_reason = Mutant { id: "S2", desc: "expects another reason", expected_reason: "created twice", ..r10 };
    // This filter doesn't name the module, so it is built alone and doesn't take the others with it.
    let no_build = Mutant {
        id: "S3",
        desc: "does not compile",
        test_filter: "every_history_of_a_small_plan",
        wrong: "None if !waiting => Next::Finished,",
        ..r10
    };
    [(no_op, "ACCEPTED"), (wrong_reason, "WRONG REASON"), (no_build, "COMPILE ERROR")]
}

const BOARD_RULES: &str = "crates/rules/src/board.rs";
const BOARD_PRIM: &str = "crates/primitives/src/board.rs";
const BOARD_ENG: &str = "crates/engine/src/board.rs";

const HUMAN: &str = "crates/host/src/human.rs";
const BOARD_HOST: &str = "crates/host/src/board_host.rs";
const AGENT: &str = "crates/host/src/agent.rs";
const GUEST: &str = "crates/guest/src/guest.rs";

const BOARD_MUTANTS: &[Mutant] = &[
    Mutant {
        id: "B1",
        desc: "rules::board::BoardCore::call_post accepts non-owner channel post",
        file: BOARD_RULES,
        test_filter: "sim::board_sim::board_mutant_guard_invariants",
        expected_reason: "wrong_origin",
        real: "                let ch = self.channels[channel];\n                if ch.from != member {",
        wrong: "                let ch = self.channels[channel];\n                if false && ch.from != member {",
        verus_target: true,
        expected_verus_obligations: &["precondition not satisfied", "postcondition not satisfied"],
        ..PLAIN
    },
    Mutant {
        id: "B2",
        desc: "rules::board::BoardCore::can_admit_call ignores attempt epoch binding",
        file: BOARD_RULES,
        test_filter: "sim::board_sim::board_mutant_guard_invariants",
        expected_reason: "wrong_origin",
        real: "    pub fn can_admit_call(&self, attempt: u64, member: usize) -> (ok: bool)\n        requires\n            self.wf(),\n        ensures\n            ok == self.can_admit_call_spec(attempt, member),\n    {\n        attempt == self.attempt",
        wrong: "    pub fn can_admit_call(&self, attempt: u64, member: usize) -> (ok: bool)\n        requires\n            self.wf(),\n        ensures\n            ok == self.can_admit_call_spec(attempt, member),\n    {\n        true",
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
        ..PLAIN
    },
    Mutant {
        id: "B3",
        desc: "rules::board::BoardCore::call_post skips (member, key) deduplication",
        file: BOARD_RULES,
        test_filter: "sim::board_sim::board_mutant_guard_invariants",
        expected_reason: "duplicate_publication",
        real: "        } else if let Some(existing_idx) = self.find_pub_by_key(member, key) {",
        wrong: "        } else if let Some(existing_idx) = Option::<usize>::None {",
        verus_target: true,
        expected_verus_obligations: &["precondition not satisfied", "postcondition not satisfied"],
        ..PLAIN
    },
    Mutant {
        id: "B4",
        desc: "rules::board::BoardCore::finish(Ok) advances F to moving head P instead of pinned G",
        file: BOARD_RULES,
        test_filter: "lockstep::board_602_exhaustive_schedule_gate",
        expected_reason: "skipped_cut",
        real: "        let next_state = if all_ok {\n            MemberRuntime {\n                active_turn: 0,\n                issued_mask: 0,\n                finished_p: mr.granted_p,\n                ..mr\n            }",
        wrong: "        let next_state = if all_ok {\n            let head_p = self.visible_count(member, u64::MAX);\n            MemberRuntime {\n                active_turn: 0,\n                issued_mask: 0,\n                finished_p: head_p,\n                ..mr\n            }",
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
        ..PLAIN
    },
    Mutant {
        id: "B5",
        desc: "rules::board::BoardCore::has_wake_after wakes on passive to_mask instead of wake_mask",
        file: BOARD_RULES,
        test_filter: "sim::board_sim::board_mutant_guard_invariants",
        expected_reason: "hidden_wake",
        real: "                if idx_now >= after_local && has_bit(p.wake_mask, member) {",
        wrong: "                if idx_now >= after_local && has_bit(p.to_mask, member) {",
        verus_target: true,
        expected_verus_obligations: &["invariant not satisfied"],
        ..PLAIN
    },
    Mutant {
        id: "B6",
        desc: "rules::board::BoardCore::call_get allows fetching future publication past pinned G",
        file: BOARD_RULES,
        test_filter: "sim::board_sim::board_mutant_guard_invariants",
        expected_reason: "future_delivery",
        real: "            if local_index == 0 || local_index > eff_g {\n                GetResult::Err(BoardError::Invalid)\n            } else {\n                match self.find_visible_nth(member, eff_cut, local_index) {",
        wrong: "            let eff_cut = u64::MAX;\n            let eff_g = self.visible_count(member, eff_cut);\n            if local_index == 0 || local_index > eff_g {\n                GetResult::Err(BoardError::Invalid)\n            } else {\n                match self.find_visible_nth(member, eff_cut, local_index) {",
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
        ..PLAIN
    },
    Mutant {
        id: "B7",
        desc: "rules::board::BoardCore::finish(Fail) erroneously advances F to G",
        file: BOARD_RULES,
        test_filter: "sim::board_sim::board_mutant_guard_invariants",
        expected_reason: "skipped_cut",
        real: "        } else {\n            MemberRuntime {\n                active_turn: 0,\n                issued_mask: 0,\n                retired: true,\n                finished_p: mr.finished_p,\n                ..mr\n            }\n        };",
        wrong: "        } else {\n            MemberRuntime {\n                active_turn: 0,\n                issued_mask: 0,\n                retired: true,\n                finished_p: mr.granted_p,\n                ..mr\n            }\n        };",
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
        ..PLAIN
    },
    Mutant {
        id: "B8",
        desc: "rules::board::BoardCore::issue allows issuing the same local agent twice",
        file: BOARD_RULES,
        test_filter: "sim::board_sim::board_mutant_guard_invariants",
        expected_reason: "duplicate_issue",
        real: "        if !has_bit(expected, agent) || has_bit(mr.issued_mask, agent) {",
        wrong: "        if !has_bit(expected, agent) {",
        verus_target: true,
        expected_verus_obligations: &["precondition not satisfied"],
        ..PLAIN
    },
    Mutant {
        id: "B9",
        desc: "rules::board::BoardCore::can_admit_call admits calls after Close",
        file: BOARD_RULES,
        test_filter: "sim::board_sim::board_mutant_guard_invariants",
        expected_reason: "post_after_close",
        real: "        attempt == self.attempt\n            && !self.closed\n            && member < self.members.len()",
        wrong: "        attempt == self.attempt\n            && true\n            && member < self.members.len()",
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
        ..PLAIN
    },
    Mutant {
        id: "B10",
        desc: "rules::board::BoardCore::call_post retry fails to debit call credit",
        file: BOARD_RULES,
        test_filter: "sim::board_sim::board_mutant_guard_invariants",
        expected_reason: "credit_created",
        real: "        if let Some(outcome) = non_fresh {\n            self.commit_call_no_pub(member);\n            return Some(outcome);\n        }",
        wrong: "        if let Some(outcome) = non_fresh {\n            self.wal_seq = self.wal_seq + 1;\n            return Some(outcome);\n        }",
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
        ..PLAIN
    },
    Mutant {
        id: "B11",
        desc: "engine::board::BoardWal mutates core before WAL append_and_sync",
        file: BOARD_ENG,
        test_filter: "board::tests::board_wal_commit_replay",
        expected_reason: "ack_not_durable",
        real: "        // 3. Append & fsync WAL record BEFORE committing prospective core state!\n        let (seq, _) = self.append_encoded_line(&encoded_line, encoded_hash)?;\n        if is_read_or_get {\n            self.member_read_wal_bytes[m_idx] =\n                self.member_read_wal_bytes[m_idx].saturating_add(read_charge);\n        }\n        self.core = prospective;\n        self.pub_labels = next_labels;",
        wrong: "        // 3. B11: mutated live core before WAL append!\n        self.core = prospective;\n        self.pub_labels = next_labels;\n        let (seq, _) = self.append_encoded_line(&encoded_line, encoded_hash)?;",
        ..PLAIN
    },
    Mutant {
        id: "B12",
        desc: "engine::board::BoardFold::fold_line skips CAS object verification",
        file: BOARD_ENG,
        test_filter: "board::tests::board_wal_commit_replay",
        expected_reason: "unrooted_evidence",
        real: "        // Verify every referenced CAS object exists and matches its exact digest & size!\n        for blob in ev.referenced_blobs() {",
        wrong: "        // B12: skipped CAS verification\n        for blob in Vec::<BlobRef>::new() {",
        ..PLAIN
    },
    Mutant {
        id: "B13",
        desc: "primitives::board::parse_strict_json accepts duplicate object keys",
        file: BOARD_PRIM,
        test_filter: "board::tests::strict_json_rejects_duplicate_keys",
        expected_reason: "duplicate key",
        real: "            if !seen.insert(key.clone()) {\n                return Err(invalid_data_error(format!(\n                    \"duplicate key '{key}' in JSON object\"\n                )));\n            }",
        wrong: "            let _ = seen.insert(key.clone());",
        ..PLAIN
    },
    Mutant {
        id: "B14",
        desc: "engine::board::eval_call_on_core exposes global wal_pos instead of dense local index",
        file: BOARD_ENG,
        test_filter: "board::tests::board_wal_commit_replay",
        expected_reason: "projection_leak",
        real: "                        json_entries.push(ReadEntryJson {\n                            i: e.local_index,\n                            from: from_name,",
        wrong: "                        json_entries.push(ReadEntryJson {\n                            i: core.get_pub((e.local_index - 1) as usize).wal_pos,\n                            from: from_name,",
        ..PLAIN
    },
    // Opus 2.2 Verus contract mutants (B15..B20) + post-reserve (B21):
    Mutant {
        id: "B15",
        desc: "rules::board::BoardCore::call_post bypasses channel allowlist check",
        file: BOARD_RULES,
        test_filter: "sim::board_sim::board_mutant_guard_invariants",
        expected_reason: "allowlist_bypass",
        real: "                } else if !self.allowlist_contains(ch, body_hash) {",
        wrong: "                } else if false && !self.allowlist_contains(ch, body_hash) {",
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
        ..PLAIN
    },
    Mutant {
        id: "B16",
        desc: "rules::board::BoardCore::commit_fresh_post broadcasts to all members instead of ch.to_mask",
        file: BOARD_RULES,
        test_filter: "sim::board_sim::board_mutant_guard_invariants",
        expected_reason: "authority_widened",
        real: "            to_mask: ch.to_mask,\n            wake_mask: ch.wake_mask,",
        wrong: "            to_mask: u32::MAX,\n            wake_mask: ch.wake_mask,",
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
        ..PLAIN
    },
    Mutant {
        id: "B17",
        desc: "rules::board::BoardCore::commit_fresh_post zeroes wake_mask so posts never wake anyone",
        file: BOARD_RULES,
        test_filter: "sim::board_sim::board_mutant_guard_invariants",
        expected_reason: "missing_wake",
        real: "            to_mask: ch.to_mask,\n            wake_mask: ch.wake_mask,",
        wrong: "            to_mask: ch.to_mask,\n            wake_mask: 0u32,",
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
        ..PLAIN
    },
    Mutant {
        id: "B18",
        desc: "rules::board::BoardCore::call_read drops all entries and always returns empty Vec",
        file: BOARD_RULES,
        test_filter: "sim::board_sim::board_mutant_guard_invariants",
        expected_reason: "incomplete_view",
        real: "                ReadResult::Ok {\n                    turn: mr.active_turn,\n                    visible_total,\n                    entries,\n                }",
        wrong: "                ReadResult::Ok {\n                    turn: mr.active_turn,\n                    visible_total,\n                    entries: Vec::new(),\n                }",
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
        ..PLAIN
    },
    Mutant {
        id: "B19",
        desc: "rules::board::BoardCore::call_post turns an exact retry into Conflict",
        file: BOARD_RULES,
        test_filter: "sim::board_sim::board_mutant_guard_invariants",
        expected_reason: "false_conflict",
        real: "            if same {\n                Some(PostResult::Retry { key, pub_index: existing_idx })\n            } else {\n                Some(PostResult::Err(BoardError::Conflict))\n            }",
        wrong: "            if false && same {\n                Some(PostResult::Retry { key, pub_index: existing_idx })\n            } else {\n                Some(PostResult::Err(BoardError::Conflict))\n            }",
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
        ..PLAIN
    },
    Mutant {
        id: "B20",
        desc: "rules::board::BoardCore::call_post accepts stale turn number in KvmLive",
        file: BOARD_RULES,
        test_filter: "sim::board_sim::board_mutant_guard_invariants",
        expected_reason: "stale_turn",
        real: "                BoardMode::KvmLive => turn == mr.active_turn,",
        wrong: "                BoardMode::KvmLive => true,",
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
        ..PLAIN
    },
    Mutant {
        id: "B21",
        desc: "rules::board::BoardCore::can_admit_read_or_get ignores post-reserve floor",
        file: BOARD_RULES,
        test_filter: "sim::board_sim::board_mutant_guard_invariants",
        expected_reason: "post_reserve",
        real: "        self.can_admit_call(attempt, member) && !self.is_read_reserved_for_posts(member)",
        wrong: "        self.can_admit_call(attempt, member)",
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
        ..PLAIN
    },
    // Astra P0/P1 engine & watch durability/trust mutants (B22..B25):
    Mutant {
        id: "B22",
        desc: "engine::board::check_board_watch_locked checks ready before closed",
        file: BOARD_ENG,
        test_filter: "board::tests::board_wal_quarantine_failure",
        expected_reason: "closed_ready",
        real: "    // Terminal closure ALWAYS takes priority over unread items!\n    if out.core.is_closed() {\n        return Ok(WatchState::Closed { visible_total });\n    }",
        wrong: "    if out.core.has_wake_after(m_idx, after_local, u64::MAX) {\n        return Ok(WatchState::Ready { visible_total });\n    }\n    if out.core.is_closed() {\n        return Ok(WatchState::Closed { visible_total });\n    }",
        ..PLAIN
    },
    Mutant {
        id: "B23",
        desc: "engine::board::check_board_watch_locked ignores quarantine failure and truncates WAL",
        file: BOARD_ENG,
        test_filter: "board::tests::board_wal_quarantine_failure",
        expected_reason: "tail_lost",
        real: "        if let Some(dir) = quarantine_dir {\n            persist_quarantine_tail(dir, fold.good_offset, &truncated_tail)?;\n        }\n        store.truncate_and_sync(fold.good_offset)?;",
        wrong: "        if let Some(dir) = quarantine_dir {\n            let _ = persist_quarantine_tail(dir, fold.good_offset, &truncated_tail);\n        }\n        store.truncate_and_sync(fold.good_offset)?;",
        ..PLAIN
    },
    Mutant {
        id: "B24",
        desc: "engine::board::check_board_watch_locked skips clean-prefix sync before reporting ready",
        file: BOARD_ENG,
        test_filter: "board::tests::board_wal_quarantine_failure",
        expected_reason: "dirty_ready",
        real: "    } else {\n        store.sync_only()?;\n    }\n\n    let &m_idx = out",
        wrong: "    } else {\n        // skipped sync_only\n    }\n\n    let &m_idx = out",
        ..PLAIN
    },
    Mutant {
        id: "B25",
        desc: "engine::board::check_board_watch_locked omits local-trust gate before repair",
        file: BOARD_ENG,
        test_filter: "board::tests::board_wal_quarantine_failure",
        expected_reason: "trust_mismatch",
        real: "    if out.config.mode != BoardMode::LocalCooperative {\n        return Err(invalid_data_error(format!(\n            \"trust_mismatch: watch requires LocalCooperative mode, got {:?}\",\n            out.config.mode\n        )));\n    }",
        wrong: "    if false && out.config.mode != BoardMode::LocalCooperative {\n        return Err(invalid_data_error(\"trust_mismatch\"));\n    }",
        ..PLAIN
    },
    Mutant {
        id: "B26",
        desc: "rules::board::BoardCore::call_post returns Unavailable instead of Conflict on mismatched key",
        file: BOARD_RULES,
        test_filter: "sim::board_sim::board_mutant_guard_invariants",
        expected_reason: "conflict_code",
        real: "            if same {\n                Some(PostResult::Retry { key, pub_index: existing_idx })\n            } else {\n                Some(PostResult::Err(BoardError::Conflict))\n            }",
        wrong: "            if same {\n                Some(PostResult::Retry { key, pub_index: existing_idx })\n            } else {\n                Some(PostResult::Err(BoardError::Unavailable))\n            }",
        verus_target: true,
        expected_verus_obligations: &["postcondition not satisfied"],
        ..PLAIN
    },
    Mutant {
        id: "B27",
        desc: "engine::board::BoardWal omits per-member read WAL budget allowing >128 MiB unrecoverable WAL",
        file: BOARD_ENG,
        test_filter: "board::tests::board_wal_size_envelope",
        expected_reason: "wal_envelope",
        real: "        let read_charge = if is_read_or_get {\n            let charge = normalized_read_wal_charge(self.next_seq, encoded_line.len());\n            let per_member_read_budget = READ_WAL_POOL_BYTES / (self.spec.members.len() as u64);\n            if self.core.max_calls_per_member() != u64::MAX && self.member_read_wal_bytes[m_idx].saturating_add(charge) > per_member_read_budget {\n                return Self::non_wal_error_dispatch(BoardErrorCode::Exhausted);\n            }\n            charge\n        } else {\n            0\n        };",
        wrong: "        let read_charge = if false && is_read_or_get {\n            let _ = READ_WAL_POOL_BYTES;\n            0\n        } else {\n            0\n        };",
        ..PLAIN
    },
    // Streaming fold, head start and fast decoder (B28..B35):
    Mutant {
        id: "B28",
        desc: "engine::board::BoardFold::catch_up keeps a head start taken from another history",
        file: BOARD_ENG,
        test_filter: "board::tests::head_start_on_another_history",
        expected_reason: "stale_prefix",
        real: "        if !self.is_prefix_of(store)? {",
        wrong: "        if false && !self.is_prefix_of(store)? {",
        ..PLAIN
    },
    Mutant {
        id: "B29",
        desc: "engine::board::BoardFold::advance keeps a half-applied state after an error",
        file: BOARD_ENG,
        test_filter: "board::tests::failed_head_start",
        expected_reason: "half_folded",
        real: "        if res.is_err() {\n            *self = Self::default();",
        wrong: "        if false && res.is_err() {\n            *self = Self::default();",
        ..PLAIN
    },
    Mutant {
        id: "B30",
        desc: "engine::board::BoardFold::fold_line takes a checked digest at any claimed size",
        file: BOARD_ENG,
        test_filter: "board::tests::records_with_a_right_hash",
        expected_reason: "unrooted_evidence",
        real: "if self.verified_objects.contains(&(blob.sha256, blob.bytes)) {",
        wrong: "if self.verified_objects.iter().any(|(sha256, _)| *sha256 == blob.sha256) {",
        ..PLAIN
    },
    Mutant {
        id: "B31",
        desc: "primitives::board::decode_canonical_call accepts numbers with leading zeros",
        file: BOARD_PRIM,
        test_filter: "board::tests::fast_decoder_takes_every_call",
        expected_reason: "fast_path_unsound",
        real: "if digits.len() > 1 && digits.starts_with('0') {",
        wrong: "if false && digits.starts_with('0') {",
        ..PLAIN
    },
    Mutant {
        id: "B32",
        desc: "primitives::board::decode_canonical_call accepts a header that is not lowercase hex",
        file: BOARD_PRIM,
        test_filter: "board::tests::fast_decoder_takes_every_call",
        expected_reason: "fast_path_unsound",
        real: "if !all_hex || !hex.len()",
        wrong: "if (false && !all_hex) || !hex.len()",
        ..PLAIN
    },
    Mutant {
        id: "B33",
        desc: "engine::board::BoardFold::fold_line does not compare the recorded reply header",
        file: BOARD_ENG,
        test_filter: "board::tests::records_with_a_right_hash",
        expected_reason: "forged_reply",
        real: "|| !hex_encodes(&rec_rep.header_hex, &derived_rep.header)",
        wrong: "|| (false && !hex_encodes(&rec_rep.header_hex, &derived_rep.header))",
        ..PLAIN
    },
    Mutant {
        id: "B34",
        desc: "engine::board::BoardFold::fold_line trusts the hash a fast-decoded record claims",
        file: BOARD_ENG,
        test_filter: "board::tests::records_with_a_right_hash",
        expected_reason: "chain_break",
        real: "let computed = self.check_chain(rec.seq, &rec.prev, &rec.hash, rec.ev)?;",
        wrong: "let computed = rec.hash;",
        ..PLAIN
    },
    Mutant {
        id: "B35",
        desc: "engine::board::BoardFold::advance has no bound on an unfinished record",
        file: BOARD_ENG,
        test_filter: "board::tests::fold_keeps_the_record_bound",
        expected_reason: "record_bound",
        real: "if held > MAX_BOARD_WAL_RECORD_BYTES {",
        wrong: "if false && held > MAX_BOARD_WAL_RECORD_BYTES {",
        ..PLAIN
    },
    Mutant {
        id: "B36",
        desc: "engine::board::prelock_head_start opens objects/ before checking expected_mode",
        file: BOARD_ENG,
        test_filter: "board::tests::pre_trust_gate_never_opens_or_reads_objects",
        expected_reason: "trust_mismatch",
        real: "    if already_ok {\n        if let Ok(objects) = open_objects() {",
        wrong: "    if true || already_ok {\n        if let Ok(objects) = open_objects() {",
        ..PLAIN
    },
    Mutant {
        id: "B37",
        desc: "accept a foreign owner at equal group and attempt",
        file: RUN_PLAN,
        test_filter: "run_plan::machine_tests::board_recovery_requires_exact_owner",
        expected_reason: "adopted foreign live board",
        real: "&& owned_member_runs(&Path::new(LAB_STATE_ROOT).join(\"runs\"), runs, owner)?",
        wrong: "&& true",
        ..PLAIN
    },
    Mutant {
        id: "B38",
        desc: "recover idle VM death as normal convergence",
        file: RUN_PLAN,
        test_filter: "run_plan::machine_tests::idle_death_survives",
        expected_reason: "idle death forgotten after final Finish",
        real: "st.draining_failure |= failure_marker.try_exists()?;",
        wrong: "st.draining_failure |= false;",
        ..PLAIN
    },
    Mutant {
        id: "B39",
        desc: "remove the runtime marker when rollback stop fails",
        file: LAB,
        test_filter: "computer::machine_tests::failed_rollback_keeps",
        expected_reason: "failed rollback lost runtime marker",
        real: "    exec_checked(\"systemctl\", [\"stop\", &format!(\"computer@{run}\")])?;\n    let _ = record_cgroup_usage(run);",
        wrong: "    exec_checked(\"systemctl\", [\"stop\", &format!(\"computer@{run}\")]).inspect_err(|_| {\n        let _ = fs::remove_dir_all(Path::new(LAB_RUNTIME_ROOT).join(run));\n    })?;\n    let _ = record_cgroup_usage(run);",
        ..PLAIN
    },
    Mutant {
        id: "B40",
        desc: "continue recovered Issue or Close after sync error",
        file: BOARD_ENG,
        test_filter: "board::tests::board_wal_commit_replay_and",
        expected_reason: "recovered Issue or Close escaped failed sync",
        real: "            store.sync_only()?;\n        }\n        let poisoned",
        wrong: "            let _ = store.sync_only();\n        }\n        let poisoned",
        ..PLAIN
    },
    Mutant {
        id: "B41",
        desc: "charge a retry for an interrupted bound pre-Open launch",
        file: ENGINE,
        test_filter: "run_plan::machine_tests::bound_pre_open_loss",
        expected_reason: "W2b charged a retry",
        real: "} else if snap.pre_open.contains(&(node, attempt))",
        wrong: "} else if false",
        ..PLAIN
    },
    Mutant {
        id: "B42",
        desc: "tag a stale snapshot with a post-unlock WAL stat",
        file: RUN_PLAN,
        test_filter: "run_plan::tests::cached_inspect_invalidates",
        expected_reason: "cached inspect lost a post after unlock",
        real: "let stamp = &snapshot[\"wal_stamp\"];",
        wrong: "let stamp = &json!(wal_stamp(&wal.symlink_metadata()?));",
        ..PLAIN
    },
    Mutant {
        id: "B43",
        desc: "unlink an already dispatched prompt on ambiguous failure, permitting reissue",
        file: LAB,
        test_filter: "run_plan::machine_tests::ambiguous_dispatch",
        expected_reason: "ambiguous dispatch launched twice",
        real: "    prompt_guard.disarm();\n    jsonl_guard.disarm();\n    exec_checked(\"systemd-run\", &args)",
        wrong: "    exec_checked(\"systemd-run\", &args)?;\n    prompt_guard.disarm();\n    jsonl_guard.disarm();\n    Ok(())",
        ..PLAIN
    },
    Mutant {
        id: "B44",
        desc: "drop the turn while decoding guest commands",
        file: GUEST,
        test_filter: "guest::tests::parse_command_request_validates",
        expected_reason: "guest lost board turn",
        real: "        timeout,\n        board_turn,\n    })",
        wrong: "        timeout,\n        board_turn: None,\n    })",
        ..PLAIN
    },
    Mutant {
        id: "B44claude",
        desc: "drop the turn from Claude MCP",
        file: AGENT,
        test_filter: "agent::tests::board_turn_env_and_execute_args_round_trip_for_all_clis",
        expected_reason: "claude lost board turn",
        real: "\"args\": cfg.execute_args(),\n            }",
        wrong: "\"args\": AgentConfig { board_turn: None, ..cfg.clone() }.execute_args(),\n            }",
        ..PLAIN
    },
    Mutant {
        id: "B44agy",
        desc: "drop the turn from agy MCP",
        file: AGENT,
        test_filter: "agent::tests::board_turn_env_and_execute_args_round_trip_for_all_clis",
        expected_reason: "agy lost board turn",
        real: "\"args\": cfg.execute_args(),\n                \"tools\":",
        wrong: "\"args\": AgentConfig { board_turn: None, ..cfg.clone() }.execute_args(),\n                \"tools\":",
        ..PLAIN
    },
    Mutant {
        id: "B44codex",
        desc: "drop the turn from Codex MCP",
        file: AGENT,
        test_filter: "agent::tests::board_turn_env_and_execute_args_round_trip_for_all_clis",
        expected_reason: "codex lost board turn",
        real: "serde_json::to_string(&cfg.execute_args())?",
        wrong: "serde_json::to_string(&AgentConfig { board_turn: None, ..cfg.clone() }.execute_args())?",
        ..PLAIN
    },
    Mutant {
        id: "B44inkling",
        desc: "drop the turn from Inkling execution",
        file: AGENT,
        test_filter: "agent::tests::inkling_agent_loop_forwards",
        expected_reason: "run_inkling_agent_loop must forward cfg.board_turn",
        real: "agent, vsock, args, false, cfg.board_turn)",
        wrong: "agent, vsock, args, false, None)",
        ..PLAIN
    },
    Mutant {
        id: "B44shell",
        desc: "drop the turn from shell execution",
        file: AGENT,
        test_filter: "agent::tests::board_turn_env_and_execute_args_round_trip_for_all_clis",
        expected_reason: "shell lost board turn",
        real: "let mut args = self.execute_args();",
        wrong: "let mut args = Self { board_turn: None, ..self.clone() }.execute_args();",
        ..PLAIN
    },
    Mutant {
        id: "B45",
        desc: "treat a truncated body as a complete frame",
        file: BOARD_HOST,
        test_filter: "board_host::tests::board_serve_truncated",
        expected_reason: "truncated frame received a reply",
        real: "body.truncate(MAX_BODY_BYTES as usize);\n            WireReadOutcome::Disconnected { header, body }",
        wrong: "body.truncate(MAX_BODY_BYTES as usize);\n            WireReadOutcome::Frame { header, body }",
        ..PLAIN
    },
    Mutant {
        id: "B46",
        desc: "hold the WAL lock while writing a reply",
        file: BOARD_HOST,
        test_filter: "board_host::tests::board_serve_drops_flock",
        expected_reason: "flock on board.wal must be dropped BEFORE writing reply bytes",
        real: "let res = wal.handle_wire_frame(&cfg.member, &header, &body);",
        wrong: "let res = wal.handle_wire_frame(&cfg.member, &header, &body);\n                    if let Ok(d) = &res {\n                        before_reply();\n                        return write_reply_bytes(&mut stream, &d.reply_header, &d.reply_body);\n                    }",
        ..PLAIN
    },
    Mutant {
        id: "B47",
        desc: "accept a shorter observed prefix as complete",
        file: COMPUTER,
        test_filter: "run_plan::machine_tests::normal_close_requires_every_prompt",
        expected_reason: "published incomplete member evidence",
        real: "expected.get(a).and_then(Value::as_u64) == Some(reqs.len() as u64)",
        wrong: "true",
        ..PLAIN
    },
    Mutant {
        id: "B48",
        desc: "continue launching agents on the same member after dispatch failure",
        file: RUN_PLAN,
        test_filter: "run_plan::machine_tests::failed_dispatch_stops",
        expected_reason: "issued another agent during drain",
        real: "                                            draining_failure = true;\n                                            break;",
        wrong: "                                            draining_failure = true;\n                                            continue;",
        ..PLAIN
    },
    Mutant {
        id: "B49",
        desc: "release the lifecycle lock before teardown and publication",
        file: RUN_PLAN,
        test_filter: "run_plan::machine_tests::lifecycle_lock_covers",
        expected_reason: "discard overlapped board finalization",
        real: "let _group = computer::board_lifecycle_lock(&board_spec.group16)?;\n        let owner = PlanOwner",
        wrong: "drop(computer::board_lifecycle_lock(&board_spec.group16)?);\n        let owner = PlanOwner",
        ..PLAIN
    },
    Mutant {
        id: "B50",
        desc: "count the host turn as live VM work",
        file: HUMAN,
        test_filter: "board_host::tests::human_routes_and_quiescence",
        expected_reason: "human revived quiescent VMs",
        real: "(0..core.num_members()).filter(|&i| i != h)",
        wrong: "0..core.num_members()",
        ..PLAIN
    },
    Mutant {
        id: "B51",
        desc: "allow unrelated VM work to revive an exhausted DM",
        file: HUMAN,
        test_filter: "board_host::tests::human_only_wakes_with_future_turn",
        expected_reason: "accepted exhausted target",
        real: "peer.completed_turns < core.member_spec(i).max_requests",
        wrong: "peer.completed_turns <= core.member_spec(i).max_requests",
        ..PLAIN
    },
    Mutant {
        id: "B52",
        desc: "skip human channel ownership preflight and burn call credit",
        file: HUMAN,
        test_filter: "board_host::tests::human_routes_and_quiescence",
        expected_reason: "human channel check bypassed",
        real: "if route.from != h {",
        wrong: "if false {",
        ..PLAIN
    },
    Mutant {
        id: "B53",
        desc: "allow VM impersonation via host input",
        file: HUMAN,
        test_filter: "board_host::tests::human_routes_and_quiescence",
        expected_reason: "VM impersonated via host",
        real: ".filter(|_| !wal.bindings().runs.contains_key(member))",
        wrong: ".filter(|_| true)",
        ..PLAIN
    },
    Mutant {
        id: "B54",
        desc: "include hidden traffic in human replay",
        file: HUMAN,
        test_filter: "board_host::tests::human_offline_crash_at_every_refresh_append",
        expected_reason: "private publication entered the feed",
        real: ".filter(|p| has_bit(p.to_mask, h))",
        wrong: ".filter(|_| true)",
        ..PLAIN
    },
    Mutant {
        id: "B55",
        desc: "ignore cancellation and drain during human admission",
        file: HUMAN,
        test_filter: "board_host::tests::human_routes_and_quiescence",
        expected_reason: "cancel fence bypassed",
        real: "if !healthy || core.had_failure() || core.is_closed()",
        wrong: "if core.had_failure() || core.is_closed()",
        ..PLAIN
    },
    Mutant {
        id: "B56",
        desc: "trust an equal group and attempt from another plan",
        file: LAB,
        test_filter: "run_plan::machine_tests::human_route_and_cancel",
        expected_reason: "foreign plan posted",
        real: "|| !crate::run_plan::owned_member_runs(&Path::new(LAB_STATE_ROOT).join(\"runs\"), runs, owner)?",
        wrong: "|| false",
        ..PLAIN
    },
];

#[test]
fn all_mutants_killed() {
    let t_suite = Instant::now();
    let check_verus = env::var("LAB_MUTANTS_VERUS").as_deref() == Ok("1");
    let only = env::var("LAB_MUTANTS_ONLY").unwrap_or_default();
    // B44 selects the guest plus five independently compiled CLI regressions.
    let chosen = |m: &&Mutant| only.is_empty() || only.split(',').any(|id| {
        id == m.id || (id == "B44" && m.id.starts_with("B44"))
    });
    let every = [
        CORE_AND_ENGINE_MUTANTS,
        RECOVERY_MUTANTS,
        JOURNAL_MUTANTS,
        COLLECTOR_MUTANTS,
        HOST_MUTANTS,
        RUNNER_MUTANTS,
        BOARD_MUTANTS,
    ]
    .concat();
    let on_a_mac_only = |m: &&Mutant| {
        ["::machine_tests::", "::crash_tests::"].iter().any(|t| m.test_filter.contains(t))
    };
    let testable = |m: &&Mutant| cfg!(target_os = "macos") || !on_a_mac_only(m);
    let mutants: Vec<Mutant> = every.iter().filter(chosen).filter(testable).copied().collect();
    let left_out = every.iter().filter(chosen).count() - mutants.len();
    if left_out > 0 {
        println!("{left_out} mutants left out: their tests run on a Mac only");
    }
    assert!(!mutants.is_empty(), "LAB_MUTANTS_ONLY={only} names no mutant");
    let ids: BTreeSet<&str> = mutants.iter().map(|m| m.id).collect();
    assert_eq!(ids.len(), mutants.len(), "two mutants share an id");

    let checks = self_checks();
    let all: Vec<Mutant> = mutants.iter().copied().chain(checks.map(|(m, _)| m)).collect();
    let outcomes = run_suite(&all, check_verus);
    let (outcomes, check_outcomes) = outcomes.split_at(mutants.len());

    let mut failures = Vec::new();
    let mut rejected = [0usize; PARTS.len()];
    for (part, title) in PARTS.iter().enumerate() {
        eprintln!("-- {title} --");
        for (m, r) in mutants.iter().zip(outcomes).filter(|(m, _)| m.part() == part) {
            eprintln!("{:<18} {:<4} ({:4.1}s)  {}", r.status, m.id, r.elapsed_secs, m.desc);
            if [REJECTED, REJECTED_BY_VERUS_TOO].contains(&r.status) {
                rejected[part] += 1;
            } else {
                eprintln!("    detail: {}", r.detail);
                failures.push(format!("{} [{}]: {} ({})", m.id, r.status, m.desc, r.detail));
            }
        }
    }
    eprintln!("-- the suite itself --");
    for ((m, wanted), r) in checks.iter().zip(check_outcomes) {
        eprintln!("{:<18} {:<4} ({:4.1}s)  {}", r.status, m.id, r.elapsed_secs, m.desc);
        if r.status != *wanted {
            let detail = &r.detail;
            failures.push(format!("{} [{}, not {wanted}]: {} ({detail})", m.id, r.status, m.desc));
        }
    }
    eprintln!("rejected for the intended reason, in {:.1}s:", t_suite.elapsed().as_secs_f64());
    for (part, title) in PARTS.iter().enumerate() {
        let planted = mutants.iter().filter(|m| m.part() == part).count();
        eprintln!("  {}/{planted} in {title}", rejected[part]);
    }

    assert!(
        failures.is_empty(),
        "{} mutant(s) survived or failed for the wrong reason:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
