//! `lab-host` — Linux host control plane, per-computer daemons, agent harness, and plan runner.
//! Multi-call binary: when invoked as `lab` (`argv[0]` basename == `"lab"`), dispatches directly
//! to `lab::dispatch_lab_cli`. Contains ZERO guest (`lab-guest`) or Mac collector (`lab-collect`) code.

mod agent;
mod board_host;
mod computer;
mod daemons;
mod evidence;
mod lab;
mod owner;
mod roots;
mod run_plan;
#[cfg(all(test, target_os = "macos"))]
mod test_machine;

use lab_engine::engine::{persist_plan_json, run_wal_verify};
use lab_primitives::{constants::LAB_STATE_ROOT, io::io_error};
use std::{env, io, path::Path};

const USAGE: &str = "usage: lab-host lab ... | agent | execute [--unbounded] [--board-turn N] RUN AGENT SOCKET LOG ABOUT | board-serve RUN | board-op ... | share SOCKET DIR | queue DIR | receive FILE | sync SOCKET | copy SOCKET FROM TO | halt SOCKET | keep | run PLAN | wal-verify PLAN WAL | create | status";

extern "C" fn exit_clean_on_signal(_sig: libc::c_int) {
    // SAFETY: `_exit` is async-signal-safe; used when PID 1 of a `PrivatePIDs=yes` daemon stops.
    unsafe { libc::_exit(0) };
}

extern "C" fn exit_terminated_on_signal(sig: libc::c_int) {
    // SAFETY: `_exit` is async-signal-safe; avoids running `AgentExitGuard` as success when killed.
    unsafe { libc::_exit(128 + sig) };
}

/// In Linux, PID 1 of a `PrivatePIDs=yes` namespace ignores default `SIGTERM`/`SIGINT` unless a
/// handler is explicitly installed; install one so `systemctl stop` completes immediately instead
/// of waiting 90s for systemd's `stop-sigterm` timeout.
fn install_pid1_signal_handlers(clean_exit: bool) {
    // SAFETY: `getpid` and `sigaction` with async-signal-safe handlers are sound.
    unsafe {
        if libc::getpid() != 1 {
            return;
        }
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = if clean_exit {
            exit_clean_on_signal as *const () as usize
        } else {
            exit_terminated_on_signal as *const () as usize
        };
        libc::sigemptyset(&mut sa.sa_mask);
        sa.sa_flags = 0;
        libc::sigaction(libc::SIGTERM, &sa, std::ptr::null_mut());
        libc::sigaction(libc::SIGINT, &sa, std::ptr::null_mut());
    }
}

fn main() {
    let mut raw_args = env::args();
    let argv0 = raw_args.next().unwrap_or_default();
    let args: Vec<String> = raw_args.collect();
    let is_lab = Path::new(&argv0).file_name().and_then(|n| n.to_str()) == Some("lab");

    let result = if is_lab {
        lab::dispatch_lab_cli(&args)
    } else {
        let words: Vec<&str> = args.iter().map(String::as_str).collect();
        match &words[..] {
            ["lab", ..] => lab::dispatch_lab_cli(&args[1..]),
            ["agent"] => {
                install_pid1_signal_handlers(false);
                agent::run_agent()
            }
            ["execute", rest @ ..] => daemons::parse_execute_cli_args(rest).and_then(|p| {
                daemons::serve_mcp_execute_tool(
                    p.run,
                    p.agent,
                    p.socket,
                    p.log,
                    p.about,
                    p.allow_unbounded,
                    p.board_turn,
                )
            }),
            ["board-serve", run] => {
                install_pid1_signal_handlers(true);
                board_host::run_board_serve(run)
            }
            ["board-op", rest @ ..] => board_host::run_board_op(rest),
            ["share", socket, dir] => {
                install_pid1_signal_handlers(true);
                daemons::stream_conversations_to_guest(socket, dir)
            }
            ["queue", dir] => {
                install_pid1_signal_handlers(true);
                daemons::serve_inkling_job_queue(dir)
            }
            ["receive", file] => {
                install_pid1_signal_handlers(true);
                daemons::receive_kernel_trace(file)
            }
            ["sync", socket] => daemons::sync_guest_work_disk(socket),
            ["copy", socket, from, to] => daemons::copy_quiesced_run(socket, from, to),
            ["halt", socket] => daemons::request_guest_halt(socket),
            ["keep"] => persist_plan_json(&Path::new(LAB_STATE_ROOT).join("plans"), io::stdin())
                .map(|name| println!("{name}")),
            ["run", plan] => run_plan::run_plan(plan),
            ["wal-verify", plan, wal] => run_wal_verify(plan, wal),
            ["create"] => computer::create_run(io::stdin()).map(|run| println!("{run}")),
            ["status"] => computer::collect_runs_status().map(|s| println!("{s}")),
            _ => Err(io_error(USAGE)),
        }
    };

    if let Err(e) = result {
        let who = if is_lab { "lab" } else { "lab-host" };
        eprintln!("{who}: {e}");
        let code = if !is_lab && run_plan::is_config_error(&e) {
            run_plan::EX_CONFIG
        } else if !is_lab && args.first().is_some_and(|a| a == "board-op")
            && e.kind() == io::ErrorKind::InvalidData
        {
            65 // EX_DATAERR: distinguish bad input from helper/I/O failures
        } else {
            1
        };
        std::process::exit(code);
    }
}
