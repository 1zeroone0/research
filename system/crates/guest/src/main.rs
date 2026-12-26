//! `lab-guest`: guest PID 1 init, vsock daemon + CO-RE eBPF tracer, `model` CLI, and `board` CLI.
//!
//! Subcommands:
//! - `lab-guest guest-init TOOLS TRACE`: PID 1 guest bootstrapper (`make` / `run`).
//! - `lab-guest guest TRACE`: in-guest vsock:1 daemon and vsock:3 eBPF tracer.
//! - `lab-guest model [--again N] INPUT_DIR OUTPUT_DIR MODEL SCRIPT [ARGS...]`: Inkling job client.
//! - `lab-guest board read|get|post|--help ...`: `rsc-board/1` vsock:4 client.

mod guest;
mod guest_init;

use lab_primitives::io_error;
use std::{env, io, path::Path};

#[cfg(target_os = "linux")]
fn run_guest_init(tools: &str, trace: &str) -> io::Result<()> {
    guest_init::run_guest_init(tools, trace)
}

#[cfg(not(target_os = "linux"))]
fn run_guest_init(_tools: &str, _trace: &str) -> io::Result<()> {
    Err(io_error("lab-guest guest-init requires Linux"))
}

#[cfg(target_os = "linux")]
fn run_guest(trace: &str) -> io::Result<()> {
    guest::run_guest_daemon(trace)
}

#[cfg(not(target_os = "linux"))]
fn run_guest(_trace: &str) -> io::Result<()> {
    Err(io_error("lab-guest guest requires Linux"))
}

#[cfg(target_os = "linux")]
fn run_model(args: &[String]) -> io::Result<i32> {
    guest::run_guest_model_cli(args)
}

#[cfg(not(target_os = "linux"))]
fn run_model(_args: &[String]) -> io::Result<i32> {
    Err(io_error("lab-guest model requires Linux"))
}

#[cfg(target_os = "linux")]
fn run_board(args: &[String]) -> io::Result<i32> {
    guest::run_guest_board_cli(args)
}

#[cfg(not(target_os = "linux"))]
fn run_board(_args: &[String]) -> io::Result<i32> {
    Err(io_error("lab-guest board requires Linux"))
}

fn dispatch(argv0: &str, args: &[String]) -> io::Result<i32> {
    match Path::new(argv0).file_name().and_then(|n| n.to_str()) {
        Some("model") => return run_model(args),
        Some("board") => return run_board(args),
        _ => {}
    }

    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    match &words[..] {
        ["guest-init", tools, trace] => {
            run_guest_init(tools, trace)?;
            Ok(0)
        }
        ["guest", trace] => {
            run_guest(trace)?;
            Ok(0)
        }
        ["model", ..] => run_model(&args[1..]),
        ["board", ..] => run_board(&args[1..]),
        _ => Err(io_error(
            "usage: lab-guest guest-init TOOLS TRACE | guest TRACE | model [--again N] INPUT_DIR OUTPUT_DIR MODEL SCRIPT [ARGS...] | board read|get|post|--help ...",
        )),
    }
}

fn main() {
    let mut raw_args = env::args();
    let argv0 = raw_args.next().unwrap_or_default();
    let args: Vec<String> = raw_args.collect();
    match dispatch(&argv0, &args) {
        Ok(0) => {}
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("lab-guest: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_rejects_unknown_subcommand() {
        let err = dispatch("lab-guest", &["bogus".into()]).unwrap_err();
        assert!(err.to_string().contains("usage: lab-guest"));
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn dispatch_reports_linux_only_on_non_linux() {
        assert!(dispatch("lab-guest", &["guest-init".into(), "/tools".into(), "/trace".into()])
            .unwrap_err()
            .to_string()
            .contains("requires Linux"));
        assert!(dispatch("lab-guest", &["guest".into(), "/trace".into()])
            .unwrap_err()
            .to_string()
            .contains("requires Linux"));
        assert!(dispatch("lab-guest", &["model".into()])
            .unwrap_err()
            .to_string()
            .contains("requires Linux"));
        assert!(dispatch("/usr/local/bin/model", &[])
            .unwrap_err()
            .to_string()
            .contains("requires Linux"));
        assert!(dispatch("lab-guest", &["board".into(), "--help".into()])
            .unwrap_err()
            .to_string()
            .contains("requires Linux"));
        assert!(dispatch("/usr/local/bin/board", &[])
            .unwrap_err()
            .to_string()
            .contains("requires Linux"));
    }
}
