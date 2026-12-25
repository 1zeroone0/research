//! Thin daemonless CLI for `rsc-board/1` local cooperative boards on macOS/Linux.
//!
//! Shares the exact `rules::board::BoardCore` reducer, `lab_primitives::board` canonical codec
//! + CAS store, and `lab_engine::board::BoardWal` WAL engine — with zero daemon, zero provider
//! SDK, zero MCP, zero PTY paste, and zero locks held across file/stdin reads or waiting.

use lab_engine::board::{
    check_board_watch_predicate, local_cooperative_config, verify_board_dir, BoardFold, BoardWal,
    WatchState,
};
use lab_primitives::{
    board::{
        derived_post_key, is_valid_board_name, to_canonical_json, BoardBindings, BoardWireRequest,
        CallResultRecord, TrustDomain,
    },
    hash::{decode_hex_32, encode_hex, sha256},
    io::{invalid_data_error, io_error},
};
use rules::board::{CloseReason, MAX_BODY_BYTES};
use serde_json::json;
use std::{
    collections::BTreeMap,
    env,
    fs::File,
    io::{self, Read, Write},
    path::Path,
    process,
};

pub const HELP_TEXT: &str = "\
lab-board <dir> <member> read [--after I]                 posts you can see: number, sender, channel, size, sha256 (large output can be redirected to a file)
lab-board <dir> <member> get I [--raw] > FILE             exact bytes (tool output is cut at 30,000 bytes, so use a file; refuses TTY unless --raw)
lab-board <dir> <member> post CHANNEL FILE [--key N]      publish 1..65536 bytes (FILE='-' for stdin); repeating the same post is safe
lab-board <dir> <member> watch [--after I]                wait for wake post or close (exit 0=ready, 10=closed, 1=error)
lab-board init <dir> <member1> <member2> ...              create or resume a local cooperative board
lab-board verify <dir> [--root <64-hex>]                  read-only chain, CAS, and optional sealed-root check
lab-board close <dir>                                     idempotently seal the board and print its derived root

On KVM boards the list is fixed while your turn runs. Newer posts appear in your next turn, if you have one.
Numbers are private to you. To refer to a post, quote its sha256.
Limits for the whole run: 16 posts, 256 calls. read and get count as calls; calls equal to remaining posts are reserved for post.";

const EXIT_READY: i32 = 0;
const EXIT_ERROR: i32 = 1;
const EXIT_CLOSED: i32 = 10;

fn emit_json_err(code: &str, msg: &str) {
    let payload = json!({
        "ok": false,
        "error": code,
        "message": msg,
    });
    if let Ok(s) = to_canonical_json(&payload) {
        eprintln!("{s}");
    } else {
        eprintln!("{{\"error\":\"internal\",\"ok\":false}}");
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(code) => process::exit(code),
        Err(e) => {
            emit_json_err("error", &e.to_string());
            process::exit(EXIT_ERROR);
        }
    }
}

fn parse_u64_arg(label: &str, s: &str) -> io::Result<u64> {
    s.parse::<u64>()
        .map_err(|_| invalid_data_error(format!("invalid {label}: {s}")))
}

fn parse_optional_after(rest: &[String]) -> io::Result<u64> {
    match rest {
        [] => Ok(0),
        [flag, val] if flag == "--after" => parse_u64_arg("--after", val),
        _ => Err(io_error("expected optional '--after <u64>'")),
    }
}

/// Reads bounded payload BEFORE locking. Returns `(declared_bytes, body_bytes_for_wire)`.
/// For regular files exceeding `MAX_BODY_BYTES`, records the exact `meta.len()` with an empty
/// wire body; for streaming stdin (`-`), reads at most `MAX_BODY_BYTES + 1` (65,537 bytes) and
/// records `65537` as a lower bound on the oversize refusal without consuming unbounded stdin.
fn read_post_payload(file_arg: &str) -> io::Result<(u64, Vec<u8>)> {
    if file_arg == "-" {
        let mut body = Vec::new();
        io::stdin()
            .take(MAX_BODY_BYTES.saturating_add(1))
            .read_to_end(&mut body)?;
        let len = body.len() as u64;
        if len > MAX_BODY_BYTES {
            return Ok((len, Vec::new()));
        }
        return Ok((len, body));
    }
    let f = File::open(file_arg)?;
    let meta = f.metadata()?;
    if meta.is_file() && meta.len() > MAX_BODY_BYTES {
        return Ok((meta.len(), Vec::new()));
    }
    let mut body = Vec::new();
    f.take(MAX_BODY_BYTES.saturating_add(1))
        .read_to_end(&mut body)?;
    let len = body.len() as u64;
    if len > MAX_BODY_BYTES {
        return Ok((len, Vec::new()));
    }
    Ok((len, body))
}

fn run(args: &[String]) -> io::Result<i32> {
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    match &words[..] {
        [] | ["-h"] | ["--help"] | ["help"] => {
            println!("{HELP_TEXT}");
            Ok(0)
        }
        ["init", dir, rest @ ..] => {
            if rest.len() < 2 {
                return Err(io_error("init requires at least 2 distinct member names"));
            }
            let members: Vec<String> = rest.iter().map(|s| (*s).to_owned()).collect();
            let config = local_cooperative_config(&members)?;
            let mut runs = BTreeMap::new();
            for m in &config.members {
                runs.insert(m.name.clone(), "local".to_owned());
            }
            let wal = BoardWal::create_in_dir(
                Path::new(dir),
                TrustDomain::LocalCooperative,
                1,
                config,
                BoardBindings { group: None, runs },
                &[],
            )?;
            let out = to_canonical_json(&json!({
                "ok": true,
                "members": wal.spec().member_names,
                "wal_seq": wal.next_seq(),
            }))?;
            drop(wal);
            println!("{out}");
            Ok(0)
        }
        ["verify", dir, rest @ ..] => {
            let expected_root = match rest {
                [] => None,
                ["--root", hex] => Some(
                    decode_hex_32(hex)
                        .ok_or_else(|| invalid_data_error("invalid --root 64-hex digest"))?,
                ),
                _ => return Err(io_error("usage: lab-board verify <dir> [--root <64-hex>]")),
            };
            let s = verify_board_dir(Path::new(dir), expected_root.as_ref())?;
            let out = to_canonical_json(&json!({
                "ok": s.ok,
                "status": s.status.as_str(),
                "trust": s.trust.as_str(),
                "events": s.events,
                "publications": s.publications,
                "closed": s.closed,
                "had_failure": s.had_failure,
                "wal_bytes": s.wal_bytes,
                "truncated_tail_bytes": s.truncated_tail_bytes,
                "members": s.members,
                "root": s.root.map(|r| encode_hex(&r)),
            }))?;
            println!("{out}");
            Ok(if s.ok { 0 } else { EXIT_ERROR })
        }
        ["close", dir] => {
            let dir_path = Path::new(dir);
            let mut wal = BoardWal::open_local_in_dir(dir_path)?;
            let (seq, root, already_closed) = wal.close(CloseReason::Normal)?;
            let wal_bytes = wal.wal_len();
            let events = seq + 1;
            drop(wal);
            let out = to_canonical_json(&json!({
                "ok": true,
                "closed": true,
                "already_closed": already_closed,
                "events": events,
                "wal_bytes": wal_bytes,
                "root": encode_hex(&root),
            }))?;
            println!("{out}");
            Ok(0)
        }
        [dir, member, "post", channel, file_arg, rest @ ..] => {
            if !is_valid_board_name(member) || !is_valid_board_name(channel) {
                return Err(invalid_data_error("invalid member or channel name"));
            }
            let explicit_key = match rest {
                [] => None,
                ["--key", key_s] => Some(parse_u64_arg("--key", key_s)?),
                _ => {
                    return Err(io_error(
                        "usage: lab-board <dir> <member> post <channel> <file> [--key <u64>]",
                    ));
                }
            };
            // Read bounded file/stdin BEFORE taking the board WAL lock!
            let (declared_bytes, wire_body) = read_post_payload(file_arg)?;
            let key = match explicit_key {
                Some(k) => k,
                None if declared_bytes > MAX_BODY_BYTES => {
                    derived_post_key(channel, &declared_bytes.to_le_bytes())
                }
                None => derived_post_key(channel, &wire_body),
            };
            let hdr = BoardWireRequest::Post {
                channel: (*channel).to_owned(),
                key,
                turn: 0,
                bytes: declared_bytes,
            }
            .encode_header_line()?;

            let mut wal = BoardWal::open_local_in_dir(Path::new(dir))?;
            let disp = wal.handle_wire_frame(member, &hdr, &wire_body)?;
            drop(wal); // explicitly release flock before writing stdout
            match disp.result {
                CallResultRecord::Fresh { .. } | CallResultRecord::Retry { .. } => {
                    let out = to_canonical_json(&json!({
                        "ok": true,
                        "key": key,
                        "bytes": declared_bytes,
                        "sha256": encode_hex(&sha256(&wire_body)),
                    }))?;
                    println!("{out}");
                    Ok(0)
                }
                _ => {
                    io::stdout().write_all(&disp.reply_header)?;
                    io::stdout().flush()?;
                    Ok(EXIT_ERROR)
                }
            }
        }
        [dir, member, "read", ..] => {
            if !is_valid_board_name(member) {
                return Err(invalid_data_error("invalid member name"));
            }
            let after = parse_optional_after(&args[3..])?;
            let hdr = BoardWireRequest::Read { after }.encode_header_line()?;
            let mut wal = BoardWal::open_local_in_dir(Path::new(dir))?;
            let disp = wal.handle_wire_frame(member, &hdr, b"")?;
            drop(wal);
            match disp.result {
                CallResultRecord::Read { .. } => {
                    let mut out = io::stdout().lock();
                    if let Some(rest) = disp.reply_header.strip_prefix(b"{\"bytes\":0,") {
                        out.write_all(b"{")?;
                        out.write_all(rest)?;
                    } else {
                        out.write_all(&disp.reply_header)?;
                    }
                    out.flush()?;
                    Ok(0)
                }
                _ => {
                    io::stdout().write_all(&disp.reply_header)?;
                    io::stdout().flush()?;
                    Ok(EXIT_ERROR)
                }
            }
        }
        [dir, member, "get", idx_s, rest @ ..] => {
            if !is_valid_board_name(member) {
                return Err(invalid_data_error("invalid member name"));
            }
            let allow_raw_tty = match rest {
                [] => false,
                ["--raw"] => true,
                _ => return Err(io_error("usage: lab-board <dir> <member> get <i:u64> [--raw]")),
            };
            let i = parse_u64_arg("index", idx_s)?;
            // Refuse raw peer bytes to a TTY unless `--raw` is explicit (before spending any call!).
            // SAFETY: isatty on STDOUT_FILENO is a pure POSIX query with no pointer arguments.
            if !allow_raw_tty && unsafe { libc::isatty(libc::STDOUT_FILENO) != 0 } {
                emit_json_err(
                    "tty_refused",
                    "stdout is a terminal; redirect to a file (get I > FILE) or pass --raw",
                );
                return Ok(EXIT_ERROR);
            }
            let hdr = BoardWireRequest::Get { i }.encode_header_line()?;
            let mut wal = BoardWal::open_local_in_dir(Path::new(dir))?;
            let disp = wal.handle_wire_frame(member, &hdr, b"")?;
            drop(wal);
            match disp.result {
                CallResultRecord::Get { .. } => {
                    io::stdout().write_all(&disp.reply_body)?;
                    io::stdout().flush()?;
                    Ok(0)
                }
                _ => {
                    io::stderr().write_all(&disp.reply_header)?;
                    io::stderr().flush()?;
                    Ok(EXIT_ERROR)
                }
            }
        }
        [dir, member, "watch", ..] => {
            if !is_valid_board_name(member) {
                return Err(invalid_data_error("invalid member name"));
            }
            let after = parse_optional_after(&args[3..])?;
            watch_board(Path::new(dir), member, after)
        }
        _ => Err(io_error("invalid arguments; run 'lab-board --help'")),
    }
}

fn handle_watch_state(state: WatchState) -> Option<i32> {
    match state {
        WatchState::Closed { visible_total } => {
            println!("{{\"event\":\"closed\",\"visible\":{visible_total}}}");
            Some(EXIT_CLOSED)
        }
        WatchState::Ready { visible_total } => {
            println!("{{\"event\":\"ready\",\"visible\":{visible_total}}}");
            Some(EXIT_READY)
        }
        WatchState::Exhausted {
            visible_total,
            calls_left,
            post_reserve,
        } => {
            let payload = json!({
                "ok": false,
                "event": "exhausted",
                "error": "exhausted",
                "visible": visible_total,
                "calls_left": calls_left,
                "post_reserve": post_reserve,
            });
            if let Ok(s) = to_canonical_json(&payload) {
                eprintln!("{s}");
            }
            Some(EXIT_ERROR)
        }
        WatchState::InvalidCursor { visible_total } => {
            emit_json_err(
                "invalid",
                &format!("--after exceeds visible count ({visible_total})"),
            );
            Some(EXIT_ERROR)
        }
        WatchState::Waiting { .. } => None,
    }
}

/// Arms OS file notification BEFORE checking the predicate (OSTEP discipline), checks under
/// short exclusive flock (re-syncing surviving WAL bytes without `set_len`), waits unlocked with
/// indefinite kqueue wait (no polling timer!), and returns:
///   - exit 0  : `{"event":"ready","visible":N}`
///   - exit 10 : `{"event":"closed","visible":N}` (always prioritized over unread posts!)
///   - exit 1  : error JSON on stderr (`exhausted`, `inode_lost`, `trust_mismatch`, missing WAL)
#[cfg(target_os = "macos")]
fn watch_board(dir: &Path, member: &str, after: u64) -> io::Result<i32> {
    use std::{
        ffi::CString,
        os::{
            fd::{AsRawFd, FromRawFd, OwnedFd},
            unix::ffi::OsStrExt,
        },
    };

    let wal_path = dir.join("board.wal");
    let c_path = CString::new(wal_path.as_os_str().as_bytes())
        .map_err(|_| invalid_data_error("board path contains NUL"))?;
    // SAFETY: valid NUL-terminated path; O_EVTONLY|O_NOFOLLOW|O_CLOEXEC never creates a file.
    let raw_vnode = unsafe {
        libc::open(
            c_path.as_ptr(),
            libc::O_EVTONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if raw_vnode < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: raw_vnode is a freshly opened valid fd owned exclusively here.
    let vnode_fd = unsafe { OwnedFd::from_raw_fd(raw_vnode) };

    // SAFETY: kqueue() takes no pointers and returns a new fd or -1.
    let raw_kq = unsafe { libc::kqueue() };
    if raw_kq < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: raw_kq is a freshly opened valid kqueue fd.
    let kq_fd = unsafe { OwnedFd::from_raw_fd(raw_kq) };
    // Enforce FD_CLOEXEC and fail closed on error.
    // SAFETY: valid open fd.
    if unsafe { libc::fcntl(kq_fd.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) } < 0 {
        return Err(io::Error::last_os_error());
    }

    let change = libc::kevent {
        ident: vnode_fd.as_raw_fd() as libc::uintptr_t,
        filter: libc::EVFILT_VNODE,
        flags: libc::EV_ADD | libc::EV_CLEAR,
        fflags: libc::NOTE_WRITE
            | libc::NOTE_EXTEND
            | libc::NOTE_ATTRIB
            | libc::NOTE_DELETE
            | libc::NOTE_RENAME
            | libc::NOTE_REVOKE,
        data: 0,
        udata: std::ptr::null_mut(),
    };
    // Arm kqueue filter BEFORE checking predicate!
    // SAFETY: valid kq_fd and pointer to 1 kevent struct.
    if unsafe {
        libc::kevent(
            kq_fd.as_raw_fd(),
            &change,
            1,
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
        )
    } < 0
    {
        return Err(io::Error::last_os_error());
    }

    let mut fold = BoardFold::default();
    loop {
        let state = check_board_watch_predicate(dir, member, after, &mut fold)?;
        if let Some(code) = handle_watch_state(state) {
            return Ok(code);
        }
        let mut out_ev: libc::kevent = unsafe { std::mem::zeroed() };
        // Wait UNLOCKED indefinitely for kqueue vnode event (no arbitrary timeout/polling).
        // SAFETY: valid kq_fd and stack buffer; null timeout blocks until event or EINTR.
        let rc = unsafe {
            libc::kevent(
                kq_fd.as_raw_fd(),
                std::ptr::null(),
                0,
                &mut out_ev,
                1,
                std::ptr::null(),
            )
        };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(err);
        }
        if rc > 0 {
            if (out_ev.flags & libc::EV_ERROR) != 0 {
                return Err(io::Error::from_raw_os_error(out_ev.data as i32));
            }
            if (out_ev.fflags & (libc::NOTE_DELETE | libc::NOTE_RENAME | libc::NOTE_REVOKE)) != 0 {
                return Err(io_error(
                    "inode_lost: watched board.wal was deleted, renamed, or revoked",
                ));
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn watch_board(dir: &Path, member: &str, after: u64) -> io::Result<i32> {
    use lab_primitives::io::PollBackoff;
    use std::thread;

    let mut poll = PollBackoff::new(10, 200);
    let mut fold = BoardFold::default();
    loop {
        let state = check_board_watch_predicate(dir, member, after, &mut fold)?;
        if let Some(code) = handle_watch_state(state) {
            return Ok(code);
        }
        thread::sleep(poll.next_delay());
    }
}
