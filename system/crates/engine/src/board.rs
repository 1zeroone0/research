//! Hash-chained `BoardWal<S: WalStore, O: ObjectStore>` wrapping the Verus-verified
//! `rules::board::BoardCore` reducer and `lab_primitives::board` canonical codec + CAS store.
//!
//! Durability & security invariants:
//! - WAL-before-Core: prospective transition is validated first, CAS objects are installed &
//!   fsynced next, the canonical hash-chained WAL line is appended & fsynced third, and ONLY THEN
//!   is `BoardCore` mutated and any reply returned.
//! - Recovery verifies every complete record's strict JSON (no duplicate keys), canonical form,
//!   SHA-256 chain hash, CAS object digests, and deterministic `BoardCore` replay equivalence
//!   (including exact recorded reply frames), applying the same admission bounds as live ingress.
//! - Local-trust gate runs BEFORE any repair/sync/mutation.
//! - Torn trailing fragments on an unclosed board are persisted to an immutable
//!   `quarantine-<offset>-<hash12>.wal` file (fsynced + dir-synced) BEFORE truncating the WAL;
//!   quarantine errors propagate without discarding bytes. Clean prefixes are re-synced via
//!   `sync_only` without gratuitous `set_len`. Torn bytes after `Close` fail closed.
//! - `root = sha256(exact closed WAL bytes)` once `Close` has committed; never stored alongside
//!   the WAL (no `root.json` verdict file).

use crate::engine::{FileWalStore, WalStore};
use lab_primitives::{
    board::{
        board_record_hash, decode_hex_bytes_bounded, digest_to_halves, halves_to_digest,
        parse_strict_json, parse_wire_request_header, to_canonical_json, AgentExitObs,
        AgentExitStatus, BlobRef, BoardBindings, BoardErrorCode, BoardOpenConfig, BoardWalEvent,
        BoardWireReply, BoardWireRequest, CallResultRecord, CompiledBoardSpec, FileObjectStore,
        FrameRecord, ObjectStore, ReadEntryJson, ReplayOpenConfig, ReplaySourcePub, TrustDomain,
        BOARD_GENESIS_PREV_HASH, MAX_BOARD_HEADER_BYTES, MAX_BOARD_WAL_BYTES,
        MAX_BOARD_WAL_RECORD_BYTES, MAX_REPLAY_SOURCE_PUBS, READ_WAL_POOL_BYTES,
    },
    hash::{decode_hex_32, encode_hex},
    io::{create_new_nofollow, fsync_dir, invalid_data_error, io_error, open_regular_nofollow},
};
use rules::board::{
    has_bit, BoardCore, BoardMode, CloseReason, GetResult, PostResult, ReadResult,
    MAX_BOARD_REQUESTS_PER_MEMBER, MAX_BODY_BYTES,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs,
    io::{self, Read, Write},
    os::unix::fs::DirBuilderExt,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

static QUARANTINE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Result of calling `BoardWal::handle_wire_frame`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallDispatch {
    pub seq: u64,
    /// `true` if a `Call` record was appended to the WAL; `false` for non-mutating refusals
    /// (post-reserve floor, exhausted call cap) and pure read-only reads on a closed local board.
    pub committed: bool,
    pub result: CallResultRecord,
    pub reply_header: Vec<u8>,
    pub reply_body: Vec<u8>,
}

/// Exact structural state of a board WAL reported by offline `verify_board_wal` / `verify_board_dir`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoardStatus {
    LiveOpen,
    Closed,
    TornTail,
}

impl BoardStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            BoardStatus::LiveOpen => "live_open",
            BoardStatus::Closed => "closed",
            BoardStatus::TornTail => "torn_tail",
        }
    }
}

/// Actionable observation state returned by `check_board_watch_predicate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchState {
    Closed {
        visible_total: u64,
    },
    Exhausted {
        visible_total: u64,
        calls_left: u64,
        post_reserve: u64,
    },
    InvalidCursor {
        visible_total: u64,
    },
    Ready {
        visible_total: u64,
    },
    Waiting {
        visible_total: u64,
    },
}

/// Read-only verification summary produced by `verify_board_wal` / `verify_board_dir`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoardVerifySummary {
    pub ok: bool,
    pub status: BoardStatus,
    pub trust: TrustDomain,
    pub mode: BoardMode,
    pub attempt: u64,
    pub events: u64,
    pub truncated_tail_bytes: u64,
    pub last_hash: [u8; 32],
    pub closed: bool,
    pub close_reason: Option<CloseReason>,
    pub had_failure: bool,
    pub root: Option<[u8; 32]>,
    pub wal_bytes: u64,
    pub publications: usize,
    pub members: Vec<String>,
    pub ready_members: Vec<String>,
}

struct ReplayedBoard {
    trust: TrustDomain,
    config: BoardOpenConfig,
    bindings: BoardBindings,
    spec: CompiledBoardSpec,
    core: BoardCore,
    next_seq: u64,
    last_hash: [u8; 32],
    good_offset: u64,
    truncated_tail: Vec<u8>,
    close_reason: Option<CloseReason>,
    /// For every committed publication in `core`, its `(from_name, channel_name)` labels.
    pub_labels: Vec<(String, String)>,
    /// Cumulative WAL bytes consumed by each member's committed `read`/`get` calls.
    member_read_wal_bytes: Vec<u64>,
}

/// Number of base-10 digits in `n` (1..=20 for `u64`).
fn decimal_digits(mut n: u64) -> u64 {
    let mut d = 1u64;
    while n >= 10 {
        n /= 10;
        d += 1;
    }
    d
}

/// Seq-width-independent upper bound for charging a committed `read`/`get` WAL record against
/// a member's per-member read-WAL share (`line_len + 20 - decimal_digits(seq)`).
/// Because `decimal_digits(seq) <= 20`, `charge >= line_len` ALWAYS (preserving the 128 MiB
/// aggregate bound) while completely erasing global `seq` width so hidden peer traffic crossing
/// a power-of-10 `seq` boundary can NEVER change another member's read-budget outcome!
fn normalized_read_wal_charge(seq: u64, line_len: usize) -> u64 {
    (line_len as u64)
        .saturating_add(20)
        .saturating_sub(decimal_digits(seq))
}

fn encode_board_wal_line(seq: u64, prev: &[u8; 32], ev: &BoardWalEvent) -> io::Result<(String, [u8; 32])> {
    let ev_val = ev.to_value();
    let canonical_ev = to_canonical_json(&ev_val)?;
    let hash = board_record_hash(seq, prev, &canonical_ev);
    let envelope = json!({
        "seq": seq,
        "prev": encode_hex(prev),
        "ev": ev_val,
        "hash": encode_hex(&hash),
    });
    let mut line = to_canonical_json(&envelope)?;
    line.push('\n');
    if line.len() > MAX_BOARD_WAL_RECORD_BYTES {
        return Err(invalid_data_error(format!(
            "wal_envelope: encoded WAL record exceeds per-record limit ({} > {MAX_BOARD_WAL_RECORD_BYTES})",
            line.len()
        )));
    }
    Ok((line, hash))
}

fn sorted_write_channels(spec: &CompiledBoardSpec, member_idx: usize) -> Vec<String> {
    let mut out: Vec<String> = spec
        .channels
        .iter()
        .enumerate()
        .filter(|(_, ch)| ch.from == member_idx)
        .map(|(i, _)| spec.channel_names[i].clone())
        .collect();
    out.sort();
    out
}

/// Evaluates a wire frame against `core` (mutating `core` directly — caller MUST pass a clone
/// during live commit so WAL-before-Core is preserved, or pass the replay core during replay).
fn eval_call_on_core<O: ObjectStore>(
    core: &mut BoardCore,
    spec: &CompiledBoardSpec,
    pub_labels: &mut Vec<(String, String)>,
    objects: &O,
    attempt: u64,
    member_idx: usize,
    raw_header: &[u8],
    raw_body: &[u8],
    disconnected: bool,
) -> io::Result<(CallResultRecord, Option<BoardWireReply>, Option<BlobRef>)> {
    if !core.can_admit_call(attempt, member_idx) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "call not admitted for member",
        ));
    }

    let make_refusal = |core: &mut BoardCore, code: BoardErrorCode| -> io::Result<(CallResultRecord, Option<BoardWireReply>, Option<BlobRef>)> {
        if !core.call_invalid(attempt, member_idx) {
            return Err(io_error("call_invalid rejected unexpectedly"));
        }
        let reply = if disconnected {
            None
        } else {
            Some(BoardWireReply::Error(code))
        };
        Ok((CallResultRecord::Refused { error: code }, reply, None))
    };

    if disconnected {
        return make_refusal(core, BoardErrorCode::Invalid);
    }

    let parsed = match parse_wire_request_header(raw_header) {
        Ok(req) => req,
        Err(code) => return make_refusal(core, code),
    };

    if raw_body.len() as u64 != parsed.expected_body_bytes() {
        return make_refusal(core, BoardErrorCode::Invalid);
    }

    match parsed {
        BoardWireRequest::Read { after } => {
            let res = core
                .call_read(attempt, member_idx, after)
                .ok_or_else(|| io_error("call_read rejected"))?;
            match res {
                ReadResult::Err(err) => {
                    let code: BoardErrorCode = err.into();
                    Ok((
                        CallResultRecord::Refused { error: code },
                        Some(BoardWireReply::Error(code)),
                        None,
                    ))
                }
                ReadResult::Ok {
                    turn,
                    entries,
                    ..
                } => {
                    let write = sorted_write_channels(spec, member_idx);
                    let mut json_entries = Vec::with_capacity(entries.len());
                    for e in &entries {
                        let (from_name, chan_name) = match core.mode() {
                            BoardMode::KvmReplay => {
                                let meta = &spec.replay_pub_meta[e.channel];
                                (meta.from.clone(), meta.channel.clone())
                            }
                            BoardMode::KvmLive | BoardMode::LocalCooperative => (
                                spec.member_names[e.from].clone(),
                                spec.channel_names[e.channel].clone(),
                            ),
                        };
                        json_entries.push(ReadEntryJson {
                            i: e.local_index,
                            from: from_name,
                            channel: chan_name,
                            bytes: e.body_bytes,
                            sha256: encode_hex(&halves_to_digest(e.body_hash)),
                        });
                    }
                    let count = json_entries.len() as u64;
                    let reply = BoardWireReply::Read {
                        turn,
                        write,
                        entries: json_entries,
                    };
                    if reply.encode_parts().is_err() {
                        return Ok((
                            CallResultRecord::Refused {
                                error: BoardErrorCode::TooLarge,
                            },
                            Some(BoardWireReply::Error(BoardErrorCode::TooLarge)),
                            None,
                        ));
                    }
                    Ok((CallResultRecord::Read { after, count }, Some(reply), None))
                }
            }
        }
        BoardWireRequest::Get { i } => {
            let res = core
                .call_get(attempt, member_idx, i)
                .ok_or_else(|| io_error("call_get rejected"))?;
            match res {
                GetResult::Err(err) => {
                    let code: BoardErrorCode = err.into();
                    Ok((
                        CallResultRecord::Refused { error: code },
                        Some(BoardWireReply::Error(code)),
                        None,
                    ))
                }
                GetResult::Found { entry, .. } => {
                    let digest = halves_to_digest(entry.body_hash);
                    let body = objects.get(&digest, entry.body_bytes)?;
                    let blob_ref = Some(BlobRef {
                        sha256: digest,
                        bytes: entry.body_bytes,
                    });
                    let reply = BoardWireReply::Get { body };
                    if reply.encode_parts().is_err() {
                        return Ok((
                            CallResultRecord::Refused {
                                error: BoardErrorCode::TooLarge,
                            },
                            Some(BoardWireReply::Error(BoardErrorCode::TooLarge)),
                            None,
                        ));
                    }
                    Ok((CallResultRecord::Get { local_index: i }, Some(reply), blob_ref))
                }
            }
        }
        BoardWireRequest::Post {
            channel,
            key,
            turn,
            bytes,
        } => {
            let body_digest: [u8; 32] = Sha256::digest(raw_body).into();
            let halves = digest_to_halves(&body_digest);
            let chan_idx = spec
                .channel_to_idx
                .get(&channel)
                .copied()
                .unwrap_or(usize::MAX);
            let res = core
                .call_post(attempt, member_idx, turn, chan_idx, key, halves, bytes)
                .ok_or_else(|| io_error("call_post rejected"))?;
            match res {
                PostResult::Fresh { key, .. } => {
                    let from_name = spec.member_names[member_idx].clone();
                    pub_labels.push((from_name, channel.clone()));
                    Ok((
                        CallResultRecord::Fresh { channel, key },
                        Some(BoardWireReply::Post { key }),
                        None,
                    ))
                }
                PostResult::Retry { key, .. } => Ok((
                    CallResultRecord::Retry { channel, key },
                    Some(BoardWireReply::Post { key }),
                    None,
                )),
                PostResult::Err(err) => {
                    let code: BoardErrorCode = err.into();
                    Ok((
                        CallResultRecord::Refused { error: code },
                        Some(BoardWireReply::Error(code)),
                        None,
                    ))
                }
            }
        }
    }
}

fn persist_quarantine_tail(dir: &Path, good_offset: u64, tail: &[u8]) -> io::Result<PathBuf> {
    let tail_hash: [u8; 32] = Sha256::digest(tail).into();
    let short = encode_hex(&tail_hash[..6]);
    let target = dir.join(format!("quarantine-{good_offset}-{short}.wal"));
    if target.symlink_metadata().is_ok() {
        let f = open_regular_nofollow(&target)?;
        let mut existing = Vec::new();
        f.take((tail.len() as u64).saturating_add(1))
            .read_to_end(&mut existing)?;
        if existing != tail {
            return Err(invalid_data_error(format!(
                "quarantine collision with mismatched bytes at {}",
                target.display()
            )));
        }
        fsync_dir(dir)?;
        return Ok(target);
    }

    let seq = QUARANTINE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(
        ".tmp.quarantine.{good_offset}.{short}.{}.{seq}",
        std::process::id()
    ));
    let mut f = create_new_nofollow(&tmp, 0o600)?;
    let write_res = f.write_all(tail).and_then(|()| f.sync_all());
    drop(f);
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }

    let link_res = fs::hard_link(&tmp, &target);
    let _ = fs::remove_file(&tmp);
    match link_res {
        Ok(()) => {
            fsync_dir(dir)?;
            Ok(target)
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            let f = open_regular_nofollow(&target)?;
            let mut existing = Vec::new();
            f.take((tail.len() as u64).saturating_add(1))
                .read_to_end(&mut existing)?;
            if existing != tail {
                return Err(invalid_data_error("quarantine collision with mismatched bytes"));
            }
            fsync_dir(dir)?;
            Ok(target)
        }
        Err(e) => Err(e),
    }
}

fn replay_board_raw<O: ObjectStore>(raw: &[u8], objects: &O) -> io::Result<Option<ReplayedBoard>> {
    if raw.len() as u64 > MAX_BOARD_WAL_BYTES {
        return Err(invalid_data_error(format!(
            "board WAL exceeds aggregate size ceiling ({} > {MAX_BOARD_WAL_BYTES})",
            raw.len()
        )));
    }
    let mut good_offset: u64 = 0;
    let mut truncated_tail: Vec<u8> = Vec::new();
    let mut expected_seq: u64 = 0;
    let mut expected_prev = BOARD_GENESIS_PREV_HASH;

    let mut state: Option<(
        TrustDomain,
        BoardOpenConfig,
        BoardBindings,
        CompiledBoardSpec,
        BoardCore,
        Vec<(String, String)>,
        Option<CloseReason>,
        Vec<u64>,
    )> = None;

    for chunk in raw.split_inclusive(|&b| b == b'\n') {
        if !chunk.ends_with(b"\n") {
            if chunk.len() > MAX_BOARD_WAL_RECORD_BYTES {
                return Err(invalid_data_error(
                    "board WAL trailing fragment exceeds record bound",
                ));
            }
            truncated_tail = chunk.to_vec();
            break;
        }
        if chunk.len() > MAX_BOARD_WAL_RECORD_BYTES {
            return Err(invalid_data_error(format!(
                "board WAL line seq {expected_seq} exceeds record bound"
            )));
        }
        let line = std::str::from_utf8(chunk).map_err(|e| {
            invalid_data_error(format!(
                "board WAL line seq {expected_seq} invalid UTF-8: {e}"
            ))
        })?;
        let line_no_lf = &line[..line.len() - 1];
        let env_val = parse_strict_json(line_no_lf).map_err(|e| {
            invalid_data_error(format!(
                "board WAL line seq {expected_seq} invalid strict JSON: {e}"
            ))
        })?;
        let env_obj = env_val.as_object().ok_or_else(|| {
            invalid_data_error(format!("board WAL line seq {expected_seq} not an object"))
        })?;
        if env_obj.len() != 4 {
            return Err(invalid_data_error(format!(
                "board WAL line seq {expected_seq} must have exact keys seq, prev, ev, hash"
            )));
        }

        let seq = env_obj
            .get("seq")
            .and_then(Value::as_u64)
            .ok_or_else(|| invalid_data_error(format!("board WAL seq {expected_seq} missing seq")))?;
        if seq != expected_seq {
            return Err(invalid_data_error(format!(
                "board WAL seq mismatch: expected {expected_seq}, got {seq}"
            )));
        }
        let prev_str = env_obj
            .get("prev")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid_data_error(format!("board WAL seq {seq} missing prev")))?;
        let prev_bytes = decode_hex_32(prev_str)
            .ok_or_else(|| invalid_data_error(format!("board WAL seq {seq} malformed prev")))?;
        if prev_bytes != expected_prev {
            return Err(invalid_data_error(format!(
                "board WAL prev hash mismatch at seq {seq}"
            )));
        }
        let hash_str = env_obj
            .get("hash")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid_data_error(format!("board WAL seq {seq} missing hash")))?;
        let hash_bytes = decode_hex_32(hash_str)
            .ok_or_else(|| invalid_data_error(format!("board WAL seq {seq} malformed hash")))?;
        let ev_val = env_obj
            .get("ev")
            .ok_or_else(|| invalid_data_error(format!("board WAL seq {seq} missing ev")))?;
        let canonical_ev = to_canonical_json(ev_val)?;
        let computed = board_record_hash(seq, &expected_prev, &canonical_ev);
        if hash_bytes != computed {
            return Err(invalid_data_error(format!(
                "board WAL hash mismatch at seq {seq}"
            )));
        }
        let canonical_line = to_canonical_json(&env_val)?;
        if line_no_lf != canonical_line {
            return Err(invalid_data_error(format!(
                "board WAL seq {seq} is not in canonical JSON form"
            )));
        }

        let ev = BoardWalEvent::from_value(ev_val)?;
        // Verify every referenced CAS object exists and matches its exact digest & size!
        for blob in ev.referenced_blobs() {
            objects.verify(&blob.sha256, blob.bytes).map_err(|e| {
                invalid_data_error(format!(
                    "unrooted_evidence: missing or corrupt CAS object {} at seq {seq}: {e}",
                    encode_hex(&blob.sha256)
                ))
            })?;
        }

        match ev {
            BoardWalEvent::Open {
                trust,
                attempt,
                config,
                bindings,
            } => {
                if seq != 0 || state.is_some() {
                    return Err(invalid_data_error("board WAL Open may only appear at seq 0"));
                }
                let spec = config.compile(trust)?;
                let core = match config.mode {
                    BoardMode::KvmReplay => BoardCore::new_replay(
                        attempt,
                        spec.members[0],
                        spec.agent_max_requests.clone(),
                        spec.replay_cuts.clone(),
                        spec.replay_pubs.clone(),
                        config.limits.max_calls_per_member,
                        config.limits.max_body_bytes,
                    ),
                    BoardMode::KvmLive | BoardMode::LocalCooperative => BoardCore::new(
                        attempt,
                        config.mode,
                        spec.channels.clone(),
                        spec.members.clone(),
                        spec.agent_max_requests.clone(),
                        spec.allowlist.clone(),
                        config.limits.max_posts_per_member,
                        config.limits.max_calls_per_member,
                        config.limits.max_body_bytes,
                    ),
                }
                .ok_or_else(|| invalid_data_error("BoardCore rejected Open config"))?;
                let pub_labels = spec
                    .replay_pub_meta
                    .iter()
                    .map(|p| (p.from.clone(), p.channel.clone()))
                    .collect();
                let member_read_wal_bytes = vec![0u64; spec.members.len()];
                state = Some((
                    trust,
                    config,
                    bindings,
                    spec,
                    core,
                    pub_labels,
                    None,
                    member_read_wal_bytes,
                ));
            }
            other => {
                let (_, _, _, spec, core, pub_labels, close_reason, member_read_wal_bytes) = state
                    .as_mut()
                    .ok_or_else(|| invalid_data_error("board WAL missing Open at seq 0"))?;
                let attempt = core.attempt();
                match other {
                    BoardWalEvent::Grant { members, cut } => {
                        if core.mode() == BoardMode::KvmLive && !core.opened_batch() {
                            if members.len() != spec.member_names.len() || cut != seq - 1 {
                                return Err(invalid_data_error(format!(
                                    "invalid opening batch Grant at seq {seq}"
                                )));
                            }
                            for (i, (m, n)) in members.iter().enumerate() {
                                if m != &spec.member_names[i] || *n != 1 {
                                    return Err(invalid_data_error(format!(
                                        "opening batch Grant mismatch at seq {seq}"
                                    )));
                                }
                            }
                            if !core.grant_opening_batch(attempt) {
                                return Err(invalid_data_error(format!(
                                    "BoardCore rejected opening Grant at seq {seq}"
                                )));
                            }
                        } else {
                            if members.len() != 1 {
                                return Err(invalid_data_error(format!(
                                    "non-opening Grant at seq {seq} must name exactly 1 member"
                                )));
                            }
                            let (m_name, expected_n) = &members[0];
                            let &m_idx = spec.member_to_idx.get(m_name).ok_or_else(|| {
                                invalid_data_error(format!("unknown Grant member '{m_name}'"))
                            })?;
                            let got_turn = core.grant_member(attempt, m_idx).ok_or_else(|| {
                                invalid_data_error(format!(
                                    "BoardCore rejected Grant for '{m_name}' at seq {seq}"
                                ))
                            })?;
                            if got_turn != *expected_n
                                || core.member_state(m_idx).grant_wal_cut != cut
                            {
                                return Err(invalid_data_error(format!(
                                    "Grant turn/cut mismatch for '{m_name}' at seq {seq}"
                                )));
                            }
                        }
                    }
                    BoardWalEvent::Issue { member, n, agent } => {
                        let &m_idx = spec.member_to_idx.get(&member).ok_or_else(|| {
                            invalid_data_error(format!("unknown Issue member '{member}'"))
                        })?;
                        let a_idx = spec.member_agents[m_idx]
                            .iter()
                            .position(|a| a == &agent)
                            .ok_or_else(|| {
                                invalid_data_error(format!(
                                    "unknown Issue agent '{agent}' for '{member}'"
                                ))
                            })?;
                        if !core.issue(attempt, m_idx, n, a_idx) {
                            return Err(invalid_data_error(format!(
                                "BoardCore rejected Issue ({member}, {n}, {agent}) at seq {seq}"
                            )));
                        }
                    }
                    BoardWalEvent::Call {
                        member,
                        n,
                        request,
                        reply,
                        result,
                    } => {
                        let &m_idx = spec.member_to_idx.get(&member).ok_or_else(|| {
                            invalid_data_error(format!("unknown Call member '{member}'"))
                        })?;
                        let expected_n = match core.mode() {
                            BoardMode::LocalCooperative => 0,
                            BoardMode::KvmLive | BoardMode::KvmReplay => {
                                core.member_state(m_idx).active_turn
                            }
                        };
                        if n != expected_n {
                            return Err(invalid_data_error(format!(
                                "Call turn mismatch for '{member}' at seq {seq}: expected {expected_n}, got {n}"
                            )));
                        }
                        let raw_header =
                            decode_hex_bytes_bounded(&request.header_hex, MAX_BOARD_HEADER_BYTES)
                                .ok_or_else(|| {
                                    invalid_data_error(format!(
                                        "bad or oversized Call header_hex at seq {seq}"
                                    ))
                                })?;
                        let raw_body = match request.body {
                            None => Vec::new(),
                            Some(b) => {
                                if b.bytes > MAX_BODY_BYTES {
                                    return Err(invalid_data_error(format!(
                                        "Call request body exceeds max body ceiling at seq {seq}"
                                    )));
                                }
                                objects.get(&b.sha256, b.bytes)?
                            }
                        };
                        let disconnected = reply.is_none();
                        let (got_result, got_reply, got_reply_blob) = eval_call_on_core(
                            core,
                            spec,
                            pub_labels,
                            objects,
                            attempt,
                            m_idx,
                            &raw_header,
                            &raw_body,
                            disconnected,
                        )?;
                        if got_result != result {
                            return Err(invalid_data_error(format!(
                                "Call replay result mismatch at seq {seq}: recorded {result:?}, derived {got_result:?}"
                            )));
                        }
                        if matches!(
                            got_result,
                            CallResultRecord::Read { .. } | CallResultRecord::Get { .. }
                        ) {
                            let charge = normalized_read_wal_charge(seq, chunk.len());
                            let per_member_read_budget =
                                READ_WAL_POOL_BYTES / (spec.members.len() as u64);
                            let next_read = member_read_wal_bytes[m_idx].saturating_add(charge);
                            if next_read > per_member_read_budget {
                                return Err(invalid_data_error(format!(
                                    "wal_envelope: member '{member}' exceeded per-member read WAL budget at seq {seq} ({next_read} > {per_member_read_budget})"
                                )));
                            }
                            member_read_wal_bytes[m_idx] = next_read;
                        }
                        match (reply, got_reply) {
                            (None, None) => {}
                            (Some(rec_rep), Some(derived_rep)) => {
                                let (hdr, body) = derived_rep.encode_parts()?;
                                let expected_rec = FrameRecord {
                                    header_hex: encode_hex(&hdr),
                                    body: if body.is_empty() {
                                        None
                                    } else {
                                        Some(got_reply_blob.unwrap_or_else(|| BlobRef {
                                            sha256: Sha256::digest(&body).into(),
                                            bytes: body.len() as u64,
                                        }))
                                    },
                                };
                                if rec_rep != expected_rec {
                                    return Err(invalid_data_error(format!(
                                        "Call replay reply mismatch at seq {seq}"
                                    )));
                                }
                            }
                            _ => {
                                return Err(invalid_data_error(format!(
                                    "Call replay reply presence mismatch at seq {seq}"
                                )));
                            }
                        }
                    }
                    BoardWalEvent::Finish { member, n, exits } => {
                        let &m_idx = spec.member_to_idx.get(&member).ok_or_else(|| {
                            invalid_data_error(format!("unknown Finish member '{member}'"))
                        })?;
                        let mut seen_agents = BTreeSet::new();
                        for ex in &exits {
                            if !spec.member_agents[m_idx].iter().any(|a| a == &ex.agent) {
                                return Err(invalid_data_error(format!(
                                    "unknown Finish agent '{}' for '{member}'",
                                    ex.agent
                                )));
                            }
                            if !seen_agents.insert(ex.agent.clone()) {
                                return Err(invalid_data_error(format!(
                                    "duplicate Finish agent '{}' at seq {seq}",
                                    ex.agent
                                )));
                            }
                        }
                        let expected_agents: Vec<&String> = spec.member_agents[m_idx]
                            .iter()
                            .enumerate()
                            .filter(|(ai, _)| {
                                spec.agent_max_requests[spec.members[m_idx].agents_start + *ai] >= n
                            })
                            .map(|(_, name)| name)
                            .collect();
                        let all_ok = exits.len() == expected_agents.len()
                            && expected_agents.iter().all(|name| {
                                exits
                                    .iter()
                                    .any(|e| &e.agent == *name && e.status == AgentExitStatus::Ok)
                            });
                        if !core.finish(attempt, m_idx, n, all_ok) {
                            return Err(invalid_data_error(format!(
                                "BoardCore rejected Finish ({member}, {n}, all_ok={all_ok}) at seq {seq}"
                            )));
                        }
                    }
                    BoardWalEvent::Close { reason } => {
                        if !core.close(attempt, reason) {
                            return Err(invalid_data_error(format!(
                                "BoardCore rejected Close({reason:?}) at seq {seq}"
                            )));
                        }
                        *close_reason = Some(reason);
                    }
                    BoardWalEvent::Open { .. } => unreachable!(),
                }
            }
        }

        good_offset += chunk.len() as u64;
        expected_seq += 1;
        expected_prev = computed;
    }

    match state {
        Some((
            trust,
            config,
            bindings,
            spec,
            core,
            pub_labels,
            close_reason,
            member_read_wal_bytes,
        )) => Ok(Some(ReplayedBoard {
            trust,
            config,
            bindings,
            spec,
            core,
            next_seq: expected_seq,
            last_hash: expected_prev,
            good_offset,
            truncated_tail,
            close_reason,
            pub_labels,
            member_read_wal_bytes,
        })),
        None => Ok(None),
    }
}

/// Peeks at seq 0 (`Open`) mode directly from raw WAL bytes without opening or creating `objects/`.
fn peek_open_mode(raw: &[u8]) -> io::Result<BoardMode> {
    let Some(first_chunk) = raw.split_inclusive(|&b| b == b'\n').next() else {
        return Err(invalid_data_error(
            "board WAL contains no complete records (missing Open)",
        ));
    };
    if !first_chunk.ends_with(b"\n") {
        return Err(invalid_data_error(
            "board WAL contains no complete records (missing Open)",
        ));
    }
    if first_chunk.len() > MAX_BOARD_WAL_RECORD_BYTES {
        return Err(invalid_data_error(
            "board WAL line seq 0 exceeds record bound",
        ));
    }
    let line = std::str::from_utf8(&first_chunk[..first_chunk.len() - 1])
        .map_err(|e| invalid_data_error(format!("board WAL seq 0 invalid UTF-8: {e}")))?;
    let env_val = parse_strict_json(line)?;
    let ev_val = env_val
        .as_object()
        .and_then(|o| o.get("ev"))
        .ok_or_else(|| invalid_data_error("board WAL seq 0 missing ev"))?;
    match BoardWalEvent::from_value(ev_val)? {
        BoardWalEvent::Open { config, .. } => Ok(config.mode),
        _ => Err(invalid_data_error("board WAL seq 0 is not Open")),
    }
}

/// Hash-chained single-writer board WAL paired with a content-addressed `ObjectStore`.
pub struct BoardWal<S: WalStore, O: ObjectStore> {
    store: S,
    objects: O,
    trust: TrustDomain,
    config: BoardOpenConfig,
    bindings: BoardBindings,
    spec: CompiledBoardSpec,
    core: BoardCore,
    pub_labels: Vec<(String, String)>,
    member_read_wal_bytes: Vec<u64>,
    wal_len: u64,
    next_seq: u64,
    last_hash: [u8; 32],
    close_reason: Option<CloseReason>,
    poisoned: bool,
    quarantine_dir: Option<PathBuf>,
    truncated_tail_bytes: u64,
}

impl BoardWal<FileWalStore, FileObjectStore> {
    /// Initializes a board directory, `objects/`, and `board.wal` (`0600`) under exclusive
    /// `flock`, syncing `Open` and the parent directory before returning.
    ///
    /// - Creates a missing `board_dir` with mode `0700`; NEVER `chmod`s an existing directory.
    /// - Resumable after an interrupted `init`: under lock, if `board.wal` has zero complete
    ///   records (empty or torn first line), quarantines any torn bytes, truncates to 0, and
    ///   completes `Open`. Fails with `AlreadyExists` if any complete record already exists.
    pub fn create_in_dir(
        board_dir: &Path,
        trust: TrustDomain,
        attempt: u64,
        config: BoardOpenConfig,
        bindings: BoardBindings,
        initial_blobs: &[Vec<u8>],
    ) -> io::Result<Self> {
        if !board_dir.exists() {
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(board_dir)?;
            let parent = board_dir
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            fsync_dir(parent)?;
        } else {
            let meta = fs::symlink_metadata(board_dir)?;
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(invalid_data_error("board path is not a real directory"));
            }
        }
        let mut objects = FileObjectStore::open_or_create(&board_dir.join("objects"))?;
        for blob in initial_blobs {
            objects.put(blob)?;
        }
        let wal_path = board_dir.join("board.wal");
        let mut store = FileWalStore::open_or_create_private(&wal_path)?;
        let existing = store.read_bounded(MAX_BOARD_WAL_BYTES)?;
        if !existing.is_empty() {
            if existing.contains(&b'\n') {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!("board WAL already initialized at {}", wal_path.display()),
                ));
            }
            // Interrupted `init` before the first complete line: quarantine torn bytes before
            // truncating to 0 and finishing initialization.
            persist_quarantine_tail(board_dir, 0, &existing)?;
            store.truncate_and_sync(0)?;
        }
        let mut wal = Self::create_with_stores(store, objects, trust, attempt, config, bindings)?;
        wal.quarantine_dir = Some(board_dir.to_path_buf());
        Ok(wal)
    }

    /// Opens an existing board directory under exclusive `flock`, verifying & re-syncing the WAL
    /// (NEVER creating `board.wal` if missing).
    pub fn open_in_dir(board_dir: &Path) -> io::Result<Self> {
        Self::open_in_dir_with_mode(board_dir, None)
    }

    /// Opens an existing `LocalCooperative` board directory, enforcing the local-trust gate
    /// BEFORE any quarantine, truncation, sync, or mutation.
    pub fn open_local_in_dir(board_dir: &Path) -> io::Result<Self> {
        Self::open_in_dir_with_mode(board_dir, Some(BoardMode::LocalCooperative))
    }

    fn open_in_dir_with_mode(
        board_dir: &Path,
        expected_mode: Option<BoardMode>,
    ) -> io::Result<Self> {
        let meta = fs::symlink_metadata(board_dir)?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(invalid_data_error("board path is not a real directory"));
        }
        let wal_path = board_dir.join("board.wal");
        let store = FileWalStore::open_existing(&wal_path)?;
        // Enforce trust/mode gate BEFORE opening or touching `objects/` (never creates `objects/`!).
        if let Some(want) = expected_mode {
            let raw = store.read_bounded(MAX_BOARD_WAL_BYTES)?;
            let actual_mode = peek_open_mode(&raw)?;
            if actual_mode != want {
                return Err(invalid_data_error(format!(
                    "trust_mismatch: board mode is {:?}, expected {:?}",
                    actual_mode, want
                )));
            }
        }
        let objects = FileObjectStore::open_existing(&board_dir.join("objects"))?;
        Self::open_with_stores_expected_mode(
            store,
            objects,
            Some(board_dir.to_path_buf()),
            expected_mode,
        )
    }
}

impl<S: WalStore, O: ObjectStore> BoardWal<S, O> {
    pub fn create_with_stores(
        mut store: S,
        objects: O,
        trust: TrustDomain,
        attempt: u64,
        config: BoardOpenConfig,
        bindings: BoardBindings,
    ) -> io::Result<Self> {
        let existing = store.read_all()?;
        if !existing.is_empty() {
            return Err(invalid_data_error("cannot initialize non-empty board WAL"));
        }
        let spec = config.compile(trust)?;
        let core = match config.mode {
            BoardMode::KvmReplay => BoardCore::new_replay(
                attempt,
                spec.members[0],
                spec.agent_max_requests.clone(),
                spec.replay_cuts.clone(),
                spec.replay_pubs.clone(),
                config.limits.max_calls_per_member,
                config.limits.max_body_bytes,
            ),
            BoardMode::KvmLive | BoardMode::LocalCooperative => BoardCore::new(
                attempt,
                config.mode,
                spec.channels.clone(),
                spec.members.clone(),
                spec.agent_max_requests.clone(),
                spec.allowlist.clone(),
                config.limits.max_posts_per_member,
                config.limits.max_calls_per_member,
                config.limits.max_body_bytes,
            ),
        }
        .ok_or_else(|| invalid_data_error("BoardCore rejected Open config"))?;

        let open_ev = BoardWalEvent::Open {
            trust,
            attempt,
            config: config.clone(),
            bindings: bindings.clone(),
        };
        for blob in open_ev.referenced_blobs() {
            objects.verify(&blob.sha256, blob.bytes).map_err(|e| {
                invalid_data_error(format!(
                    "unrooted_evidence: missing replay CAS object {}: {e}",
                    encode_hex(&blob.sha256)
                ))
            })?;
        }
        let (line, hash) = encode_board_wal_line(0, &BOARD_GENESIS_PREV_HASH, &open_ev)?;
        if line.len() > MAX_BOARD_WAL_RECORD_BYTES || line.len() as u64 > MAX_BOARD_WAL_BYTES {
            return Err(invalid_data_error(format!(
                "wal_envelope: Open record exceeds recovery bound ({} > {MAX_BOARD_WAL_RECORD_BYTES})",
                line.len()
            )));
        }
        // Round-trip verify the encoded Open record through the exact strict decoder BEFORE
        // writing a single byte so writer and verifier can never disagree on seq 0!
        let parsed_open_env = parse_strict_json(&line[..line.len() - 1]).map_err(|e| {
            invalid_data_error(format!(
                "wal_envelope: Open record failed strict decoder check: {e}"
            ))
        })?;
        let ev_v = parsed_open_env
            .as_object()
            .and_then(|o| o.get("ev"))
            .ok_or_else(|| invalid_data_error("wal_envelope: Open missing ev"))?;
        let _ = BoardWalEvent::from_value(ev_v).map_err(|e| {
            invalid_data_error(format!(
                "wal_envelope: Open record failed event decode check: {e}"
            ))
        })?;
        store.append_and_sync(line.as_bytes())?;
        let wal_len = line.len() as u64;
        let pub_labels = spec
            .replay_pub_meta
            .iter()
            .map(|p| (p.from.clone(), p.channel.clone()))
            .collect();
        let member_read_wal_bytes = vec![0u64; spec.members.len()];
        let poisoned = store.is_poisoned();
        Ok(Self {
            store,
            objects,
            trust,
            config,
            bindings,
            spec,
            core,
            pub_labels,
            member_read_wal_bytes,
            wal_len,
            next_seq: 1,
            last_hash: hash,
            close_reason: None,
            poisoned,
            quarantine_dir: None,
            truncated_tail_bytes: 0,
        })
    }

    pub fn open_with_stores(
        store: S,
        objects: O,
        quarantine_dir: Option<PathBuf>,
    ) -> io::Result<Self> {
        Self::open_with_stores_expected_mode(store, objects, quarantine_dir, None)
    }

    pub fn open_with_stores_expected_mode(
        mut store: S,
        objects: O,
        quarantine_dir: Option<PathBuf>,
        expected_mode: Option<BoardMode>,
    ) -> io::Result<Self> {
        let raw = store.read_bounded(MAX_BOARD_WAL_BYTES)?;
        let out = replay_board_raw(&raw, &objects)?.ok_or_else(|| {
            invalid_data_error("board WAL contains no complete records (missing Open)")
        })?;
        // Enforce trust/mode gate BEFORE any quarantine, truncation, or sync!
        if let Some(want) = expected_mode {
            if out.config.mode != want {
                return Err(invalid_data_error(format!(
                    "trust_mismatch: board mode is {:?}, expected {:?}",
                    out.config.mode, want
                )));
            }
        }
        let truncated_tail_bytes = out.truncated_tail.len() as u64;
        if truncated_tail_bytes > 0 {
            if out.core.is_closed() {
                return Err(invalid_data_error(
                    "sealed_tail: refusing to truncate trailing bytes after Close",
                ));
            }
            if let Some(dir) = &quarantine_dir {
                // Propagate quarantine failure WITHOUT truncating or discarding bytes!
                persist_quarantine_tail(dir, out.good_offset, &out.truncated_tail)?;
            }
            store.truncate_and_sync(out.good_offset)?;
        } else {
            // Re-sync clean prefix without gratuitous `set_len` (prevents spurious kqueue wakes).
            store.sync_only()?;
        }
        let poisoned = store.is_poisoned();
        Ok(Self {
            store,
            objects,
            trust: out.trust,
            config: out.config,
            bindings: out.bindings,
            spec: out.spec,
            core: out.core,
            pub_labels: out.pub_labels,
            member_read_wal_bytes: out.member_read_wal_bytes,
            wal_len: out.good_offset,
            next_seq: out.next_seq,
            last_hash: out.last_hash,
            close_reason: out.close_reason,
            poisoned,
            quarantine_dir,
            truncated_tail_bytes,
        })
    }

    fn append_encoded_line(&mut self, line: &str, hash: [u8; 32]) -> io::Result<(u64, [u8; 32])> {
        if self.poisoned || self.store.is_poisoned() {
            self.poisoned = true;
            return Err(io_error("board WAL is poisoned; reopen and recover"));
        }
        let line_len = line.len();
        if line_len > MAX_BOARD_WAL_RECORD_BYTES {
            return Err(invalid_data_error(format!(
                "wal_envelope: record exceeds per-record limit ({line_len} > {MAX_BOARD_WAL_RECORD_BYTES})"
            )));
        }
        let next_wal_len = self
            .wal_len
            .checked_add(line_len as u64)
            .filter(|&n| n <= MAX_BOARD_WAL_BYTES)
            .ok_or_else(|| {
                invalid_data_error(format!(
                    "wal_envelope: append would exceed aggregate WAL limit ({} + {line_len} > {MAX_BOARD_WAL_BYTES})",
                    self.wal_len
                ))
            })?;
        let seq = self.next_seq;
        if let Err(err) = self.store.append_and_sync(line.as_bytes()) {
            if self.store.is_poisoned() || err.kind() != io::ErrorKind::StorageFull {
                self.poisoned = true;
            }
            return Err(err);
        }
        self.wal_len = next_wal_len;
        self.next_seq += 1;
        self.last_hash = hash;
        Ok((seq, hash))
    }

    fn append_event(&mut self, ev: &BoardWalEvent) -> io::Result<(u64, [u8; 32])> {
        let (line, hash) = encode_board_wal_line(self.next_seq, &self.last_hash, ev)?;
        self.append_encoded_line(&line, hash)
    }

    pub fn grant_opening_batch(&mut self) -> io::Result<u64> {
        let mut prospective = self.core.clone();
        if !prospective.grant_opening_batch(self.core.attempt()) {
            return Err(invalid_data_error("BoardCore rejected opening batch Grant"));
        }
        let cut = self.next_seq - 1;
        let members: Vec<(String, u64)> = self
            .spec
            .member_names
            .iter()
            .map(|m| (m.clone(), 1))
            .collect();
        let ev = BoardWalEvent::Grant { members, cut };
        let (seq, _) = self.append_event(&ev)?;
        self.core = prospective;
        Ok(seq)
    }

    pub fn grant_member(&mut self, member: &str) -> io::Result<(u64, u64)> {
        let &m_idx = self
            .spec
            .member_to_idx
            .get(member)
            .ok_or_else(|| invalid_data_error(format!("unknown member '{member}'")))?;
        let mut prospective = self.core.clone();
        let turn = prospective
            .grant_member(self.core.attempt(), m_idx)
            .ok_or_else(|| invalid_data_error(format!("member '{member}' is not ready for Grant")))?;
        let cut = prospective.member_state(m_idx).grant_wal_cut;
        let ev = BoardWalEvent::Grant {
            members: vec![(member.to_owned(), turn)],
            cut,
        };
        let (seq, _) = self.append_event(&ev)?;
        self.core = prospective;
        Ok((seq, turn))
    }

    pub fn issue(&mut self, member: &str, n: u64, agent: &str) -> io::Result<u64> {
        let &m_idx = self
            .spec
            .member_to_idx
            .get(member)
            .ok_or_else(|| invalid_data_error(format!("unknown member '{member}'")))?;
        let a_idx = self.spec.member_agents[m_idx]
            .iter()
            .position(|a| a == agent)
            .ok_or_else(|| invalid_data_error(format!("unknown agent '{agent}' for '{member}'")))?;
        let mut prospective = self.core.clone();
        if !prospective.issue(self.core.attempt(), m_idx, n, a_idx) {
            return Err(invalid_data_error(format!(
                "BoardCore rejected Issue ({member}, {n}, {agent})"
            )));
        }
        let ev = BoardWalEvent::Issue {
            member: member.to_owned(),
            n,
            agent: agent.to_owned(),
        };
        let (seq, _) = self.append_event(&ev)?;
        self.core = prospective;
        Ok(seq)
    }

    pub fn finish(&mut self, member: &str, n: u64, exits: Vec<AgentExitObs>) -> io::Result<u64> {
        let &m_idx = self
            .spec
            .member_to_idx
            .get(member)
            .ok_or_else(|| invalid_data_error(format!("unknown member '{member}'")))?;
        let mut seen = BTreeSet::new();
        for ex in &exits {
            if !self.spec.member_agents[m_idx].iter().any(|a| a == &ex.agent) {
                return Err(invalid_data_error(format!(
                    "unknown agent '{}' for '{member}'",
                    ex.agent
                )));
            }
            if !seen.insert(ex.agent.clone()) {
                return Err(invalid_data_error(format!(
                    "duplicate exit entry for agent '{}'",
                    ex.agent
                )));
            }
        }
        let expected_agents: Vec<&String> = self.spec.member_agents[m_idx]
            .iter()
            .enumerate()
            .filter(|(ai, _)| {
                self.spec.agent_max_requests[self.spec.members[m_idx].agents_start + *ai] >= n
            })
            .map(|(_, name)| name)
            .collect();
        let all_ok = exits.len() == expected_agents.len()
            && expected_agents.iter().all(|name| {
                exits
                    .iter()
                    .any(|e| &e.agent == *name && e.status == AgentExitStatus::Ok)
            });
        let mut prospective = self.core.clone();
        if !prospective.finish(self.core.attempt(), m_idx, n, all_ok) {
            return Err(invalid_data_error(format!(
                "BoardCore rejected Finish ({member}, {n}, all_ok={all_ok})"
            )));
        }
        let ev = BoardWalEvent::Finish {
            member: member.to_owned(),
            n,
            exits,
        };
        let (seq, _) = self.append_event(&ev)?;
        self.core = prospective;
        Ok(seq)
    }

    /// Handles one transport-authenticated wire call (`raw_header` including trailing `\n` +
    /// `raw_body`) strictly using WAL-before-Core durability.
    pub fn handle_wire_frame(
        &mut self,
        member: &str,
        raw_header: &[u8],
        raw_body: &[u8],
    ) -> io::Result<CallDispatch> {
        self.handle_wire_frame_inner(member, raw_header, raw_body, false)
    }

    /// Records a bounded malformed/disconnected client input with `reply: null`.
    pub fn record_disconnected_malformed(
        &mut self,
        member: &str,
        raw_header: &[u8],
        raw_body: &[u8],
    ) -> io::Result<u64> {
        let d = self.handle_wire_frame_inner(member, raw_header, raw_body, true)?;
        Ok(d.seq)
    }

    fn non_wal_error_dispatch(code: BoardErrorCode) -> io::Result<CallDispatch> {
        let (reply_header, reply_body) = BoardWireReply::Error(code).encode_parts()?;
        Ok(CallDispatch {
            seq: 0,
            committed: false,
            result: CallResultRecord::Refused { error: code },
            reply_header,
            reply_body,
        })
    }

    fn handle_closed_local_readonly(
        &self,
        m_idx: usize,
        raw_header: &[u8],
        raw_body: &[u8],
    ) -> io::Result<CallDispatch> {
        let parsed = match parse_wire_request_header(raw_header) {
            Ok(req) => req,
            Err(_) => return Self::non_wal_error_dispatch(BoardErrorCode::Unavailable),
        };
        if raw_body.len() as u64 != parsed.expected_body_bytes() {
            return Self::non_wal_error_dispatch(BoardErrorCode::Invalid);
        }
        match parsed {
            BoardWireRequest::Read { after } => match self.core.read_closed_local(m_idx, after) {
                ReadResult::Err(err) => Self::non_wal_error_dispatch(err.into()),
                ReadResult::Ok { turn, entries, .. } => {
                    let write = sorted_write_channels(&self.spec, m_idx);
                    let mut json_entries = Vec::with_capacity(entries.len());
                    for e in &entries {
                        json_entries.push(ReadEntryJson {
                            i: e.local_index,
                            from: self.spec.member_names[e.from].clone(),
                            channel: self.spec.channel_names[e.channel].clone(),
                            bytes: e.body_bytes,
                            sha256: encode_hex(&halves_to_digest(e.body_hash)),
                        });
                    }
                    let count = json_entries.len() as u64;
                    let reply = BoardWireReply::Read {
                        turn,
                        write,
                        entries: json_entries,
                    };
                    match reply.encode_parts() {
                        Ok((reply_header, reply_body)) => Ok(CallDispatch {
                            seq: 0,
                            committed: false,
                            result: CallResultRecord::Read { after, count },
                            reply_header,
                            reply_body,
                        }),
                        Err(_) => Self::non_wal_error_dispatch(BoardErrorCode::TooLarge),
                    }
                }
            },
            BoardWireRequest::Get { i } => match self.core.get_closed_local(m_idx, i) {
                GetResult::Err(err) => Self::non_wal_error_dispatch(err.into()),
                GetResult::Found { entry, .. } => {
                    let digest = halves_to_digest(entry.body_hash);
                    let body = self.objects.get(&digest, entry.body_bytes)?;
                    let reply = BoardWireReply::Get { body };
                    match reply.encode_parts() {
                        Ok((reply_header, reply_body)) => Ok(CallDispatch {
                            seq: 0,
                            committed: false,
                            result: CallResultRecord::Get { local_index: i },
                            reply_header,
                            reply_body,
                        }),
                        Err(_) => Self::non_wal_error_dispatch(BoardErrorCode::TooLarge),
                    }
                }
            },
            BoardWireRequest::Post { .. } => {
                Self::non_wal_error_dispatch(BoardErrorCode::Unavailable)
            }
        }
    }

    fn handle_wire_frame_inner(
        &mut self,
        member: &str,
        raw_header: &[u8],
        raw_body: &[u8],
        disconnected: bool,
    ) -> io::Result<CallDispatch> {
        let &m_idx = self
            .spec
            .member_to_idx
            .get(member)
            .ok_or_else(|| invalid_data_error(format!("unknown member '{member}'")))?;
        if raw_header.len() > MAX_BOARD_HEADER_BYTES || raw_body.len() as u64 > MAX_BODY_BYTES {
            return Err(invalid_data_error("wire input exceeds admission ceiling"));
        }

        // Closed `LocalCooperative` boards serve `read` and `get` as pure read-only projections
        // without appending to the WAL or locking peers out of unread posts.
        if self.core.mode() == BoardMode::LocalCooperative && self.core.is_closed() && !disconnected
        {
            return self.handle_closed_local_readonly(m_idx, raw_header, raw_body);
        }

        let attempt = self.core.attempt();
        if !self.core.can_admit_call(attempt, m_idx) {
            if !self.core.is_closed()
                && !self.core.member_state(m_idx).retired
                && self.core.member_state(m_idx).calls_used >= self.core.max_calls_per_member()
            {
                return Self::non_wal_error_dispatch(BoardErrorCode::Exhausted);
            }
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "call not admitted (closed or retired)",
            ));
        }

        // Post-reserve guard: refuse `read`/`get` when `calls_left <= post_reserve` WITHOUT
        // appending a WAL record or debiting a call credit, so reading can never destroy a
        // writer's final post or bloat the WAL!
        if !disconnected && self.core.is_read_reserved_for_posts(m_idx) {
            if let Ok(BoardWireRequest::Read { .. } | BoardWireRequest::Get { .. }) =
                parse_wire_request_header(raw_header)
            {
                if raw_body.is_empty() {
                    return Self::non_wal_error_dispatch(BoardErrorCode::Exhausted);
                }
            }
        }

        // 1. Evaluate transition on a clone FIRST (never mutate live core before WAL sync!).
        let mut prospective = self.core.clone();
        let mut next_labels = self.pub_labels.clone();
        let (result, reply_opt, existing_reply_blob) = eval_call_on_core(
            &mut prospective,
            &self.spec,
            &mut next_labels,
            &self.objects,
            attempt,
            m_idx,
            raw_header,
            raw_body,
            disconnected,
        )?;

        // 2. Install & fsync any new request/reply CAS objects BEFORE WAL append.
        let req_blob = if raw_body.is_empty() {
            None
        } else {
            let h = self.objects.put(raw_body)?;
            Some(BlobRef {
                sha256: h,
                bytes: raw_body.len() as u64,
            })
        };
        let (reply_record, reply_header, reply_body) = match reply_opt {
            None => (None, Vec::new(), Vec::new()),
            Some(rep) => {
                let (hdr, body) = rep.encode_parts()?;
                let rep_blob = if body.is_empty() {
                    None
                } else if let Some(existing) = existing_reply_blob {
                    Some(existing)
                } else {
                    let h = self.objects.put(&body)?;
                    Some(BlobRef {
                        sha256: h,
                        bytes: body.len() as u64,
                    })
                };
                let rec = FrameRecord {
                    header_hex: encode_hex(&hdr),
                    body: rep_blob,
                };
                (Some(rec), hdr, body)
            }
        };

        let n = match self.core.mode() {
            BoardMode::LocalCooperative => 0,
            BoardMode::KvmLive | BoardMode::KvmReplay => self.core.member_state(m_idx).active_turn,
        };
        let ev = BoardWalEvent::Call {
            member: member.to_owned(),
            n,
            request: FrameRecord {
                header_hex: encode_hex(raw_header),
                body: req_blob,
            },
            reply: reply_record,
            result: result.clone(),
        };

        let (encoded_line, encoded_hash) =
            encode_board_wal_line(self.next_seq, &self.last_hash, &ev)?;
        let is_read_or_get = matches!(
            result,
            CallResultRecord::Read { .. } | CallResultRecord::Get { .. }
        );
        // Non-interfering per-member read/get WAL share: reserves 32 MiB of the 128 MiB WAL for
        // Open, posts, Grant/Issue/Finish, and Close; charges seq-width-normalized length so
        // hidden peer traffic crossing a power-of-10 `seq` boundary can NEVER alter this member's
        // read budget!
        let read_charge = if is_read_or_get {
            let charge = normalized_read_wal_charge(self.next_seq, encoded_line.len());
            let per_member_read_budget = READ_WAL_POOL_BYTES / (self.spec.members.len() as u64);
            if self.member_read_wal_bytes[m_idx].saturating_add(charge) > per_member_read_budget {
                return Self::non_wal_error_dispatch(BoardErrorCode::Exhausted);
            }
            charge
        } else {
            0
        };

        // 3. Append & fsync WAL record BEFORE committing prospective core state!
        let (seq, _) = self.append_encoded_line(&encoded_line, encoded_hash)?;
        if is_read_or_get {
            self.member_read_wal_bytes[m_idx] =
                self.member_read_wal_bytes[m_idx].saturating_add(read_charge);
        }
        self.core = prospective;
        self.pub_labels = next_labels;

        Ok(CallDispatch {
            seq,
            committed: true,
            result,
            reply_header,
            reply_body,
        })
    }

    /// Closes the board permanently and returns `(close_seq, derived_root, already_closed)`.
    /// Idempotent when already cleanly closed with the same `reason` (returns the derived root
    /// without appending another WAL record).
    pub fn close(&mut self, reason: CloseReason) -> io::Result<(u64, [u8; 32], bool)> {
        if self.core.is_closed() {
            if self.close_reason == Some(reason) {
                let root = self
                    .closed_root()?
                    .ok_or_else(|| io_error("missing closed root"))?;
                return Ok((self.next_seq - 1, root, true));
            }
            return Err(invalid_data_error(format!(
                "board already closed with different reason {:?}",
                self.close_reason
            )));
        }
        let mut prospective = self.core.clone();
        if !prospective.close(self.core.attempt(), reason) {
            return Err(invalid_data_error(format!(
                "BoardCore rejected Close({reason:?})"
            )));
        }
        let ev = BoardWalEvent::Close { reason };
        let (seq, _) = self.append_event(&ev)?;
        self.core = prospective;
        self.close_reason = Some(reason);
        let root = self
            .closed_root()?
            .ok_or_else(|| io_error("missing closed root"))?;
        Ok((seq, root, false))
    }

    /// Computes `root = sha256(exact closed WAL bytes)` once closed.
    pub fn closed_root(&self) -> io::Result<Option<[u8; 32]>> {
        if !self.core.is_closed() {
            return Ok(None);
        }
        let raw = self.store.read_bounded(MAX_BOARD_WAL_BYTES)?;
        Ok(Some(Sha256::digest(&raw).into()))
    }

    pub fn core(&self) -> &BoardCore {
        &self.core
    }

    pub fn spec(&self) -> &CompiledBoardSpec {
        &self.spec
    }

    pub fn config(&self) -> &BoardOpenConfig {
        &self.config
    }

    pub fn bindings(&self) -> &BoardBindings {
        &self.bindings
    }

    pub fn trust(&self) -> TrustDomain {
        self.trust
    }

    pub fn next_seq(&self) -> u64 {
        self.next_seq
    }

    pub fn wal_len(&self) -> u64 {
        self.wal_len
    }

    pub fn last_hash(&self) -> [u8; 32] {
        self.last_hash
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned || self.store.is_poisoned()
    }

    pub fn truncated_tail_bytes(&self) -> u64 {
        self.truncated_tail_bytes
    }

    pub fn store(&self) -> &S {
        &self.store
    }

    #[cfg(test)]
    pub fn store_mut(&mut self) -> &mut S {
        &mut self.store
    }

    pub fn objects(&self) -> &O {
        &self.objects
    }

    #[cfg(test)]
    pub fn objects_mut(&mut self) -> &mut O {
        &mut self.objects
    }

    pub fn ready_members(&self) -> Vec<String> {
        self.spec
            .member_names
            .iter()
            .enumerate()
            .filter(|(i, _)| self.core.is_member_ready(*i))
            .map(|(_, name)| name.clone())
            .collect()
    }
}

/// Strictly read-only offline verifier for `rsc-board/1` WAL bytes + `ObjectStore`.
/// Never reports `ok: true` when unverified/torn trailing bytes exist.
pub fn verify_board_wal<O: ObjectStore>(
    raw: &[u8],
    objects: &O,
) -> io::Result<BoardVerifySummary> {
    let out = replay_board_raw(raw, objects)?.ok_or_else(|| {
        invalid_data_error("board WAL contains no complete records (missing Open)")
    })?;
    let ready_members: Vec<String> = out
        .spec
        .member_names
        .iter()
        .enumerate()
        .filter(|(i, _)| out.core.is_member_ready(*i))
        .map(|(_, name)| name.clone())
        .collect();
    let truncated_tail_bytes = out.truncated_tail.len() as u64;
    let (status, ok, root) = if truncated_tail_bytes > 0 {
        (BoardStatus::TornTail, false, None)
    } else if out.core.is_closed() {
        (BoardStatus::Closed, true, Some(Sha256::digest(raw).into()))
    } else {
        (BoardStatus::LiveOpen, true, None)
    };
    Ok(BoardVerifySummary {
        ok,
        status,
        trust: out.trust,
        mode: out.config.mode,
        attempt: out.core.attempt(),
        events: out.next_seq,
        truncated_tail_bytes,
        last_hash: out.last_hash,
        closed: out.core.is_closed(),
        close_reason: out.close_reason,
        had_failure: out.core.had_failure(),
        root,
        wal_bytes: out.good_offset,
        publications: out.core.pub_len(),
        members: out.spec.member_names,
        ready_members,
    })
}

/// Pure read-only verification of a board directory (`board.wal` + `objects/`).
/// When `expected_root` is `Some(exp)`, requires a clean `Closed` board with zero trailing bytes
/// whose derived `sha256(board.wal)` equals `exp`.
pub fn verify_board_dir(
    board_dir: &Path,
    expected_root: Option<&[u8; 32]>,
) -> io::Result<BoardVerifySummary> {
    let wal_path = board_dir.join("board.wal");
    let f = open_regular_nofollow(&wal_path)?;
    let len = f.metadata()?.len();
    if len > MAX_BOARD_WAL_BYTES {
        return Err(invalid_data_error(format!(
            "board WAL exceeds size ceiling ({len} > {MAX_BOARD_WAL_BYTES})"
        )));
    }
    let mut raw = Vec::with_capacity(len as usize);
    f.take(MAX_BOARD_WAL_BYTES.saturating_add(1))
        .read_to_end(&mut raw)?;
    let objects = FileObjectStore::open_readonly(&board_dir.join("objects"))?;
    let summary = verify_board_wal(&raw, &objects)?;
    if let Some(exp) = expected_root {
        if summary.status != BoardStatus::Closed || summary.root != Some(*exp) {
            return Err(invalid_data_error(format!(
                "root_mismatch: expected sealed root {}, got status={} root={:?}",
                encode_hex(exp),
                summary.status.as_str(),
                summary.root.map(|r| encode_hex(&r))
            )));
        }
    }
    Ok(summary)
}

/// Shared locked preflight for `watch` (also directly unit-testable with fault-injected stores):
/// 1. Validates `LocalCooperative` trust BEFORE any quarantine/sync/mutation.
/// 2. Persists any torn tail (propagating errors) before truncation, or re-syncs clean WAL via
///    `sync_only` (without `set_len`) so no dirty record can ever emit `Ready`.
/// 3. Checks `Closed` BEFORE `Ready` (and refuses to advertise `Ready` when `calls_left <= reserve`).
pub fn check_board_watch_with_stores<S: WalStore, O: ObjectStore>(
    store: &mut S,
    objects: &O,
    quarantine_dir: Option<&Path>,
    member: &str,
    after_local: u64,
) -> io::Result<WatchState> {
    let raw = store.read_bounded(MAX_BOARD_WAL_BYTES)?;
    let out = replay_board_raw(&raw, objects)?.ok_or_else(|| {
        invalid_data_error("board WAL contains no complete records")
    })?;
    if out.config.mode != BoardMode::LocalCooperative {
        return Err(invalid_data_error(format!(
            "trust_mismatch: watch requires LocalCooperative mode, got {:?}",
            out.config.mode
        )));
    }
    if !out.truncated_tail.is_empty() {
        if out.core.is_closed() {
            return Err(invalid_data_error(
                "sealed_tail: trailing bytes after Close",
            ));
        }
        if let Some(dir) = quarantine_dir {
            persist_quarantine_tail(dir, out.good_offset, &out.truncated_tail)?;
        }
        store.truncate_and_sync(out.good_offset)?;
    } else {
        store.sync_only()?;
    }

    let &m_idx = out
        .spec
        .member_to_idx
        .get(member)
        .ok_or_else(|| invalid_data_error(format!("unknown member '{member}'")))?;
    let visible_total = out.core.visible_count(m_idx, u64::MAX);

    // Terminal closure ALWAYS takes priority over unread items!
    if out.core.is_closed() {
        return Ok(WatchState::Closed { visible_total });
    }
    let mr = out.core.member_state(m_idx);
    let calls_left = out.core.max_calls_per_member().saturating_sub(mr.calls_used);
    let post_reserve = if out.core.member_has_writable_channel(m_idx) {
        out.core.max_posts_per_member().saturating_sub(mr.fresh_posts)
    } else {
        0
    };
    if !out.core.can_admit_read_or_get(out.core.attempt(), m_idx) {
        return Ok(WatchState::Exhausted {
            visible_total,
            calls_left,
            post_reserve,
        });
    }
    if after_local > visible_total {
        return Ok(WatchState::InvalidCursor { visible_total });
    }
    if out.core.has_wake_after(m_idx, after_local, u64::MAX) {
        // Also verify the requested `read --after <after_local>` fits the member's remaining
        // normalized read-WAL share before advertising `Ready`, so `watch` never wakes a member
        // into an unlogged `Exhausted` read!
        let req_hdr = BoardWireRequest::Read { after: after_local }.encode_header_line()?;
        let mut sim_core = out.core.clone();
        let mut sim_labels = out.pub_labels.clone();
        let (res, rep_opt, _) = eval_call_on_core(
            &mut sim_core,
            &out.spec,
            &mut sim_labels,
            objects,
            out.core.attempt(),
            m_idx,
            &req_hdr,
            b"",
            false,
        )?;
        if let Some(rep) = rep_opt {
            if let Ok((hdr, _)) = rep.encode_parts() {
                let ev = BoardWalEvent::Call {
                    member: member.to_owned(),
                    n: 0,
                    request: FrameRecord {
                        header_hex: encode_hex(&req_hdr),
                        body: None,
                    },
                    reply: Some(FrameRecord {
                        header_hex: encode_hex(&hdr),
                        body: None,
                    }),
                    result: res,
                };
                if let Ok((encoded_line, _)) =
                    encode_board_wal_line(out.next_seq, &out.last_hash, &ev)
                {
                    let charge = normalized_read_wal_charge(out.next_seq, encoded_line.len());
                    let per_member_read_budget =
                        READ_WAL_POOL_BYTES / (out.spec.members.len() as u64);
                    if out.member_read_wal_bytes[m_idx].saturating_add(charge)
                        > per_member_read_budget
                    {
                        return Ok(WatchState::Exhausted {
                            visible_total,
                            calls_left,
                            post_reserve,
                        });
                    }
                }
            }
        }
        Ok(WatchState::Ready { visible_total })
    } else {
        Ok(WatchState::Waiting { visible_total })
    }
}

/// Inspects an existing local board directory under short exclusive `flock` (NEVER creating a
/// missing `board.wal`), re-syncs surviving bytes before advertising visibility, and returns
/// `WatchState`.
pub fn check_board_watch_predicate(
    board_dir: &Path,
    member: &str,
    after_local: u64,
) -> io::Result<WatchState> {
    let wal_path = board_dir.join("board.wal");
    let mut store = FileWalStore::open_existing(&wal_path)?;
    let objects = FileObjectStore::open_readonly(&board_dir.join("objects"))?;
    check_board_watch_with_stores(&mut store, &objects, Some(board_dir), member, after_local)
}

/// Derives a subtractive `ReplayOpenConfig` + referenced CAS blobs from a verified, closed,
/// live board WAL for an original `reader`.
pub fn build_replay_config<O: ObjectStore>(
    source_raw_wal: &[u8],
    source_objects: &O,
    reader: &str,
    max_requests: u64,
    cuts: Option<Vec<u64>>,
    keep: Option<&[u64]>,
) -> io::Result<(ReplayOpenConfig, Vec<Vec<u8>>)> {
    if max_requests == 0 || max_requests > MAX_BOARD_REQUESTS_PER_MEMBER {
        return Err(invalid_data_error(
            "replay max_requests out of range (1..=100)",
        ));
    }
    let out = replay_board_raw(source_raw_wal, source_objects)?
        .ok_or_else(|| invalid_data_error("source board WAL is empty"))?;
    if !out.core.is_closed() || !out.truncated_tail.is_empty() {
        return Err(invalid_data_error(
            "replay source must be a cleanly closed board",
        ));
    }
    if out.config.mode != BoardMode::KvmLive {
        return Err(invalid_data_error(
            "replay source must be a closed KVM live board",
        ));
    }
    let &r_idx = out
        .spec
        .member_to_idx
        .get(reader)
        .ok_or_else(|| invalid_data_error(format!("unknown replay reader '{reader}'")))?;
    let sealed_end = out.core.wal_seq() - 1;
    let resolved_cuts = match cuts {
        None => vec![sealed_end; max_requests as usize],
        Some(c) => {
            if c.len() as u64 != max_requests {
                return Err(invalid_data_error(
                    "replay cuts length must match max_requests",
                ));
            }
            for (i, &pos) in c.iter().enumerate() {
                if pos > sealed_end {
                    return Err(invalid_data_error("replay cut exceeds sealed source WAL end"));
                }
                if i > 0 && c[i - 1] > pos {
                    return Err(invalid_data_error("replay cuts must be nondecreasing"));
                }
            }
            c
        }
    };

    // Collect every publication originally addressed to `reader`.
    let mut reader_pubs: Vec<(u64, ReplaySourcePub)> = Vec::new();
    for pi in 0..out.core.pub_len() {
        let p = out.core.get_pub(pi);
        if has_bit(p.to_mask, r_idx) {
            let (from, channel) = out.pub_labels[pi].clone();
            reader_pubs.push((
                p.wal_pos,
                ReplaySourcePub {
                    wal_pos: p.wal_pos,
                    from,
                    channel,
                    body: BlobRef {
                        sha256: halves_to_digest(p.body_hash),
                        bytes: p.body_bytes,
                    },
                },
            ));
        }
    }

    let kept_pubs: Vec<ReplaySourcePub> = match keep {
        None => reader_pubs.into_iter().map(|(_, sp)| sp).collect(),
        Some(positions) => {
            if positions.len() > MAX_REPLAY_SOURCE_PUBS {
                return Err(invalid_data_error("replay keep exceeds 512 ceiling"));
            }
            for w in positions.windows(2) {
                if w[0] >= w[1] {
                    return Err(invalid_data_error(
                        "replay keep list must be strictly sorted and unique",
                    ));
                }
            }
            let mut selected = Vec::with_capacity(positions.len());
            for &pos in positions {
                let Some((_, sp)) = reader_pubs.iter().find(|(wp, _)| *wp == pos) else {
                    return Err(invalid_data_error(format!(
                        "replay keep position {pos} is not a publication in '{reader}'s released view"
                    )));
                };
                selected.push(sp.clone());
            }
            selected
        }
    };

    if kept_pubs.len() > MAX_REPLAY_SOURCE_PUBS {
        return Err(invalid_data_error("replay source_pubs exceeds 512 ceiling"));
    }

    let mut blobs = Vec::with_capacity(kept_pubs.len());
    for sp in &kept_pubs {
        blobs.push(source_objects.get(&sp.body.sha256, sp.body.bytes)?);
    }
    let root: [u8; 32] = Sha256::digest(source_raw_wal).into();
    Ok((
        ReplayOpenConfig {
            root,
            reader: reader.to_owned(),
            cuts: resolved_cuts,
            source_pubs: kept_pubs,
        },
        blobs,
    ))
}

/// Helper to build a default `LocalCooperative` `BoardOpenConfig` for `lab-board init`:
/// each member owns a channel named after itself with `to = wake = other members`.
pub fn local_cooperative_config(members: &[String]) -> io::Result<BoardOpenConfig> {
    if members.len() < 2 || members.len() > rules::board::MAX_BOARD_MEMBERS {
        return Err(invalid_data_error(
            "local board requires 2 to 32 distinct member names",
        ));
    }
    let mut sorted_members = members.to_vec();
    sorted_members.sort();
    for (i, m) in sorted_members.iter().enumerate() {
        if !lab_primitives::board::is_valid_board_name(m) {
            return Err(invalid_data_error(format!("invalid member name: {m}")));
        }
        if i > 0 && sorted_members[i - 1] == *m {
            return Err(invalid_data_error(format!("duplicate member name: {m}")));
        }
    }
    let mut channels = Vec::with_capacity(sorted_members.len());
    let mut member_cfgs = Vec::with_capacity(sorted_members.len());
    for m in &sorted_members {
        let others: Vec<String> = sorted_members
            .iter()
            .filter(|o| *o != m)
            .cloned()
            .collect();
        channels.push(lab_primitives::board::ChannelConfig {
            name: m.clone(),
            from: m.clone(),
            to: others.clone(),
            wake: others,
            allow: None,
        });
        member_cfgs.push(lab_primitives::board::MemberConfig {
            name: m.clone(),
            agents: Vec::new(),
        });
    }
    Ok(BoardOpenConfig {
        mode: BoardMode::LocalCooperative,
        channels,
        members: member_cfgs,
        limits: lab_primitives::board::BoardLimits::default(),
        replay: None,
    })
}

/// Writes an exact wire reply header+body to `out` (helper for CLI/tests).
pub fn write_wire_bytes(mut out: impl Write, header: &[u8], body: &[u8]) -> io::Result<()> {
    out.write_all(header)?;
    out.write_all(body)?;
    out.flush()
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use super::*;
    use std::collections::BTreeMap;

    #[derive(Clone, Default)]
    pub struct MemObjectStore {
        pub blobs: BTreeMap<[u8; 32], Vec<u8>>,
        pub fail_next_put: bool,
        pub corrupt_get: Option<[u8; 32]>,
    }

    impl ObjectStore for MemObjectStore {
        fn put(&mut self, bytes: &[u8]) -> io::Result<[u8; 32]> {
            if self.fail_next_put {
                self.fail_next_put = false;
                return Err(io::Error::new(io::ErrorKind::StorageFull, "injected CAS put error"));
            }
            let h: [u8; 32] = Sha256::digest(bytes).into();
            if let Some(prev) = self.blobs.get(&h) {
                if prev != bytes {
                    return Err(invalid_data_error("CAS digest collision/corruption"));
                }
            } else {
                self.blobs.insert(h, bytes.to_vec());
            }
            Ok(h)
        }

        fn get(&self, hash: &[u8; 32], expected_len: u64) -> io::Result<Vec<u8>> {
            if self.corrupt_get == Some(*hash) {
                return Err(invalid_data_error("injected corrupt CAS object"));
            }
            let b = self.blobs.get(hash).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("missing CAS object {}", encode_hex(hash)),
                )
            })?;
            if b.len() as u64 != expected_len {
                return Err(invalid_data_error("CAS length mismatch"));
            }
            let actual: [u8; 32] = Sha256::digest(b).into();
            if actual != *hash {
                return Err(invalid_data_error("CAS digest mismatch"));
            }
            Ok(b.clone())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{test_helpers::MemObjectStore, *};
    use lab_primitives::board::{AgentSlotConfig, ChannelConfig, MemberConfig};
    use std::collections::BTreeMap;

    #[derive(Clone, Default)]
    struct MemWalStore {
        bytes: Vec<u8>,
        synced: Vec<u8>,
        fail_next_append: Option<io::ErrorKind>,
        poisoned: bool,
    }

    impl WalStore for MemWalStore {
        fn read_all(&self) -> io::Result<Vec<u8>> {
            Ok(self.bytes.clone())
        }
        fn sync_only(&mut self) -> io::Result<()> {
            self.synced = self.bytes.clone();
            Ok(())
        }
        fn truncate_and_sync(&mut self, len: u64) -> io::Result<()> {
            self.bytes.truncate(len as usize);
            self.synced = self.bytes.clone();
            Ok(())
        }
        fn append_and_sync(&mut self, bytes: &[u8]) -> io::Result<()> {
            if let Some(kind) = self.fail_next_append.take() {
                if kind != io::ErrorKind::StorageFull {
                    self.poisoned = true;
                }
                return Err(io::Error::new(kind, "injected WAL append error"));
            }
            self.bytes.extend_from_slice(bytes);
            self.synced = self.bytes.clone();
            Ok(())
        }
        fn free_bytes(&self) -> io::Result<u64> {
            Ok(u64::MAX)
        }
        fn is_poisoned(&self) -> bool {
            self.poisoned
        }
    }

    fn live_two_peer_config() -> BoardOpenConfig {
        BoardOpenConfig {
            mode: BoardMode::KvmLive,
            channels: vec![
                ChannelConfig {
                    name: "a".into(),
                    from: "a".into(),
                    to: vec!["b".into()],
                    wake: vec!["b".into()],
                    allow: None,
                },
                ChannelConfig {
                    name: "b".into(),
                    from: "b".into(),
                    to: vec!["a".into()],
                    wake: vec!["a".into()],
                    allow: None,
                },
            ],
            members: vec![
                MemberConfig {
                    name: "a".into(),
                    agents: vec![AgentSlotConfig { name: "main".into(), max_requests: 2 }],
                },
                MemberConfig {
                    name: "b".into(),
                    agents: vec![AgentSlotConfig { name: "main".into(), max_requests: 2 }],
                },
            ],
            limits: Default::default(),
            replay: None,
        }
    }

    #[test]
    fn board_wal_commit_replay_and_wal_before_core_enforced() {
        let mut wal = BoardWal::create_with_stores(
            MemWalStore::default(),
            MemObjectStore::default(),
            TrustDomain::KvmComputer,
            1,
            live_two_peer_config(),
            BoardBindings {
                group: Some([0x11; 32]),
                runs: BTreeMap::from([("a".into(), "r0001".into()), ("b".into(), "r0002".into())]),
            },
        )
        .unwrap();

        wal.grant_opening_batch().unwrap();
        wal.issue("a", 1, "main").unwrap();
        wal.issue("b", 1, "main").unwrap();

        // Inject StorageFull on post -> live core MUST NOT mutate (WAL-before-Core)!
        let post_hdr = BoardWireRequest::Post {
            channel: "a".into(),
            key: 7,
            turn: 1,
            bytes: 5,
        }
        .encode_header_line()
        .unwrap();
        wal.store_mut().fail_next_append = Some(io::ErrorKind::StorageFull);
        assert!(wal.handle_wire_frame("a", &post_hdr, b"hello").is_err());
        assert_eq!(
            wal.core().pub_len(),
            0,
            "ack_not_durable: core mutated before WAL append succeeded"
        );
        assert_eq!(wal.core().member_state(0).calls_used, 0);

        // Retry succeeds cleanly.
        let disp = wal.handle_wire_frame("a", &post_hdr, b"hello").unwrap();
        assert_eq!(
            disp.result,
            CallResultRecord::Fresh { channel: "a".into(), key: 7 }
        );
        assert_eq!(wal.core().pub_len(), 1);

        // Finish B turn 1 -> B wakes for turn 2, reads dense entry i=1, gets exact bytes!
        wal.finish(
            "b",
            1,
            vec![AgentExitObs {
                agent: "main".into(),
                status: AgentExitStatus::Ok,
                evidence: None,
            }],
        )
        .unwrap();
        wal.finish(
            "a",
            1,
            vec![AgentExitObs {
                agent: "main".into(),
                status: AgentExitStatus::Ok,
                evidence: None,
            }],
        )
        .unwrap();
        assert_eq!(wal.ready_members(), vec!["b".to_owned()]);
        let (_, t2) = wal.grant_member("b").unwrap();
        assert_eq!(t2, 2);
        wal.issue("b", 2, "main").unwrap();

        let read_hdr = BoardWireRequest::Read { after: 0 }.encode_header_line().unwrap();
        let read_disp = wal.handle_wire_frame("b", &read_hdr, b"").unwrap();
        let read_val = parse_strict_json(
            std::str::from_utf8(&read_disp.reply_header[..read_disp.reply_header.len() - 1])
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            read_val["entries"][0]["i"].as_u64(),
            Some(1),
            "projection_leak: exposed global wal_pos instead of dense 1-based index"
        );
        let hello_digest: [u8; 32] = Sha256::digest(b"hello").into();
        assert_eq!(
            read_val["entries"][0]["sha256"].as_str(),
            Some(encode_hex(&hello_digest).as_str()),
            "read manifest must carry exact sha256"
        );

        let get_hdr = BoardWireRequest::Get { i: 1 }.encode_header_line().unwrap();
        let get_disp = wal.handle_wire_frame("b", &get_hdr, b"").unwrap();
        assert_eq!(get_disp.reply_body, b"hello");

        wal.finish(
            "b",
            2,
            vec![AgentExitObs {
                agent: "main".into(),
                status: AgentExitStatus::Ok,
                evidence: None,
            }],
        )
        .unwrap();
        let (close_seq, root, already) = wal.close(CloseReason::Normal).unwrap();
        assert!(!already);
        // Idempotent close returns exact same seq + root without appending!
        let (close_seq2, root2, already2) = wal.close(CloseReason::Normal).unwrap();
        assert!(already2);
        assert_eq!(close_seq2, close_seq);
        assert_eq!(root2, root);

        // Offline verify succeeds and matches root.
        let summary = verify_board_wal(&wal.store().bytes, wal.objects()).unwrap();
        assert!(summary.ok);
        assert_eq!(summary.status, BoardStatus::Closed);
        assert!(summary.closed);
        assert_eq!(summary.root, Some(root));
        assert_eq!(summary.publications, 1);

        // Missing final LF on Close -> TornTail with ok == false and root == None!
        let mut torn_close = wal.store().bytes.clone();
        torn_close.pop();
        let torn_summary = verify_board_wal(&torn_close, wal.objects()).unwrap();
        assert!(!torn_summary.ok);
        assert_eq!(torn_summary.status, BoardStatus::TornTail);
        assert_eq!(torn_summary.root, None);

        // Subtractive replay: keep=[] gives empty view; keep=[pub_wal_pos] gives exact bytes.
        let pub_pos = wal.core().get_pub(0).wal_pos;
        let (rc_empty, blobs_empty) =
            build_replay_config(&wal.store().bytes, wal.objects(), "b", 1, None, Some(&[])).unwrap();
        assert!(rc_empty.source_pubs.is_empty() && blobs_empty.is_empty());

        let (rc_one, blobs_one) = build_replay_config(
            &wal.store().bytes,
            wal.objects(),
            "b",
            1,
            None,
            Some(&[pub_pos]),
        )
        .unwrap();
        assert_eq!(rc_one.source_pubs.len(), 1);
        assert_eq!(blobs_one, vec![b"hello".to_vec()]);

        // B12 check: construct a KvmReplay WAL with an UNREAD replay CAS object (never fetched by
        // any Call!), then drop that CAS object. Without upfront `referenced_blobs()` checking,
        // `verify_board_wal` would erroneously return `Ok(...)`!
        let mut replay_objs = MemObjectStore::default();
        replay_objs.put(b"hello").unwrap();
        let replay_cfg = BoardOpenConfig {
            mode: BoardMode::KvmReplay,
            channels: Vec::new(),
            members: vec![MemberConfig {
                name: "b".into(),
                agents: vec![AgentSlotConfig { name: "main".into(), max_requests: 1 }],
            }],
            limits: Default::default(),
            replay: Some(rc_one),
        };
        let mut replay_wal = BoardWal::create_with_stores(
            MemWalStore::default(),
            replay_objs,
            TrustDomain::KvmComputer,
            1,
            replay_cfg,
            BoardBindings::default(),
        )
        .unwrap();
        replay_wal.close(CloseReason::Cancelled).unwrap();
        // Verify succeeds when unread blob is present.
        assert!(verify_board_wal(&replay_wal.store().bytes, replay_wal.objects()).is_ok());
        // Removing the unread replay CAS blob MUST fail with `unrooted_evidence`!
        let empty_objs = MemObjectStore::default();
        let err = verify_board_wal(&replay_wal.store().bytes, &empty_objs)
            .expect_err("unrooted_evidence: verifier accepted replay WAL with missing unread CAS object");
        assert!(
            err.to_string().contains("unrooted_evidence"),
            "missing unread replay CAS object must fail with unrooted_evidence: {err}"
        );
    }

    #[test]
    fn board_wal_size_envelope_and_per_member_read_budget() {
        // 1. Oversized `Open` (BOTH 301 KiB string exceeding MAX_JSON_STRING_BYTES=300 KiB AND
        //    320 KiB exceeding MAX_BOARD_WAL_RECORD_BYTES) MUST be rejected BEFORE writing!
        for bad_len in [301 * 1024usize, 320 * 1024usize] {
            let cfg = local_cooperative_config(&["a".into(), "b".into()]).unwrap();
            let big_bindings = BoardBindings {
                group: None,
                runs: BTreeMap::from([("a".into(), "r".repeat(bad_len)), ("b".into(), "local".into())]),
            };
            let store = MemWalStore::default();
            let err = BoardWal::create_with_stores(
                store,
                MemObjectStore::default(),
                TrustDomain::LocalCooperative,
                1,
                cfg,
                big_bindings,
            )
            .err()
            .unwrap_or_else(|| {
                panic!("wal_envelope: oversized Open record ({bad_len}B run string) must be rejected before writing")
            });
            assert!(
                err.to_string().contains("wal_envelope"),
                "wal_envelope expected for {bad_len}B, got: {err}"
            );
        }

        // 2. 32-member board (`m00..m31`): 15 posts each, then round-robin `read(after=0)` until
        //    every member hits its deterministic per-member read share (`READ_WAL_POOL_BYTES / 32`),
        //    then ALL 32 final (16th) posts, `close`, reopen, and `verify` MUST all succeed under 128 MiB!
        let members: Vec<String> = (0..32).map(|i| format!("m{i:02}")).collect();
        let cfg32 = local_cooperative_config(&members).unwrap();
        let mut wal = BoardWal::create_with_stores(
            MemWalStore::default(),
            MemObjectStore::default(),
            TrustDomain::LocalCooperative,
            1,
            cfg32,
            BoardBindings::default(),
        )
        .unwrap();
        for m in &members {
            for k in 1..=15u64 {
                let hdr = BoardWireRequest::Post {
                    channel: m.clone(),
                    key: k,
                    turn: 0,
                    bytes: 1,
                }
                .encode_header_line()
                .unwrap();
                let d = wal.handle_wire_frame(m, &hdr, b"x").unwrap();
                assert!(d.committed);
            }
        }
        let read_hdr = BoardWireRequest::Read { after: 0 }.encode_header_line().unwrap();
        let mut exhausted_members = vec![false; 32];
        let mut total_reads_admitted = 0u64;
        loop {
            let mut any_admitted = false;
            for (idx, m) in members.iter().enumerate() {
                if exhausted_members[idx] {
                    continue;
                }
                let pre_len = wal.wal_len();
                let d = wal.handle_wire_frame(m, &read_hdr, b"").unwrap();
                if d.committed {
                    total_reads_admitted += 1;
                    any_admitted = true;
                    assert!(
                        wal.wal_len() <= MAX_BOARD_WAL_BYTES,
                        "wal_envelope: committed read crossed 128 MiB ({})",
                        wal.wal_len()
                    );
                } else {
                    assert_eq!(
                        d.result,
                        CallResultRecord::Refused { error: BoardErrorCode::Exhausted }
                    );
                    assert_eq!(wal.wal_len(), pre_len, "unlogged read refusal must not grow WAL");
                    exhausted_members[idx] = true;
                }
            }
            if !any_admitted {
                break;
            }
        }
        assert!(total_reads_admitted > 500, "expected substantial reads admitted: {total_reads_admitted}");
        assert!(
            wal.wal_len() <= READ_WAL_POOL_BYTES + 2 * 1024 * 1024,
            "wal_envelope: read budget failed to leave headroom ({})",
            wal.wal_len()
        );

        // All 32 final posts MUST still succeed (credits & WAL headroom preserved)!
        for m in &members {
            let hdr = BoardWireRequest::Post {
                channel: m.clone(),
                key: 16,
                turn: 0,
                bytes: 1,
            }
            .encode_header_line()
            .unwrap();
            let d = wal.handle_wire_frame(m, &hdr, b"y").unwrap();
            assert!(d.committed);
            assert_eq!(d.result, CallResultRecord::Fresh { channel: m.clone(), key: 16 });
        }
        let (_, root, already) = wal.close(CloseReason::Normal).unwrap();
        assert!(!already);
        assert!(
            wal.wal_len() <= MAX_BOARD_WAL_BYTES,
            "wal_envelope: sealed 32-member board exceeded 128 MiB ({})",
            wal.wal_len()
        );
        assert_eq!(wal.wal_len() as usize, wal.store().bytes.len());

        // Reopen & verify MUST both succeed cleanly!
        let reopened =
            BoardWal::open_with_stores(wal.store().clone(), wal.objects().clone(), None)
                .expect("wal_envelope: acknowledged 32-member board must reopen cleanly");
        assert_eq!(reopened.closed_root().unwrap(), Some(root));
        let sum = verify_board_wal(&wal.store().bytes, wal.objects()).unwrap();
        assert!(sum.ok);
        assert_eq!(sum.root, Some(root));
        assert_eq!(sum.publications, 512);

        // 3. Synthetic KvmLive directory on disk with MISSING `objects/` and torn WAL:
        //    `open_local_in_dir` MUST return `trust_mismatch`, leave WAL intact, AND NOT create `objects/`!
        let tmp = std::env::temp_dir().join(format!(
            "lab-board-pretrust-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let kvm_mem = BoardWal::create_with_stores(
            MemWalStore::default(),
            MemObjectStore::default(),
            TrustDomain::KvmComputer,
            1,
            live_two_peer_config(),
            BoardBindings::default(),
        )
        .unwrap();
        let mut kvm_bytes = kvm_mem.store().bytes.clone();
        kvm_bytes.extend_from_slice(b"{\"torn\":1");
        fs::write(tmp.join("board.wal"), &kvm_bytes).unwrap();
        assert!(!tmp.join("objects").exists());

        let err = BoardWal::open_local_in_dir(&tmp)
            .err()
            .expect("trust_mismatch: open_local_in_dir accepted KvmLive dir");
        assert!(
            err.to_string().contains("trust_mismatch"),
            "trust_mismatch expected, got: {err}"
        );
        assert_eq!(
            fs::read(tmp.join("board.wal")).unwrap(),
            kvm_bytes,
            "KvmLive torn WAL was modified before trust check"
        );
        assert!(
            !tmp.join("objects").exists(),
            "open_local_in_dir created objects/ before trust check!"
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn board_wal_read_budget_is_seq_width_independent_and_watch_respects_it() {
        // Astra's exact paired noninterference regression:
        // 20-member local board `m00..m19`: peers `m01..m19` do 768 vs 769 empty reads (crossing
        // decimal `seq = 1000` one call earlier!), then each posts `x` 9 times with keys 1..=9.
        // `m00` reads `after=3` 118 times, reopens, and reads once more (call #119).
        // With seq-width normalization, BOTH runs MUST produce byte-for-byte identical replies
        // AND identical `WatchState` on every single call including across `seq = 1000`!
        let run_paired = |hidden_empty_reads: usize| -> (Vec<CallDispatch>, WatchState) {
            let members: Vec<String> = (0..20).map(|i| format!("m{i:02}")).collect();
            let cfg = local_cooperative_config(&members).unwrap();
            let mut wal = BoardWal::create_with_stores(
                MemWalStore::default(),
                MemObjectStore::default(),
                TrustDomain::LocalCooperative,
                1,
                cfg,
                BoardBindings::default(),
            )
            .unwrap();
            let read0 = BoardWireRequest::Read { after: 0 }.encode_header_line().unwrap();
            for r in 0..hidden_empty_reads {
                let peer = &members[1 + (r % 19)];
                let d = wal.handle_wire_frame(peer, &read0, b"").unwrap();
                assert!(d.committed);
            }
            for peer in &members[1..] {
                for k in 1..=9u64 {
                    let hdr = BoardWireRequest::Post {
                        channel: peer.clone(),
                        key: k,
                        turn: 0,
                        bytes: 1,
                    }
                    .encode_header_line()
                    .unwrap();
                    let d = wal.handle_wire_frame(peer, &hdr, b"x").unwrap();
                    assert!(d.committed);
                }
            }
            let read3 = BoardWireRequest::Read { after: 3 }.encode_header_line().unwrap();
            let mut dispatches = Vec::with_capacity(119);
            for _ in 0..118 {
                dispatches.push(wal.handle_wire_frame("m00", &read3, b"").unwrap());
            }
            // Reopen from durable store and verify seq-normalized read-WAL accounting survives replay!
            let mut reopened =
                BoardWal::open_with_stores(wal.store().clone(), wal.objects().clone(), None)
                    .unwrap();
            dispatches.push(reopened.handle_wire_frame("m00", &read3, b"").unwrap());
            // Check watch predicate for `m00` at `after = 3` right after read #119!
            let mut watch_store = reopened.store().clone();
            let ws = check_board_watch_with_stores(
                &mut watch_store,
                reopened.objects(),
                None,
                "m00",
                3,
            )
            .unwrap();
            // Seal and verify both runs cleanly!
            reopened.close(CloseReason::Normal).unwrap();
            assert!(verify_board_wal(&reopened.store().bytes, reopened.objects()).unwrap().ok);
            (dispatches, ws)
        };

        let (d768, ws768) = run_paired(768);
        let (d769, ws769) = run_paired(769);
        assert_eq!(d768.len(), d769.len());
        for (i, (a, b)) in d768.iter().zip(d769.iter()).enumerate() {
            assert_eq!(
                a.committed, b.committed,
                "seq_width_leak: read #{i} committed diverged ({} vs {})",
                a.committed, b.committed
            );
            assert_eq!(
                a.result, b.result,
                "seq_width_leak: read #{i} result diverged"
            );
            assert_eq!(
                a.reply_header, b.reply_header,
                "seq_width_leak: read #{i} reply bytes diverged"
            );
        }
        assert_eq!(ws768, ws769, "seq_width_leak: watch state diverged");
        // Verify watch returns Exhausted (NOT Ready) once m00's read-WAL share is exhausted for after=3!
        assert!(
            matches!(ws768, WatchState::Exhausted { .. }),
            "watch must return Exhausted (not Ready) once requested read suffix exceeds remaining read-WAL share, got {ws768:?}"
        );
    }

    #[test]
    fn board_wal_quarantine_failure_preserves_wal_and_dirty_watch_syncs() {
        let cfg = local_cooperative_config(&["a".into(), "b".into()]).unwrap();
        let mut wal = BoardWal::create_with_stores(
            MemWalStore::default(),
            MemObjectStore::default(),
            TrustDomain::LocalCooperative,
            1,
            cfg,
            BoardBindings::default(),
        )
        .unwrap();
        let post_hdr = BoardWireRequest::Post {
            channel: "a".into(),
            key: 1,
            turn: 0,
            bytes: 3,
        }
        .encode_header_line()
        .unwrap();
        wal.handle_wire_frame("a", &post_hdr, b"hey").unwrap();

        // 1. Dirty complete write (in `bytes` but NOT yet in `synced`): watch MUST sync before
        //    reporting `Ready` so a subsequent power cut cannot erase the triggering post!
        let mut dirty_store = wal.store().clone();
        dirty_store.synced.clear();
        let state = check_board_watch_with_stores(&mut dirty_store, wal.objects(), None, "b", 0)
            .unwrap();
        assert_eq!(state, WatchState::Ready { visible_total: 1 });
        assert_eq!(
            dirty_store.synced, dirty_store.bytes,
            "dirty_ready: watch emitted ready without syncing WAL"
        );

        // 2. Closed board with UNREAD posts MUST report `Closed`, NEVER `Ready`!
        wal.close(CloseReason::Normal).unwrap();
        let mut closed_store = wal.store().clone();
        let st_closed = check_board_watch_with_stores(
            &mut closed_store,
            wal.objects(),
            None,
            "b",
            0, // unread post #1 exists!
        )
        .unwrap();
        assert_eq!(
            st_closed,
            WatchState::Closed { visible_total: 1 },
            "closed_ready: watch reported ready on closed board with unread posts"
        );

        // 3. Closed LocalCooperative board still serves `read` and `get` without appending!
        let pre_len = wal.store().bytes.len();
        let read_hdr = BoardWireRequest::Read { after: 0 }.encode_header_line().unwrap();
        let rd = wal.handle_wire_frame("b", &read_hdr, b"").unwrap();
        assert!(!rd.committed);
        assert_eq!(wal.store().bytes.len(), pre_len);
        let get_hdr = BoardWireRequest::Get { i: 1 }.encode_header_line().unwrap();
        let gd = wal.handle_wire_frame("b", &get_hdr, b"").unwrap();
        assert!(!gd.committed);
        assert_eq!(gd.reply_body, b"hey");
        assert_eq!(wal.store().bytes.len(), pre_len);

        // 4. Quarantine failure (invalid non-directory quarantine path) MUST NOT truncate WAL!
        let tmp = std::env::temp_dir().join(format!(
            "lab-board-qfail-{}",
            std::process::id()
        ));
        let _ = fs::remove_file(&tmp);
        fs::write(&tmp, b"not-a-dir").unwrap();
        let mut torn_store = MemWalStore::default();
        // Start from an open board + torn tail bytes
        let open_cfg = local_cooperative_config(&["a".into(), "b".into()]).unwrap();
        let open_wal = BoardWal::create_with_stores(
            MemWalStore::default(),
            MemObjectStore::default(),
            TrustDomain::LocalCooperative,
            1,
            open_cfg,
            BoardBindings::default(),
        )
        .unwrap();
        torn_store.bytes = open_wal.store().bytes.clone();
        torn_store.bytes.extend_from_slice(b"{\"partial\":true");
        let original_torn = torn_store.bytes.clone();
        let res = BoardWal::open_with_stores(
            torn_store.clone(),
            open_wal.objects().clone(),
            Some(tmp.clone()),
        );
        let _ = fs::remove_file(&tmp);
        assert!(res.is_err(), "tail_lost: quarantine error must propagate");
        // Verify via watch helper on mutable ref that bytes were NOT truncated!
        let _ = fs::write(&tmp, b"not-a-dir");
        let wres = check_board_watch_with_stores(
            &mut torn_store,
            open_wal.objects(),
            Some(&tmp),
            "b",
            0,
        );
        let _ = fs::remove_file(&tmp);
        assert!(wres.is_err(), "tail_lost: watch quarantine error must propagate");
        assert_eq!(
            torn_store.bytes, original_torn,
            "tail_lost: WAL was truncated even though quarantine failed"
        );

        // 5. Local-trust gate MUST reject KvmLive board BEFORE repairing/truncating a torn tail!
        let kvm_wal = BoardWal::create_with_stores(
            MemWalStore::default(),
            MemObjectStore::default(),
            TrustDomain::KvmComputer,
            1,
            live_two_peer_config(),
            BoardBindings::default(),
        )
        .unwrap();
        let mut kvm_torn = kvm_wal.store().clone();
        kvm_torn.bytes.extend_from_slice(b"{\"torn\":1");
        let kvm_orig = kvm_torn.bytes.clone();
        let err = check_board_watch_with_stores(
            &mut kvm_torn,
            kvm_wal.objects(),
            None,
            "a",
            0,
        )
        .expect_err("trust_mismatch: watch accepted KvmLive board without local-trust check");
        assert!(
            err.to_string().contains("trust_mismatch"),
            "trust_mismatch expected, got: {err}"
        );
        assert_eq!(
            kvm_torn.bytes, kvm_orig,
            "trust_mismatch: KvmLive board was mutated before local-trust check"
        );
    }
}
