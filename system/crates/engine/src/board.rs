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
//! - Recovery streams the WAL (`BoardFold`). Most of it is done before waiting for the lock; that
//!   head start decides nothing. Under the lock it counts only if the WAL still begins with exactly
//!   the records it covered, and otherwise everything is folded again.
//! - Local-trust gate runs BEFORE any repair/sync/mutation.
//! - Torn trailing fragments on an unclosed board are persisted to an immutable
//!   `quarantine-<offset>-<hash12>.wal` file (fsynced + dir-synced) BEFORE truncating the WAL;
//!   quarantine errors propagate without discarding bytes. Clean prefixes are re-synced via
//!   `sync_only` without gratuitous `set_len`. Torn bytes after `Close` fail closed.
//! - `root = sha256(exact closed WAL bytes)` once `Close` has committed; never stored alongside
//!   the WAL (no `root.json` verdict file).

use crate::engine::{read_file_at, read_slice_at, FileWalStore, UnlockedWal, WalStore};
use lab_primitives::{
    board::{
        board_record_hash, decode_canonical_call, decode_hex_bytes_bounded, digest_to_halves,
        halves_to_digest, parse_strict_json, parse_wire_request_header, to_canonical_json, AgentExitObs,
        AgentExitStatus, BlobRef, BoardBindings, BoardErrorCode, BoardOpenConfig, BoardWalEvent,
        BoardWireReply, BoardWireRequest, CallResultRecord, CompiledBoardSpec, FileObjectStore,
        FrameRecord, ObjectStore, ReadEntryJson, ReplayOpenConfig, ReplaySourcePub, TrustDomain,
        BOARD_GENESIS_PREV_HASH, MAX_BOARD_HEADER_BYTES,
        MAX_BOARD_WAL_RECORD_BYTES, READ_WAL_POOL_BYTES,
    },
    hash::{decode_hex_32, encode_hex, hex_encodes, sha256, Sha256},
    io::{create_new_nofollow, fsync_dir, invalid_data_error, io_error, open_regular_nofollow},
};
use rules::board::{
    has_bit, BoardCore, BoardMode, CloseReason, GetResult, PostResult, ReadResult,
    MAX_BOARD_REQUESTS_PER_MEMBER, MAX_BODY_BYTES,
};
use serde_json::{json, Value};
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

// The wire header is bounded, the inbox is not. Board names are <=32 ASCII
// bytes and an entry is <240 bytes even for full-width u64 indices. Reserve
// 4 KiB for the write channels and header. Continue at the last local index.
const READ_PAGE: usize = (lab_primitives::board::MAX_BOARD_REPLY_BYTES as usize - 4096) / 240;
#[cfg(test)]
use lab_primitives::board::MAX_BOARD_WAL_BYTES;
/// Room for an unfinished record and one more of any legal size.
const FOLD_BUFFER_BYTES: usize = 2 * MAX_BOARD_WAL_RECORD_BYTES;

/// Contiguous local prefixes for a sequential client. Derived exclusively
/// from committed successful Calls; never a separate cursor file or WAL event.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadProgress {
    pub listed: u64,
    pub fetched: u64,
}

impl ReadProgress {
    fn observe(&mut self, result: &CallResultRecord) {
        match *result {
            CallResultRecord::Read { after, count } if after == self.listed => self.listed += count,
            CallResultRecord::Get { local_index } if local_index == self.fetched + 1
                && local_index <= self.listed => self.fetched += 1,
            _ => {}
        }
    }
}

struct ReplayedBoard {
    progress: Vec<ReadProgress>,
    trust: TrustDomain,
    config: BoardOpenConfig,
    bindings: BoardBindings,
    spec: CompiledBoardSpec,
    core: BoardCore,
    /// For every committed publication in `core`, its `(from_name, channel_name)` labels.
    pub_labels: Vec<(String, String)>,
    close_reason: Option<CloseReason>,
    /// Cumulative WAL bytes consumed by each member's committed `read`/`get` calls.
    member_read_wal_bytes: Vec<u64>,
}

/// The state after a prefix of whole WAL records, which can be carried on from there.
pub struct BoardFold {
    board: Option<ReplayedBoard>,
    next_seq: u64,
    last_hash: [u8; 32],
    good_offset: u64,
    /// Pin both the authority-bearing Open and the chain tip. Interior records and
    /// verified CAS objects are assumed immutable; a cold verify checks those again.
    open_line: Vec<u8>,
    last_line: Vec<u8>,
    /// Objects already checked against their digest and size: each is read once per fold.
    verified_objects: BTreeSet<([u8; 32], u64)>,
    /// SHA-256 of all bytes folded, kept only if the caller needs the root of a closed board.
    raw_hash: Option<Sha256>,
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

fn sorted_write_channels(spec: &CompiledBoardSpec, member_idx: usize) -> Vec<&str> {
    let mut out: Vec<&str> = spec
        .channels
        .iter()
        .enumerate()
        .filter(|(_, ch)| ch.from == member_idx)
        .map(|(i, _)| spec.channel_names[i].as_str())
        .collect();
    out.sort();
    out
}

/// A reply as it goes on the wire: the header line and, for `get`, which object follows it.
struct EncodedReply {
    header: Vec<u8>,
    body: Option<BlobRef>,
}

impl EncodedReply {
    fn new(reply: &BoardWireReply, body: Option<BlobRef>) -> io::Result<Self> {
        Ok(Self {
            header: reply.encode_header()?,
            body,
        })
    }

    fn record(&self) -> FrameRecord {
        FrameRecord {
            header_hex: encode_hex(&self.header),
            body: self.body,
        }
    }
}

/// Evaluates a wire frame against `core` (mutating `core` directly — caller MUST pass a clone
/// during live commit so WAL-before-Core is preserved, or pass the replay core during replay).
/// `body` names the request body, whose bytes the caller has hashed or checked against the CAS.
fn eval_call_on_core(
    core: &mut BoardCore,
    spec: &CompiledBoardSpec,
    pub_labels: &mut Vec<(String, String)>,
    attempt: u64,
    member_idx: usize,
    raw_header: &[u8],
    body: Option<BlobRef>,
    disconnected: bool,
) -> io::Result<(CallResultRecord, Option<EncodedReply>)> {
    if !core.can_admit_call(attempt, member_idx) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "call not admitted for member",
        ));
    }

    let refused = |code: BoardErrorCode| -> io::Result<(CallResultRecord, Option<EncodedReply>)> {
        let reply = EncodedReply::new(&BoardWireReply::Error(code), None)?;
        Ok((CallResultRecord::Refused { error: code }, Some(reply)))
    };
    let make_refusal = |core: &mut BoardCore, code: BoardErrorCode| {
        if !core.call_invalid(attempt, member_idx) {
            return Err(io_error("call_invalid rejected unexpectedly"));
        }
        if disconnected {
            return Ok((CallResultRecord::Refused { error: code }, None));
        }
        refused(code)
    };

    if disconnected {
        return make_refusal(core, BoardErrorCode::Invalid);
    }

    let parsed = match parse_wire_request_header(raw_header) {
        Ok(req) => req,
        Err(code) => return make_refusal(core, code),
    };

    if body.map_or(0, |b| b.bytes) != parsed.expected_body_bytes() {
        return make_refusal(core, BoardErrorCode::Invalid);
    }

    match parsed {
        BoardWireRequest::Read { after } => {
            let res = core
                .call_read(attempt, member_idx, after)
                .ok_or_else(|| io_error("call_read rejected"))?;
            match res {
                ReadResult::Err(err) => refused(err.into()),
                ReadResult::Ok {
                    turn,
                    entries,
                    ..
                } => {
                    let write = sorted_write_channels(spec, member_idx);
                    let mut json_entries = Vec::with_capacity(entries.len().min(READ_PAGE));
                    for e in entries.iter().take(READ_PAGE) {
                        let (from_name, chan_name) = match core.mode() {
                            BoardMode::KvmReplay => {
                                let meta = &spec.replay_pub_meta[e.channel];
                                (meta.from.as_str(), meta.channel.as_str())
                            }
                            BoardMode::KvmLive | BoardMode::LocalCooperative => (
                                spec.member_names[e.from].as_str(),
                                spec.channel_names[e.channel].as_str(),
                            ),
                        };
                        json_entries.push(ReadEntryJson {
                            i: e.local_index,
                            from: from_name,
                            channel: chan_name,
                            bytes: e.body_bytes,
                            sha256: halves_to_digest(e.body_hash),
                        });
                    }
                    let count = json_entries.len() as u64;
                    let reply = BoardWireReply::Read {
                        turn,
                        write,
                        entries: json_entries,
                    };
                    match EncodedReply::new(&reply, None) {
                        Ok(reply) => Ok((CallResultRecord::Read { after, count }, Some(reply))),
                        Err(_) => refused(BoardErrorCode::TooLarge),
                    }
                }
            }
        }
        BoardWireRequest::Get { i } => {
            let res = core
                .call_get(attempt, member_idx, i)
                .ok_or_else(|| io_error("call_get rejected"))?;
            match res {
                GetResult::Err(err) => refused(err.into()),
                GetResult::Found { entry, .. } => {
                    let blob = BlobRef {
                        sha256: halves_to_digest(entry.body_hash),
                        bytes: entry.body_bytes,
                    };
                    let reply = BoardWireReply::Get { body_bytes: blob.bytes };
                    match EncodedReply::new(&reply, Some(blob)) {
                        Ok(reply) => Ok((CallResultRecord::Get { local_index: i }, Some(reply))),
                        Err(_) => refused(BoardErrorCode::TooLarge),
                    }
                }
            }
        }
        BoardWireRequest::Post {
            channel,
            key,
            turn,
            bytes,
        } => {
            // The length check above matched a declared size of at least 1.
            let body = body.ok_or_else(|| io_error("post reached the core without a body"))?;
            let halves = digest_to_halves(&body.sha256);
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
                    let reply = EncodedReply::new(&BoardWireReply::Post { key }, None)?;
                    Ok((CallResultRecord::Fresh { channel, key }, Some(reply)))
                }
                PostResult::Retry { key, .. } => {
                    let reply = EncodedReply::new(&BoardWireReply::Post { key }, None)?;
                    Ok((CallResultRecord::Retry { channel, key }, Some(reply)))
                }
                PostResult::Err(err) => refused(err.into()),
            }
        }
    }
}

fn persist_quarantine_tail(dir: &Path, good_offset: u64, tail: &[u8]) -> io::Result<PathBuf> {
    let tail_hash: [u8; 32] = sha256(tail);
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

impl Default for BoardFold {
    fn default() -> Self {
        Self {
            board: None,
            next_seq: 0,
            last_hash: BOARD_GENESIS_PREV_HASH,
            good_offset: 0,
            open_line: Vec::new(),
            last_line: Vec::new(),
            verified_objects: BTreeSet::new(),
            raw_hash: None,
        }
    }
}

impl BoardFold {
    /// Folds every whole record between the current offset and `end`, holding at most
    /// `FOLD_BUFFER_BYTES` of the WAL at a time, and returns the bytes of an unfinished last record.
    /// After an error the fold is empty again: a half-applied record can never be carried on from.
    fn advance<O: ObjectStore>(
        &mut self,
        end: u64,
        read_at: impl Fn(u64, &mut [u8]) -> io::Result<usize>,
        objects: &O,
    ) -> io::Result<Vec<u8>> {
        let res = self.advance_inner(end, read_at, objects);
        if res.is_err() {
            *self = Self::default();
        }
        res
    }

    fn advance_inner<O: ObjectStore>(
        &mut self,
        end: u64,
        read_at: impl Fn(u64, &mut [u8]) -> io::Result<usize>,
        objects: &O,
    ) -> io::Result<Vec<u8>> {
        let left = end.saturating_sub(self.good_offset);
        let mut buf = vec![0u8; left.min(FOLD_BUFFER_BYTES as u64) as usize];
        // `buf[..held]` holds the WAL from `good_offset` on.
        let mut held = 0usize;
        loop {
            let left = end.saturating_sub(self.good_offset + held as u64);
            let want = left.min((buf.len() - held) as u64) as usize;
            let got = read_at(self.good_offset + held as u64, &mut buf[held..held + want])?;
            held += got;
            let mut used = 0usize;
            let mut last = 0..0;
            while let Some(len) = line_len(&buf[used..held]) {
                last = used..used + len;
                if self.next_seq == 0 {
                    self.open_line.extend_from_slice(&buf[last.clone()]);
                }
                self.fold_line(&buf[last.clone()], objects)?;
                used = last.end;
            }
            if !last.is_empty() {
                self.last_line.clear();
                self.last_line.extend_from_slice(&buf[last]);
            }
            buf.copy_within(used..held, 0);
            held -= used;
            if held > MAX_BOARD_WAL_RECORD_BYTES {
                return Err(invalid_data_error(format!(
                    "board WAL record or trailing fragment at seq {} exceeds record bound",
                    self.next_seq
                )));
            }
            if got == 0 {
                buf.truncate(held);
                return Ok(buf);
            }
        }
    }

    /// Reads ahead without the lock. A failure is not a finding, because a writer may be at work.
    fn head_start<O: ObjectStore>(&mut self, wal: &UnlockedWal, objects: &O) {
        if let Ok(end) = wal.byte_len() {
            let _ = self.advance(end, |off, buf| wal.read_at(off, buf), objects);
        }
    }

    /// With the WAL locked: folds what the head start has not seen, or everything if the WAL does
    /// not begin with what it saw. Returns the bytes of an unfinished last record.
    fn catch_up<S: WalStore, O: ObjectStore>(
        &mut self,
        store: &S,
        objects: &O,
    ) -> io::Result<Vec<u8>> {
        if !self.is_prefix_of(store)? {
            *self = Self::default();
        }
        self.advance(store.byte_len()?, |off, buf| store.read_at(off, buf), objects)
    }

    fn is_prefix_of_at(
        &self,
        read_at: impl Fn(u64, &mut [u8]) -> io::Result<usize>,
    ) -> io::Result<bool> {
        let mut there = vec![0u8; self.open_line.len()];
        if read_at(0, &mut there)? != there.len() || there != self.open_line {
            return Ok(false);
        }
        there.resize(self.last_line.len(), 0);
        let start = self.good_offset - self.last_line.len() as u64;
        let got = read_at(start, &mut there)?;
        Ok(got == there.len() && there == self.last_line)
    }

    fn is_prefix_of<S: WalStore>(&self, store: &S) -> io::Result<bool> {
        self.is_prefix_of_at(|off, buf| store.read_at(off, buf))
    }

    /// Checks one whole record against everything before it and applies it.
    fn fold_line<O: ObjectStore>(&mut self, chunk: &[u8], objects: &O) -> io::Result<()> {
        let seq = self.next_seq;
        if chunk.len() > MAX_BOARD_WAL_RECORD_BYTES {
            return Err(invalid_data_error(format!(
                "board WAL line seq {seq} exceeds record bound"
            )));
        }
        let (computed, ev) = match decode_canonical_call(chunk) {
            Some(rec) => {
                let computed = self.check_chain(rec.seq, &rec.prev, &rec.hash, rec.ev)?;
                (computed, rec.event)
            }
            None => self.decode_strict(chunk)?,
        };
        // Verify every referenced CAS object exists and matches its exact digest & size!
        for blob in ev.referenced_blobs() {
            if self.verified_objects.contains(&(blob.sha256, blob.bytes)) {
                continue;
            }
            objects.verify(&blob.sha256, blob.bytes).map_err(|e| {
                if !matches!(e.kind(), io::ErrorKind::InvalidData | io::ErrorKind::NotFound) {
                    return e; // transient filesystem error, not proof of corrupt evidence
                }
                invalid_data_error(format!(
                    "unrooted_evidence: missing or corrupt CAS object {} at seq {seq}: {e}",
                    encode_hex(&blob.sha256)
                ))
            })?;
            self.verified_objects.insert((blob.sha256, blob.bytes));
        }

        match ev {
            BoardWalEvent::Open {
                trust,
                attempt,
                config,
                bindings,
            } => {
                if seq != 0 || self.board.is_some() {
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
                self.board = Some(ReplayedBoard {
                    progress: vec![ReadProgress::default(); spec.members.len()],
                    trust,
                    config,
                    bindings,
                    spec,
                    core,
                    pub_labels,
                    close_reason: None,
                    member_read_wal_bytes,
                });
            }
            other => {
                let ReplayedBoard {
                    progress,
                    spec,
                    core,
                    pub_labels,
                    close_reason,
                    member_read_wal_bytes,
                    ..
                } = self
                    .board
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
                        if request.body.is_some_and(|b| b.bytes > MAX_BODY_BYTES) {
                            return Err(invalid_data_error(format!(
                                "Call request body exceeds max body ceiling at seq {seq}"
                            )));
                        }
                        let disconnected = reply.is_none();
                        let (got_result, got_reply) = eval_call_on_core(
                            core,
                            spec,
                            pub_labels,
                            attempt,
                            m_idx,
                            &raw_header,
                            request.body,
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
                            if core.max_calls_per_member() != u64::MAX && next_read > per_member_read_budget {
                                return Err(invalid_data_error(format!(
                                    "wal_envelope: member '{member}' exceeded per-member read WAL budget at seq {seq} ({next_read} > {per_member_read_budget})"
                                )));
                            }
                            member_read_wal_bytes[m_idx] = next_read;
                            progress[m_idx].observe(&got_result);
                        }
                        match (reply, got_reply) {
                            (None, None) => {}
                            (Some(rec_rep), Some(derived_rep)) => {
                                if rec_rep.body != derived_rep.body
                                    || !hex_encodes(&rec_rep.header_hex, &derived_rep.header)
                                {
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

        if let Some(raw_hash) = &mut self.raw_hash {
            raw_hash.update(chunk);
        }
        self.good_offset += chunk.len() as u64;
        self.next_seq += 1;
        self.last_hash = computed;
        Ok(())
    }

    fn check_chain(
        &self,
        seq: u64,
        prev: &[u8; 32],
        hash: &[u8; 32],
        canonical_ev: &str,
    ) -> io::Result<[u8; 32]> {
        if seq != self.next_seq {
            return Err(invalid_data_error(format!(
                "board WAL seq mismatch: expected {}, got {seq}",
                self.next_seq
            )));
        }
        if *prev != self.last_hash {
            return Err(invalid_data_error(format!(
                "board WAL prev hash mismatch at seq {seq}"
            )));
        }
        let computed = board_record_hash(seq, &self.last_hash, canonical_ev);
        if *hash != computed {
            return Err(invalid_data_error(format!(
                "board WAL hash mismatch at seq {seq}"
            )));
        }
        Ok(computed)
    }

    /// The reference decoder, for every record that `decode_canonical_call` does not take: parses
    /// strict JSON, then requires the line to be exactly the canonical form of what was parsed.
    fn decode_strict(&self, chunk: &[u8]) -> io::Result<([u8; 32], BoardWalEvent)> {
        let expected_seq = self.next_seq;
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
        let prev_str = env_obj
            .get("prev")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid_data_error(format!("board WAL seq {seq} missing prev")))?;
        let prev_bytes = decode_hex_32(prev_str)
            .ok_or_else(|| invalid_data_error(format!("board WAL seq {seq} malformed prev")))?;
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
        let computed = self.check_chain(seq, &prev_bytes, &hash_bytes, &canonical_ev)?;
        let canonical_line = to_canonical_json(&env_val)?;
        if line_no_lf != canonical_line {
            return Err(invalid_data_error(format!(
                "board WAL seq {seq} is not in canonical JSON form"
            )));
        }

        Ok((computed, BoardWalEvent::from_value(ev_val)?))
    }
}

/// Length of the first line of `bytes`, with its `\n`, if there is a whole one.
fn line_len(bytes: &[u8]) -> Option<usize> {
    if bytes.is_empty() {
        return None;
    }
    // SAFETY: `memchr` reads at most `bytes.len()` bytes from a non-empty valid slice, and the
    // pointer it returns is null or points into that slice.
    let at = unsafe { libc::memchr(bytes.as_ptr().cast(), i32::from(b'\n'), bytes.len()) };
    (!at.is_null()).then(|| at as usize - bytes.as_ptr() as usize + 1)
}

fn no_complete_records() -> io::Error {
    invalid_data_error("board WAL contains no complete records (missing Open)")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OpenHeaderMeta {
    trust: TrustDomain,
    mode: BoardMode,
    attempt: u64,
    group: Option<[u8; 32]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpenGate {
    Any,
    Mode(BoardMode),
    Kvm {
        mode: BoardMode,
        attempt: u64,
        group: [u8; 32],
    },
}

impl OpenGate {
    fn check(self, meta: &OpenHeaderMeta) -> io::Result<()> {
        match self {
            OpenGate::Any => Ok(()),
            OpenGate::Mode(want) => {
                if meta.mode != want {
                    return Err(invalid_data_error(format!(
                        "trust_mismatch: board mode is {:?}, expected {:?}",
                        meta.mode, want
                    )));
                }
                Ok(())
            }
            OpenGate::Kvm {
                mode,
                attempt,
                group,
            } => {
                if meta.trust != TrustDomain::KvmComputer {
                    return Err(invalid_data_error(format!(
                        "trust_mismatch: board trust is {:?}, expected KvmComputer",
                        meta.trust
                    )));
                }
                if meta.mode != mode {
                    return Err(invalid_data_error(format!(
                        "trust_mismatch: board mode is {:?}, expected {:?}",
                        meta.mode, mode
                    )));
                }
                if meta.attempt != attempt {
                    return Err(invalid_data_error(format!(
                        "attempt_mismatch: board attempt is {}, expected {attempt}",
                        meta.attempt
                    )));
                }
                if meta.group != Some(group) {
                    return Err(invalid_data_error(format!(
                        "group_mismatch: board group is {:?}, expected {}",
                        meta.group.map(|g| encode_hex(&g)),
                        encode_hex(&group),
                    )));
                }
                Ok(())
            }
        }
    }

    fn matches_board(self, b: &ReplayedBoard) -> bool {
        let meta = OpenHeaderMeta {
            trust: b.trust,
            mode: b.config.mode,
            attempt: b.core.attempt(),
            group: b.bindings.group,
        };
        self.check(&meta).is_ok()
    }
}

/// Reads seq 0 (`Open`) trust/mode/attempt/group directly via `read_at` without opening or
/// creating `objects/`.
fn peek_open_header_at(
    read_at: impl Fn(u64, &mut [u8]) -> io::Result<usize>,
) -> io::Result<OpenHeaderMeta> {
    let mut raw = Vec::new();
    // Any real `Open` fits the first size; the second is the most a record may have.
    for size in [16 * 1024, MAX_BOARD_WAL_RECORD_BYTES + 1] {
        raw.resize(size, 0);
        let got = read_at(0, &mut raw)?;
        raw.truncate(got);
        if got < size || line_len(&raw).is_some() {
            break;
        }
    }
    let Some(len) = line_len(&raw) else {
        if raw.len() > MAX_BOARD_WAL_RECORD_BYTES {
            return Err(invalid_data_error(
                "board WAL line seq 0 exceeds record bound",
            ));
        }
        return Err(no_complete_records());
    };
    let first_chunk = &raw[..len];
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
        BoardWalEvent::Open {
            trust,
            attempt,
            config,
            bindings,
        } => Ok(OpenHeaderMeta {
            trust,
            mode: config.mode,
            attempt,
            group: bindings.group,
        }),
        _ => Err(invalid_data_error("board WAL seq 0 is not Open")),
    }
}

/// Reads seq 0 (`Open`) header metadata directly from the WAL without opening or creating `objects/`.
fn peek_open_header<S: WalStore>(store: &S) -> io::Result<OpenHeaderMeta> {
    peek_open_header_at(|off, buf| store.read_at(off, buf))
}

/// Reads seq 0 (`Open`) mode directly from the WAL without opening or creating `objects/`.
fn peek_open_mode<S: WalStore>(store: &S) -> io::Result<BoardMode> {
    Ok(peek_open_header(store)?.mode)
}

/// Runs a speculative unlocked `head_start` only after verifying seq 0 satisfies `gate`
/// (or reusing an already-validated prefix fold), so `open_objects` is NEVER called on a
/// wrong-trust/mode/attempt/group dir.
fn prelock_head_start<O: ObjectStore>(
    fold: &mut BoardFold,
    wal: &UnlockedWal,
    gate: OpenGate,
    open_objects: impl FnOnce() -> io::Result<O>,
) {
    let already_ok = match gate {
        OpenGate::Any => true,
        OpenGate::Mode(_) | OpenGate::Kvm { .. } => {
            let fold_ok = fold.board.as_ref().is_some_and(|b| gate.matches_board(b))
                && fold
                    .is_prefix_of_at(|off, buf| wal.read_at(off, buf))
                    .unwrap_or(false);
            if !fold_ok {
                *fold = BoardFold::default();
            }
            fold_ok
                || peek_open_header_at(|off, buf| wal.read_at(off, buf))
                    .ok()
                    .is_some_and(|meta| gate.check(&meta).is_ok())
        }
    };
    if already_ok {
        if let Ok(objects) = open_objects() {
            fold.head_start(wal, &objects);
        }
    }
}

/// Hash-chained single-writer board WAL paired with a content-addressed `ObjectStore`.
pub struct BoardWal<S: WalStore, O: ObjectStore> {
    progress: Vec<ReadProgress>,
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
    open_line: Vec<u8>,
    last_line: Vec<u8>,
    verified_objects: BTreeSet<([u8; 32], u64)>,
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
        // A torn Open fits in one frame. Never load an established log into RAM.
        let existing = store.read_bounded(MAX_BOARD_WAL_RECORD_BYTES as u64)?;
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
        let mut fold = BoardFold::default();
        Self::open_in_dir_gated(board_dir, OpenGate::Any, &mut fold)
    }

    /// Opens an existing `LocalCooperative` board directory, enforcing the local-trust gate
    /// BEFORE any quarantine, truncation, sync, or mutation.
    pub fn open_local_in_dir(board_dir: &Path) -> io::Result<Self> {
        let mut fold = BoardFold::default();
        Self::open_in_dir_gated(board_dir, OpenGate::Mode(BoardMode::LocalCooperative), &mut fold)
    }

    /// Opens an existing KVM (`KvmLive` or `KvmReplay`) board directory carrying a warm
    /// `BoardFold`, enforcing trust, mode, attempt, and group BEFORE opening `objects/` or
    /// repairing/truncating any torn tail.
    pub fn open_kvm_with_fold(
        board_dir: &Path,
        expected_mode: BoardMode,
        expected_attempt: u64,
        expected_group: &[u8; 32],
        fold: &mut BoardFold,
    ) -> io::Result<Self> {
        if !matches!(expected_mode, BoardMode::KvmLive | BoardMode::KvmReplay) {
            return Err(invalid_data_error(format!(
                "trust_mismatch: open_kvm_with_fold requires KvmLive or KvmReplay, got {:?}",
                expected_mode
            )));
        }
        Self::open_in_dir_gated(
            board_dir,
            OpenGate::Kvm {
                mode: expected_mode,
                attempt: expected_attempt,
                group: *expected_group,
            },
            fold,
        )
    }

    fn open_in_dir_gated(
        board_dir: &Path,
        gate: OpenGate,
        fold: &mut BoardFold,
    ) -> io::Result<Self> {
        let meta = fs::symlink_metadata(board_dir)?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(invalid_data_error("board path is not a real directory"));
        }
        let wal = UnlockedWal::open(&board_dir.join("board.wal"))?;
        let objects_dir = board_dir.join("objects");
        // Fold what is there before waiting for the lock, so that peers do this work side by side —
        // but never open or read `objects/` unless seq 0 satisfies `gate`.
        prelock_head_start(fold, &wal, gate, || {
            FileObjectStore::open_readonly(&objects_dir)
        });
        let store = wal.lock()?;
        // Enforce trust/mode/attempt/group gate BEFORE opening or touching `objects/`!
        let still_matching = match gate {
            OpenGate::Any => true,
            OpenGate::Mode(_) | OpenGate::Kvm { .. } => {
                fold.board.as_ref().is_some_and(|b| gate.matches_board(b))
                    && fold.is_prefix_of(&store)?
            }
        };
        if !still_matching {
            let header_meta = peek_open_header(&store)?;
            gate.check(&header_meta)?;
        }
        let objects = FileObjectStore::open_existing(&objects_dir)?;
        let carried = std::mem::take(fold);
        Self::open_with_fold(store, objects, Some(board_dir.to_path_buf()), gate, carried)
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
        let mut verified_objects = BTreeSet::new();
        for blob in open_ev.referenced_blobs() {
            objects.verify(&blob.sha256, blob.bytes).map_err(|e| {
                if !matches!(e.kind(), io::ErrorKind::InvalidData | io::ErrorKind::NotFound) {
                    return e; // transient filesystem error, not proof of corrupt evidence
                }
                invalid_data_error(format!(
                    "unrooted_evidence: missing replay CAS object {}: {e}",
                    encode_hex(&blob.sha256)
                ))
            })?;
            verified_objects.insert((blob.sha256, blob.bytes));
        }
        let (line, hash) = encode_board_wal_line(0, &BOARD_GENESIS_PREV_HASH, &open_ev)?;
        if line.len() > MAX_BOARD_WAL_RECORD_BYTES {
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
        let last_line = line.into_bytes();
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
            progress: vec![ReadProgress::default(); member_read_wal_bytes.len()],
            member_read_wal_bytes,
            wal_len,
            next_seq: 1,
            last_hash: hash,
            open_line: last_line.clone(),
            last_line,
            verified_objects,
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
        Self::open_with_fold(store, objects, quarantine_dir, OpenGate::Any, BoardFold::default())
    }

    /// `store` is locked. `fold` is a head start or empty.
    fn open_with_fold(
        mut store: S,
        objects: O,
        quarantine_dir: Option<PathBuf>,
        gate: OpenGate,
        mut fold: BoardFold,
    ) -> io::Result<Self> {
        let truncated_tail = fold.catch_up(&store, &objects)?;
        let out = fold.board.ok_or_else(no_complete_records)?;
        // Enforce trust/mode/attempt/group gate BEFORE any quarantine, truncation, or sync!
        gate.check(&OpenHeaderMeta {
            trust: out.trust,
            mode: out.config.mode,
            attempt: out.core.attempt(),
            group: out.bindings.group,
        })?;
        let truncated_tail_bytes = truncated_tail.len() as u64;
        if truncated_tail_bytes > 0 {
            if out.core.is_closed() {
                return Err(invalid_data_error(
                    "sealed_tail: refusing to truncate trailing bytes after Close",
                ));
            }
            if let Some(dir) = &quarantine_dir {
                // Propagate quarantine failure WITHOUT truncating or discarding bytes!
                persist_quarantine_tail(dir, fold.good_offset, &truncated_tail)?;
            }
            store.truncate_and_sync(fold.good_offset)?;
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
            progress: out.progress,
            wal_len: fold.good_offset,
            next_seq: fold.next_seq,
            last_hash: fold.last_hash,
            open_line: fold.open_line,
            last_line: fold.last_line,
            verified_objects: fold.verified_objects,
            close_reason: out.close_reason,
            poisoned,
            quarantine_dir,
            truncated_tail_bytes,
        })
    }

    /// Drops the WAL lock and returns a warm `BoardFold` covering every committed record so far
    /// (or an empty fold if this handle was poisoned), so callers such as `board-serve` can reuse
    /// folded state across consecutive connections without cold re-replay.
    pub fn into_fold(self) -> BoardFold {
        if self.is_poisoned() {
            return BoardFold::default();
        }
        BoardFold {
            board: Some(ReplayedBoard {
                trust: self.trust,
                config: self.config,
                bindings: self.bindings,
                spec: self.spec,
                core: self.core,
                pub_labels: self.pub_labels,
                close_reason: self.close_reason,
                member_read_wal_bytes: self.member_read_wal_bytes,
                progress: self.progress,
            }),
            next_seq: self.next_seq,
            last_hash: self.last_hash,
            good_offset: self.wal_len,
            open_line: self.open_line,
            last_line: self.last_line,
            verified_objects: self.verified_objects,
            raw_hash: None,
        }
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
            .ok_or_else(|| invalid_data_error("board log offset overflow"))?;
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
        self.last_line.clear();
        self.last_line.extend_from_slice(line.as_bytes());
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
        let reply_header = BoardWireReply::Error(code).encode_header()?;
        Ok(CallDispatch {
            seq: 0,
            committed: false,
            result: CallResultRecord::Refused { error: code },
            reply_header,
            reply_body: Vec::new(),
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
                    let mut json_entries = Vec::with_capacity(entries.len().min(READ_PAGE));
                    for e in entries.iter().take(READ_PAGE) {
                        json_entries.push(ReadEntryJson {
                            i: e.local_index,
                            from: &self.spec.member_names[e.from],
                            channel: &self.spec.channel_names[e.channel],
                            bytes: e.body_bytes,
                            sha256: halves_to_digest(e.body_hash),
                        });
                    }
                    let count = json_entries.len() as u64;
                    let reply = BoardWireReply::Read {
                        turn,
                        write,
                        entries: json_entries,
                    };
                    match reply.encode_header() {
                        Ok(reply_header) => Ok(CallDispatch {
                            seq: 0,
                            committed: false,
                            result: CallResultRecord::Read { after, count },
                            reply_header,
                            reply_body: Vec::new(),
                        }),
                        Err(_) => Self::non_wal_error_dispatch(BoardErrorCode::TooLarge),
                    }
                }
            },
            BoardWireRequest::Get { i } => match self.core.get_closed_local(m_idx, i) {
                GetResult::Err(err) => Self::non_wal_error_dispatch(err.into()),
                GetResult::Found { entry, .. } => {
                    let digest = halves_to_digest(entry.body_hash);
                    let reply_body = self.objects.get(&digest, entry.body_bytes)?;
                    let reply = BoardWireReply::Get { body_bytes: entry.body_bytes };
                    match reply.encode_header() {
                        Ok(reply_header) => Ok(CallDispatch {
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
        let req_blob = (!raw_body.is_empty()).then(|| BlobRef {
            sha256: sha256(raw_body),
            bytes: raw_body.len() as u64,
        });
        let (result, reply) = eval_call_on_core(
            &mut prospective,
            &self.spec,
            &mut next_labels,
            attempt,
            m_idx,
            raw_header,
            req_blob,
            disconnected,
        )?;
        // A `get` replies with an object that must still be there and intact.
        let reply_body = match reply.as_ref().and_then(|r| r.body) {
            Some(blob) => {
                let bytes = self.objects.get(&blob.sha256, blob.bytes)?;
                self.verified_objects.insert((blob.sha256, blob.bytes));
                bytes
            }
            None => Vec::new(),
        };

        // 2. Install & fsync any new request CAS object BEFORE WAL append.
        if let Some(blob) = req_blob {
            self.objects.put(raw_body)?;
            self.verified_objects.insert((blob.sha256, blob.bytes));
        }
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
            reply: reply.as_ref().map(EncodedReply::record),
            result: result.clone(),
        };

        let (encoded_line, encoded_hash) =
            encode_board_wal_line(self.next_seq, &self.last_hash, &ev)?;
        let is_read_or_get = matches!(
            result,
            CallResultRecord::Read { .. } | CallResultRecord::Get { .. }
        );
        // Legacy numerical-budget boards only: a per-member read/get WAL share reserves 32 MiB of the 128 MiB WAL for
        // Open, posts, Grant/Issue/Finish, and Close; charges seq-width-normalized length so
        // hidden peer traffic crossing a power-of-10 `seq` boundary can NEVER alter this member's
        // read budget!
        let read_charge = if is_read_or_get {
            let charge = normalized_read_wal_charge(self.next_seq, encoded_line.len());
            let per_member_read_budget = READ_WAL_POOL_BYTES / (self.spec.members.len() as u64);
            if self.core.max_calls_per_member() != u64::MAX && self.member_read_wal_bytes[m_idx].saturating_add(charge) > per_member_read_budget {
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
        self.progress[m_idx].observe(&result);

        Ok(CallDispatch {
            seq,
            committed: true,
            result,
            reply_header: reply.map(|r| r.header).unwrap_or_default(),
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
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; FOLD_BUFFER_BYTES];
        let mut offset = 0u64;
        loop {
            let got = self.store.read_at(offset, &mut buf)?;
            if got == 0 {
                return Ok(Some(hasher.finalize()));
            }
            hasher.update(&buf[..got]);
            offset += got as u64;
        }
    }

    pub fn read_progress(&self, member: usize) -> ReadProgress {
        self.progress[member]
    }

    pub fn close_reason(&self) -> Option<CloseReason> {
        self.close_reason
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
    verify_stream(raw.len() as u64, |off, buf| read_slice_at(raw, off, buf), objects)
}

/// Verifies the first `len` bytes of a WAL from a single pass over them, always from seq 0.
fn verify_stream<O: ObjectStore>(
    len: u64,
    read_at: impl Fn(u64, &mut [u8]) -> io::Result<usize>,
    objects: &O,
) -> io::Result<BoardVerifySummary> {
    let mut fold = BoardFold {
        raw_hash: Some(Sha256::new()),
        ..BoardFold::default()
    };
    let truncated_tail_bytes = fold.advance(len, read_at, objects)?.len() as u64;
    let out = fold.board.ok_or_else(no_complete_records)?;
    let ready_members: Vec<String> = out
        .spec
        .member_names
        .iter()
        .enumerate()
        .filter(|(i, _)| out.core.is_member_ready(*i))
        .map(|(_, name)| name.clone())
        .collect();
    let (status, ok, root) = if truncated_tail_bytes > 0 {
        (BoardStatus::TornTail, false, None)
    } else if out.core.is_closed() {
        (BoardStatus::Closed, true, fold.raw_hash.map(Sha256::finalize))
    } else {
        (BoardStatus::LiveOpen, true, None)
    };
    Ok(BoardVerifySummary {
        ok,
        status,
        trust: out.trust,
        mode: out.config.mode,
        attempt: out.core.attempt(),
        events: fold.next_seq,
        truncated_tail_bytes,
        last_hash: fold.last_hash,
        closed: out.core.is_closed(),
        close_reason: out.close_reason,
        had_failure: out.core.had_failure(),
        root,
        wal_bytes: fold.good_offset,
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
    let objects = FileObjectStore::open_readonly(&board_dir.join("objects"))?;
    let summary = verify_stream(len, |off, buf| read_file_at(&f, off, buf), &objects)?;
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

/// `check_board_watch_locked` without a head start, for tests with fault-injected stores.
#[cfg(test)]
fn check_board_watch_with_stores<S: WalStore, O: ObjectStore>(
    store: &mut S,
    objects: &O,
    quarantine_dir: Option<&Path>,
    member: &str,
    after_local: u64,
) -> io::Result<WatchState> {
    let mut fold = BoardFold::default();
    check_board_watch_locked(store, objects, &mut fold, quarantine_dir, member, after_local)
}

/// Shared locked preflight for `watch`. `fold` is what this watcher already knows of the WAL.
/// 1. Validates `LocalCooperative` trust BEFORE any quarantine/sync/mutation.
/// 2. Persists any torn tail (propagating errors) before truncation, or re-syncs clean WAL via
///    `sync_only` (without `set_len`) so no dirty record can ever emit `Ready`.
/// 3. Checks `Closed` BEFORE `Ready` (and refuses to advertise `Ready` when `calls_left <= reserve`).
fn check_board_watch_locked<S: WalStore, O: ObjectStore>(
    store: &mut S,
    objects: &O,
    fold: &mut BoardFold,
    quarantine_dir: Option<&Path>,
    member: &str,
    after_local: u64,
) -> io::Result<WatchState> {
    let truncated_tail = fold.catch_up(store, objects)?;
    let out = fold.board.as_ref().ok_or_else(no_complete_records)?;
    if out.config.mode != BoardMode::LocalCooperative {
        return Err(invalid_data_error(format!(
            "trust_mismatch: watch requires LocalCooperative mode, got {:?}",
            out.config.mode
        )));
    }
    if !truncated_tail.is_empty() {
        if out.core.is_closed() {
            return Err(invalid_data_error(
                "sealed_tail: trailing bytes after Close",
            ));
        }
        if let Some(dir) = quarantine_dir {
            persist_quarantine_tail(dir, fold.good_offset, &truncated_tail)?;
        }
        store.truncate_and_sync(fold.good_offset)?;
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
    let post_reserve = if out.core.max_calls_per_member() != u64::MAX && out.core.member_has_writable_channel(m_idx) {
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
        let (result, reply) = eval_call_on_core(
            &mut sim_core,
            &out.spec,
            &mut sim_labels,
            out.core.attempt(),
            m_idx,
            &req_hdr,
            None,
            false,
        )?;
        let ev = BoardWalEvent::Call {
            member: member.to_owned(),
            n: 0,
            request: FrameRecord {
                header_hex: encode_hex(&req_hdr),
                body: None,
            },
            reply: reply.as_ref().map(EncodedReply::record),
            result,
        };
        if let Ok((encoded_line, _)) = encode_board_wal_line(fold.next_seq, &fold.last_hash, &ev) {
            let charge = normalized_read_wal_charge(fold.next_seq, encoded_line.len());
            let per_member_read_budget = READ_WAL_POOL_BYTES / (out.spec.members.len() as u64);
            if out.core.max_calls_per_member() != u64::MAX && out.member_read_wal_bytes[m_idx].saturating_add(charge) > per_member_read_budget {
                return Ok(WatchState::Exhausted {
                    visible_total,
                    calls_left,
                    post_reserve,
                });
            }
        }
        Ok(WatchState::Ready { visible_total })
    } else {
        Ok(WatchState::Waiting { visible_total })
    }
}

/// Inspects an existing local board directory under short exclusive `flock` (NEVER creating a
/// missing `board.wal`), re-syncs surviving bytes before advertising visibility, and returns
/// `WatchState`. `fold` carries what this watcher has seen from one call to the next, so that a
/// wake costs only the new records.
pub fn check_board_watch_predicate(
    board_dir: &Path,
    member: &str,
    after_local: u64,
    fold: &mut BoardFold,
) -> io::Result<WatchState> {
    let meta = fs::symlink_metadata(board_dir)?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(invalid_data_error("board path is not a real directory"));
    }
    let wal = UnlockedWal::open(&board_dir.join("board.wal"))?;
    let objects_dir = board_dir.join("objects");
    prelock_head_start(fold, &wal, OpenGate::Mode(BoardMode::LocalCooperative), || {
        FileObjectStore::open_readonly(&objects_dir)
    });
    let mut store = wal.lock()?;
    let still_local = fold
        .board
        .as_ref()
        .is_some_and(|b| b.config.mode == BoardMode::LocalCooperative)
        && fold.is_prefix_of(&store)?;
    if !still_local {
        let actual_mode = peek_open_mode(&store)?;
        if actual_mode != BoardMode::LocalCooperative {
            return Err(invalid_data_error(format!(
                "trust_mismatch: watch requires LocalCooperative mode, got {:?}",
                actual_mode
            )));
        }
    }
    let objects = FileObjectStore::open_readonly(&objects_dir)?;
    check_board_watch_locked(&mut store, &objects, fold, Some(board_dir), member, after_local)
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
    if max_requests == 0 || max_requests > MAX_BOARD_WAL_RECORD_BYTES as u64 || max_requests > MAX_BOARD_REQUESTS_PER_MEMBER {
        return Err(invalid_data_error(
            "replay cuts cannot fit in the opening record",
        ));
    }
    let mut fold = BoardFold::default();
    let tail = fold.advance(
        source_raw_wal.len() as u64,
        |off, buf| read_slice_at(source_raw_wal, off, buf),
        source_objects,
    )?;
    let out = fold
        .board
        .ok_or_else(|| invalid_data_error("source board WAL is empty"))?;
    if !out.core.is_closed() || !tail.is_empty() {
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


    let mut blobs = Vec::with_capacity(kept_pubs.len());
    for sp in &kept_pubs {
        blobs.push(source_objects.get(&sp.body.sha256, sp.body.bytes)?);
    }
    let root = sha256(source_raw_wal);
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
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;

    /// Everything replay derives, compared with the live board that wrote the WAL.
    pub fn assert_fold_matches<S: WalStore, O: ObjectStore>(
        fold: &BoardFold,
        wal: &BoardWal<S, O>,
        reason: &str,
    ) {
        let b = fold.board.as_ref().unwrap_or_else(|| panic!("{reason}: empty fold"));
        assert_eq!(fold.next_seq, wal.next_seq, "{reason}: next_seq");
        assert_eq!(fold.last_hash, wal.last_hash, "{reason}: last_hash");
        assert_eq!(fold.good_offset, wal.wal_len, "{reason}: good_offset");
        assert_eq!(b.config, wal.config, "{reason}: config");
        assert_eq!(b.bindings, wal.bindings, "{reason}: bindings");
        assert_eq!(b.pub_labels, wal.pub_labels, "{reason}: pub_labels");
        assert_eq!(b.close_reason, wal.close_reason, "{reason}: close_reason");
        assert_eq!(b.member_read_wal_bytes, wal.member_read_wal_bytes, "{reason}: read share");
        assert_eq!(b.progress, wal.progress, "{reason}: sequential Read/Get prefix");
        let (x, y) = (&b.core, &wal.core);
        assert_eq!(
            (x.wal_seq(), x.opened_batch(), x.is_closed(), x.had_failure(), x.pub_len()),
            (y.wal_seq(), y.opened_batch(), y.is_closed(), y.had_failure(), y.pub_len()),
            "{reason}: core"
        );
        for i in 0..x.pub_len() {
            assert_eq!(x.get_pub(i), y.get_pub(i), "{reason}: publication {i}");
        }
        for m in 0..x.num_members() {
            assert_eq!(x.member_state(m), y.member_state(m), "{reason}: member {m}");
        }
    }

    /// One fold carried through a whole simulated life, like a watcher's, across refusals, crashes,
    /// torn tails and records that a power loss takes back.
    #[derive(Default)]
    pub struct CarriedFold(std::cell::RefCell<BoardFold>);

    impl CarriedFold {
        /// What a reader without the lock may see: whatever is in the file right now.
        pub fn look<S: WalStore, O: ObjectStore>(&self, wal: &BoardWal<S, O>) {
            let end = wal.store.byte_len().unwrap();
            let _ = self.0.borrow_mut().advance(
                end,
                |off, buf| wal.store.read_at(off, buf),
                &wal.objects,
            );
        }

        pub fn check<S: WalStore, O: ObjectStore>(&self, wal: &BoardWal<S, O>, at: &str) {
            let mut fold = self.0.borrow_mut();
            let tail = fold
                .catch_up(&wal.store, &wal.objects)
                .unwrap_or_else(|e| panic!("carried_fold {at}: {e}"));
            assert!(tail.is_empty(), "carried_fold {at}: torn tail");
            assert_fold_matches(&fold, wal, &format!("carried_fold {at}"));
        }
    }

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
    use super::{
        test_helpers::{assert_fold_matches, MemObjectStore},
        *,
    };
    use lab_primitives::board::{AgentSlotConfig, ChannelConfig, MemberConfig};
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;

    #[derive(Clone, Default)]
    struct MemWalStore {
        bytes: Vec<u8>,
        synced: Vec<u8>,
        fail_next_append: Option<io::ErrorKind>,
        fail_sync: bool,
        poisoned: bool,
    }

    impl WalStore for MemWalStore {
        fn read_all(&self) -> io::Result<Vec<u8>> {
            Ok(self.bytes.clone())
        }
        fn sync_only(&mut self) -> io::Result<()> {
            if self.fail_sync {
                return Err(io::Error::other("injected sync failure"));
            }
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

    /// A new private directory that is removed when dropped, also if the test fails.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("lab-board-{name}-{}", std::process::id()));
            fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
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

    fn check_recovery_sync(wal: &BoardWal<MemWalStore, MemObjectStore>) {
        let mut store = wal.store().clone();
        store.synced.clear(); // complete bytes in cache only
        store.fail_sync = true;
        let result = BoardWal::open_with_stores(store.clone(), wal.objects().clone(), None);
        assert!(matches!(result, Err(e) if e.to_string() == "injected sync failure"),
            "recovered Issue or Close escaped failed sync");
        store.fail_sync = false;
        let recovered = BoardWal::open_with_stores(store, wal.objects().clone(), None).unwrap();
        assert_eq!(recovered.store().synced, wal.store().bytes);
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

        check_recovery_sync(&wal);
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
        check_recovery_sync(&wal);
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
        let mut cfg32 = local_cooperative_config(&members).unwrap();
        cfg32.limits.max_posts_per_member = 16;
        cfg32.limits.max_calls_per_member = 256;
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
        // `check_board_watch_predicate` MUST ALSO reject with `trust_mismatch` (not NotFound)
        // when `objects/` is missing on a KvmLive dir!
        let mut watch_fold = BoardFold::default();
        let werr = check_board_watch_predicate(&tmp, "a", 0, &mut watch_fold)
            .expect_err("trust_mismatch: check_board_watch_predicate accepted KvmLive dir");
        assert!(
            werr.to_string().contains("trust_mismatch"),
            "trust_mismatch expected from watch on KvmLive with missing objects/, got: {werr}"
        );
        assert_eq!(
            fs::read(tmp.join("board.wal")).unwrap(),
            kvm_bytes,
            "watch modified KvmLive torn WAL before trust check"
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn pre_trust_gate_never_opens_or_reads_objects_on_kvm_boards() {
        use std::os::unix::fs::PermissionsExt;

        // 1. KvmLive board with a real post + KvmReplay board with a real source_pub blob.
        let mut kvm = BoardWal::create_with_stores(
            MemWalStore::default(),
            MemObjectStore::default(),
            TrustDomain::KvmComputer,
            1,
            live_two_peer_config(),
            BoardBindings::default(),
        )
        .unwrap();
        kvm.grant_opening_batch().unwrap();
        kvm.issue("a", 1, "main").unwrap();
        kvm.issue("b", 1, "main").unwrap();
        let post_hdr = BoardWireRequest::Post {
            channel: "a".into(),
            key: 1,
            turn: 1,
            bytes: 5,
        }
        .encode_header_line()
        .unwrap();
        kvm.handle_wire_frame("a", &post_hdr, b"hello").unwrap();
        let ok_exit = vec![AgentExitObs {
            agent: "main".into(),
            status: AgentExitStatus::Ok,
            evidence: None,
        }];
        kvm.finish("a", 1, ok_exit.clone()).unwrap();
        kvm.finish("b", 1, ok_exit).unwrap();
        kvm.close(CloseReason::Cancelled).unwrap();
        let (rc, _) = build_replay_config(
            &kvm.store().bytes,
            kvm.objects(),
            "b",
            1,
            None,
            None,
        )
        .unwrap();
        let mut replay_objs = MemObjectStore::default();
        replay_objs.put(b"hello").unwrap();
        let replay = BoardWal::create_with_stores(
            MemWalStore::default(),
            replay_objs,
            TrustDomain::KvmComputer,
            1,
            BoardOpenConfig {
                mode: BoardMode::KvmReplay,
                channels: Vec::new(),
                members: vec![MemberConfig {
                    name: "b".into(),
                    agents: vec![AgentSlotConfig { name: "main".into(), max_requests: 1 }],
                }],
                limits: Default::default(),
                replay: Some(rc),
            },
            BoardBindings::default(),
        )
        .unwrap();

        let hello_hex = encode_hex(&sha256(b"hello"));
        for (label, wal_bytes) in [
            ("kvm_live", &kvm.store().bytes),
            ("kvm_replay", &replay.store().bytes),
        ] {
            let tmp = TempDir::new(&format!("pretrust-{label}"));
            let dir = &tmp.0;
            fs::write(dir.join("board.wal"), wal_bytes).unwrap();

            // A) Direct `prelock_head_start` proof: closure opening objects MUST NOT be invoked!
            let unlocked = UnlockedWal::open(&dir.join("board.wal")).unwrap();
            let mut fold = BoardFold::default();
            let mut opened = 0usize;
            prelock_head_start(
                &mut fold,
                &unlocked,
                OpenGate::Mode(BoardMode::LocalCooperative),
                || {
                    opened += 1;
                    Ok::<_, io::Error>(MemObjectStore::default())
                },
            );
            assert_eq!(
                opened, 0,
                "trust_mismatch: prelock_head_start opened objects/ on {label} board"
            );
            assert!(fold.board.is_none());

            // B) Missing `objects/`: BOTH open_local_in_dir and check_board_watch_predicate must
            //    return `trust_mismatch` (never NotFound).
            for (op, res) in [
                ("open", BoardWal::open_local_in_dir(dir).map(|_| ())),
                (
                    "watch",
                    check_board_watch_predicate(dir, "b", 0, &mut BoardFold::default()).map(|_| ()),
                ),
            ] {
                let err = res.expect_err("trust_mismatch expected on missing objects/");
                assert!(
                    err.to_string().contains("trust_mismatch"),
                    "{label}/{op} missing objects/: expected trust_mismatch, got: {err}"
                );
            }

            // C) Symlinked `objects`: MUST return `trust_mismatch` (never "not a real directory").
            std::os::unix::fs::symlink(dir.join("nonexistent"), dir.join("objects")).unwrap();
            for (op, res) in [
                ("open", BoardWal::open_local_in_dir(dir).map(|_| ())),
                (
                    "watch",
                    check_board_watch_predicate(dir, "b", 0, &mut BoardFold::default()).map(|_| ()),
                ),
            ] {
                let err = res.expect_err("trust_mismatch expected on symlink objects/");
                assert!(
                    err.to_string().contains("trust_mismatch"),
                    "{label}/{op} symlink objects/: expected trust_mismatch, got: {err}"
                );
            }
            fs::remove_file(dir.join("objects")).unwrap();

            // D) Existing `objects/` with corrupt blob + chmod 0000: MUST return `trust_mismatch`
            //    (never `unrooted_evidence` or `PermissionDenied`).
            let obj_dir = dir.join("objects");
            fs::create_dir(&obj_dir).unwrap();
            fs::write(obj_dir.join(&hello_hex), b"WRONG").unwrap();
            fs::set_permissions(&obj_dir, fs::Permissions::from_mode(0o000)).unwrap();
            let open_res = BoardWal::open_local_in_dir(dir).map(|_| ());
            let watch_res =
                check_board_watch_predicate(dir, "b", 0, &mut BoardFold::default()).map(|_| ());
            // Restore permissions before asserting so TempDir drop always cleans up.
            let _ = fs::set_permissions(&obj_dir, fs::Permissions::from_mode(0o700));
            for (op, res) in [("open", open_res), ("watch", watch_res)] {
                let err = res.expect_err("trust_mismatch expected on 0000 objects/");
                assert!(
                    err.to_string().contains("trust_mismatch"),
                    "{label}/{op} 0000 objects/: expected trust_mismatch, got: {err}"
                );
            }
        }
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
            let mut cfg = local_cooperative_config(&members).unwrap();
            cfg.limits.max_calls_per_member = 256;
            cfg.limits.max_posts_per_member = 16;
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

    fn local_board(members: &[&str]) -> BoardWal<MemWalStore, MemObjectStore> {
        let members: Vec<String> = members.iter().map(|m| (*m).to_owned()).collect();
        BoardWal::create_with_stores(
            MemWalStore::default(),
            MemObjectStore::default(),
            TrustDomain::LocalCooperative,
            1,
            local_cooperative_config(&members).unwrap(),
            BoardBindings::default(),
        )
        .unwrap()
    }

    fn call(wal: &mut BoardWal<MemWalStore, MemObjectStore>, member: &str, req: BoardWireRequest, body: &[u8]) -> CallDispatch {
        let d = wal.handle_wire_frame(member, &req.encode_header_line().unwrap(), body).unwrap();
        assert!(d.committed);
        d
    }

    fn post(wal: &mut BoardWal<MemWalStore, MemObjectStore>, member: &str, key: u64, body: &[u8]) -> CallDispatch {
        let req = BoardWireRequest::Post {
            channel: member.into(),
            key,
            turn: 0,
            bytes: body.len() as u64,
        };
        call(wal, member, req, body)
    }

    #[test]
    fn replay_same_cuts_with_and_without_one_publication() {
        let mut cfg = live_two_peer_config();
        for m in &mut cfg.members { m.agents[0].max_requests = 1; }
        let mut source = BoardWal::create_with_stores(
            MemWalStore::default(), MemObjectStore::default(), TrustDomain::KvmComputer, 1, cfg,
            BoardBindings {
                group: Some([1; 32]),
                runs: BTreeMap::from([("a".into(), "r0001".into()), ("b".into(), "r0002".into())]),
            },
        ).unwrap();
        let exits = || vec![AgentExitObs {
            agent: "main".into(), status: AgentExitStatus::Ok, evidence: None,
        }];
        source.grant_opening_batch().unwrap();
        for name in ["a", "b"] { source.issue(name, 1, "main").unwrap(); }
        let mut positions = Vec::new();
        for key in 1..=600u64 {
            let req = BoardWireRequest::Post { channel: "a".into(), key, turn: 1, bytes: 8 };
            positions.push(call(&mut source, "a", req, &key.to_le_bytes()).seq);
        }
        for name in ["a", "b"] { source.finish(name, 1, exits()).unwrap(); }
        let (_, root, _) = source.close(CloseReason::Normal).unwrap();
        let cuts = vec![positions[49], positions[599]];
        positions.remove(9);
        for keep in [None, Some(positions.as_slice())] {
            let omitted = u64::from(keep.is_some());
            let (view, blobs) = build_replay_config(
                &source.store().bytes, source.objects(), "b", 2, Some(cuts.clone()), keep,
            ).unwrap();
            let mut objects = MemObjectStore::default();
            for bytes in blobs { objects.put(&bytes).unwrap(); }
            let cfg = BoardOpenConfig {
                mode: BoardMode::KvmReplay, channels: vec![], limits: Default::default(),
                members: vec![live_two_peer_config().members.pop().unwrap()], replay: Some(view),
            };
            let mut branch = BoardWal::create_with_stores(
                MemWalStore::default(), objects, TrustDomain::KvmComputer, 2, cfg, BoardBindings::default(),
            ).unwrap();
            for (n, count) in [(1, 50), (2, 600)] {
                branch.grant_member("b").unwrap();
                branch.issue("b", n, "main").unwrap();
                assert_eq!(branch.core().member_state(0).granted_p, count - omitted);
                let got = call(&mut branch, "b", BoardWireRequest::Get { i: 10 }, b"");
                assert_eq!(got.reply_body, (10 + omitted).to_le_bytes());
                branch.finish("b", n, exits()).unwrap();
            }
            let (_, expected, _) = branch.close(CloseReason::Normal).unwrap();
            assert_eq!(verify_board_wal(&branch.store().bytes, branch.objects()).unwrap().root, Some(expected));
        }
        assert_eq!(verify_board_wal(&source.store().bytes, source.objects()).unwrap().root, Some(root));
    }

    #[test]
    fn a_frame_is_not_an_inbox_limit() {
        let mut wal = local_board(&["a","b","c"]);
        for i in 1..=1100 {
            post(&mut wal, "a", i, b"x");
        }
        let mut after = 0;
        while after < 1100 {
            let d = call(&mut wal, "b", BoardWireRequest::Read { after }, b"");
            let v: serde_json::Value = serde_json::from_slice(&d.reply_header).unwrap();
            let page = v["entries"].as_array().unwrap();
            assert!(!page.is_empty());
            for e in page {
                after += 1;
                assert_eq!(e["i"], after);
            }
        }
        assert_eq!(after, 1100);
        assert_eq!(wal.read_progress(1).listed, 1100);
        wal.close(CloseReason::Normal).unwrap();
        let reopened = BoardWal::open_with_stores(wal.store().clone(), wal.objects().clone(), None).unwrap();
        assert_eq!(wal.closed_root().unwrap(), reopened.closed_root().unwrap());
        assert_eq!(reopened.read_progress(1).listed, 1100);
    }

    /// A local board with every kind of call result, and `reads` full reads.
    fn busy_board(reads: usize) -> BoardWal<MemWalStore, MemObjectStore> {
        let mut wal = local_board(&["a", "b", "c"]);
        for k in 0..12u64 {
            for m in ["a", "b", "c"] {
                post(&mut wal, m, k, format!("{m}{k}").as_bytes());
            }
        }
        post(&mut wal, "a", 0, b"a0"); // retry
        post(&mut wal, "a", 0, b"other"); // conflict
        call(&mut wal, "b", BoardWireRequest::Get { i: 3 }, b"");
        call(&mut wal, "b", BoardWireRequest::Get { i: 999 }, b""); // invalid
        wal.record_disconnected_malformed("c", b"not json", b"").unwrap();
        for r in 0..reads {
            let after = (r % 5) as u64;
            call(&mut wal, ["a", "b", "c"][r % 3], BoardWireRequest::Read { after }, b"");
        }
        wal
    }

    fn fold_of(wal: &BoardWal<MemWalStore, MemObjectStore>, end: usize) -> BoardFold {
        let bytes = &wal.store.bytes[..end];
        let mut fold = BoardFold::default();
        fold.advance(end as u64, |off, buf| read_slice_at(bytes, off, buf), &wal.objects).unwrap();
        fold
    }

    #[test]
    fn fold_is_the_same_however_the_wal_is_cut_or_read() {
        // Longer than two read buffers, with records of many sizes, so that records straddle them.
        let wal = busy_board(300);
        let bytes = &wal.store.bytes;
        assert!(bytes.len() > 2 * FOLD_BUFFER_BYTES, "{}", bytes.len());
        assert_fold_matches(&fold_of(&wal, bytes.len()), &wal, "stream");
        // Short reads, which a file may always give.
        for most in [1usize, 4093, 65_536] {
            let small = busy_board(if most == 1 { 0 } else { 200 });
            let raw = &small.store.bytes;
            let mut fold = BoardFold::default();
            let tail = fold
                .advance(
                    raw.len() as u64,
                    |off, buf| {
                        let n = buf.len().min(most);
                        read_slice_at(raw, off, &mut buf[..n])
                    },
                    &small.objects,
                )
                .unwrap();
            assert!(tail.is_empty());
            assert_fold_matches(&fold, &small, "short reads");
        }
        // A head start that ends at any byte of the last records, then the rest under the lock.
        let small = busy_board(3);
        let raw = &small.store.bytes;
        let last_three = raw.iter().enumerate().rev().filter(|(_, &b)| b == b'\n').nth(3).unwrap().0;
        for end in (0..=600).chain(last_three..=raw.len()) {
            let mut fold = fold_of(&small, end);
            assert!(fold.catch_up(&small.store, &small.objects).unwrap().is_empty());
            assert_fold_matches(&fold, &small, "head start");
        }
        // The root of a closed board is the plain SHA-256 of its bytes, streamed or not.
        let mut closed = wal;
        let (_, root, _) = closed.close(CloseReason::Normal).unwrap();
        let expected: [u8; 32] = Sha256::digest(&closed.store.bytes).into();
        assert_eq!(root, expected);
        let summary = verify_board_wal(&closed.store.bytes, &closed.objects).unwrap();
        assert_eq!(summary.root, Some(expected));
    }

    #[test]
    fn fold_keeps_the_record_bound_when_streaming() {
        let wal = busy_board(0);
        for (extra, newline, ok) in [
            (MAX_BOARD_WAL_RECORD_BYTES, false, true), // a torn tail of the largest size
            (MAX_BOARD_WAL_RECORD_BYTES + 1, false, false),
            (3 * MAX_BOARD_WAL_RECORD_BYTES, false, false),
            (MAX_BOARD_WAL_RECORD_BYTES, true, false),
            (3 * MAX_BOARD_WAL_RECORD_BYTES, true, false),
        ] {
            let mut bytes = wal.store.bytes.clone();
            bytes.resize(bytes.len() + extra, b' ');
            if newline {
                bytes.push(b'\n');
            }
            let res = verify_board_wal(&bytes, &wal.objects);
            assert_eq!(res.is_ok(), ok, "record_bound: {extra} bytes, newline {newline}");
            if let Ok(s) = res {
                assert_eq!((s.ok, s.truncated_tail_bytes), (false, extra as u64));
            }
        }
        // A large file is streamed; no allocation proportional to the reported length.
        let err = BoardFold::default().advance(MAX_BOARD_WAL_BYTES + 1, |_, buf| {
            assert!(buf.len() <= FOLD_BUFFER_BYTES);
            Err(io_error("simulated read failure"))
        }, &wal.objects).unwrap_err();
        assert!(err.to_string().contains("simulated read failure"), "{err}");
    }

    #[test]
    fn open_record_of_any_legal_size_shows_its_mode() {
        let names: Vec<String> = (0..32).map(|k| format!("{:x<32}", format!("m{k}_"))).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        for (members, first_read_is_enough) in [(&names[..2], true), (&names[..], false)] {
            let mut store = local_board(members).store;
            let open = store.bytes.clone();
            assert_eq!(open.len() <= 16 * 1024, first_read_is_enough, "{}", open.len());
            assert_eq!(peek_open_mode(&store).unwrap(), BoardMode::LocalCooperative);
            store.bytes.extend_from_slice(&open);
            assert_eq!(peek_open_mode(&store).unwrap(), BoardMode::LocalCooperative);
            for cut in [0, 1, 16 * 1024 - 1, 16 * 1024, 16 * 1024 + 1, open.len() - 1] {
                store.bytes = open[..cut.min(open.len() - 1)].to_vec();
                let err = peek_open_mode(&store).unwrap_err();
                assert!(err.to_string().contains("no complete records"), "{cut}: {err}");
            }
        }
        let mut store = MemWalStore::default();
        for newline_at in [MAX_BOARD_WAL_RECORD_BYTES, 2 * MAX_BOARD_WAL_RECORD_BYTES] {
            store.bytes = vec![b' '; newline_at];
            store.bytes.push(b'\n');
            let err = peek_open_mode(&store).unwrap_err();
            assert!(err.to_string().contains("record bound"), "{err}");
        }
    }

    #[test]
    fn head_start_on_another_history_is_thrown_away() {
        // Same Open record, then different histories with records of the same sizes.
        let history = |bodies: &[&[u8]]| {
            let mut wal = local_board(&["a", "b"]);
            for (k, body) in bodies.iter().enumerate() {
                post(&mut wal, "a", k as u64, body);
            }
            wal
        };
        let now = history(&[b"one", b"two", b"six"]);
        for (what, before) in [
            ("another last record of the same length", history(&[b"one", b"two", b"ten"])),
            ("another first record of the same length", history(&[b"uno", b"two", b"six"])),
            ("another middle record, one longer", history(&[b"one", b"2", b"six", b"xyz"])),
            ("a rolled back last record", history(&[b"one", b"two", b"six", b"new"])),
            ("a shorter other history", history(&[b"uno"])),
            ("another board", local_board(&["a", "b", "c"])),
        ] {
            let mut objects = now.objects.clone();
            objects.blobs.extend(before.objects.blobs.clone());
            let mut fold = fold_of(&before, before.store.bytes.len());
            fold.catch_up(&now.store, &objects)
                .unwrap_or_else(|e| panic!("stale_prefix: {what}: {e}"));
            assert_fold_matches(&fold, &now, &format!("stale_prefix: {what}"));
        }
        // An unchanged tip cannot vouch for a replaced Open.
        let mut replaced = now.store.clone();
        replaced.bytes[0] ^= 1;
        let mut old = fold_of(&now, now.store.bytes.len());
        assert!(old.catch_up(&replaced, &now.objects).is_err());
        assert!(old.board.is_none());
        // A true prefix is kept.
        let mut fold = fold_of(&now, now.store.bytes.len());
        assert_reads_only_open_and_tip(&mut fold, &now);
    }

    /// `catch_up` on a WAL it has seen reads only Open and the last record.
    fn assert_reads_only_open_and_tip(fold: &mut BoardFold, wal: &BoardWal<MemWalStore, MemObjectStore>) {
        struct Watched<'a>(&'a [u8], std::cell::Cell<u64>);
        impl WalStore for Watched<'_> {
            fn read_all(&self) -> io::Result<Vec<u8>> {
                panic!("read the whole WAL again")
            }
            fn byte_len(&self) -> io::Result<u64> {
                Ok(self.0.len() as u64)
            }
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
                if offset != 0 { self.1.set(self.1.get().min(offset)); }
                read_slice_at(self.0, offset, buf)
            }
            fn truncate_and_sync(&mut self, _: u64) -> io::Result<()> {
                unreachable!()
            }
            fn append_and_sync(&mut self, _: &[u8]) -> io::Result<()> {
                unreachable!()
            }
            fn free_bytes(&self) -> io::Result<u64> {
                unreachable!()
            }
            fn is_poisoned(&self) -> bool {
                false
            }
        }
        let last = fold.good_offset - fold.last_line.len() as u64;
        let store = Watched(&wal.store.bytes, std::cell::Cell::new(u64::MAX));
        fold.catch_up(&store, &wal.objects).unwrap();
        assert_eq!(store.1.get(), last);
        assert_fold_matches(fold, wal, "true prefix");
    }

    #[test]
    fn failed_head_start_leaves_nothing_behind() {
        // The object of the last post is missing at first: the fold fails after 36 good records.
        let wal = busy_board(0);
        let mut partial = MemObjectStore::default();
        let missing: [u8; 32] = Sha256::digest(b"c11").into();
        partial.blobs = wal.objects.blobs.clone();
        partial.blobs.remove(&missing);
        let raw = &wal.store.bytes;
        let mut fold = BoardFold::default();
        let err = fold
            .advance(raw.len() as u64, |off, buf| read_slice_at(raw, off, buf), &partial)
            .expect_err("unrooted_evidence: accepted a missing object");
        assert!(err.to_string().contains("unrooted_evidence"), "{err}");
        assert!(
            fold.board.is_none() && fold.next_seq == 0 && fold.good_offset == 0,
            "half_folded: state survived a failed fold (next_seq {})",
            fold.next_seq
        );
        fold.catch_up(&wal.store, &wal.objects)
            .unwrap_or_else(|e| panic!("half_folded: {e}"));
        assert_fold_matches(&fold, &wal, "half_folded");
    }

    /// The WAL of `wal` with one `Call` record changed and every later hash made right again, so
    /// that only replay can object.
    fn forge(
        wal: &BoardWal<MemWalStore, MemObjectStore>,
        at: usize,
        change: impl Fn(&mut BoardWalEvent),
    ) -> Vec<u8> {
        let (mut out, mut prev) = (Vec::new(), BOARD_GENESIS_PREV_HASH);
        for (seq, line) in wal.store.bytes.split_inclusive(|&b| b == b'\n').enumerate() {
            let v = parse_strict_json(std::str::from_utf8(line).unwrap().trim_end()).unwrap();
            let mut ev = BoardWalEvent::from_value(&v["ev"]).unwrap();
            if seq == at {
                change(&mut ev);
            }
            let (text, hash) = encode_board_wal_line(seq as u64, &prev, &ev).unwrap();
            assert!(!matches!(ev, BoardWalEvent::Call { .. }) || decode_canonical_call(text.as_bytes()).is_some());
            out.extend_from_slice(text.as_bytes());
            prev = hash;
        }
        out
    }

    #[test]
    fn records_with_a_right_hash_and_a_wrong_claim_are_rejected() {
        let mut wal = local_board(&["a", "b", "c"]);
        post(&mut wal, "a", 1, b"hello"); // seq 1
        post(&mut wal, "c", 1, b"world"); // seq 2
        call(&mut wal, "b", BoardWireRequest::Read { after: 0 }, b""); // seq 3
        call(&mut wal, "b", BoardWireRequest::Get { i: 1 }, b""); // seq 4
        assert_eq!(forge(&wal, 99, |_| ()), wal.store.bytes);
        let other = BlobRef { sha256: Sha256::digest(b"world").into(), bytes: 5 };

        type Change = fn(&mut BoardWalEvent, BlobRef);
        let changes: &[(&str, usize, Change)] = &[
            ("another member", 3, |ev, _| {
                let BoardWalEvent::Call { member, .. } = ev else { panic!() };
                *member = "a".into();
            }),
            ("a turn", 3, |ev, _| {
                let BoardWalEvent::Call { n, .. } = ev else { panic!() };
                *n = 1;
            }),
            ("another count", 3, |ev, _| {
                let BoardWalEvent::Call { result, .. } = ev else { panic!() };
                *result = CallResultRecord::Read { after: 0, count: 1 };
            }),
            ("one other digit in the manifest", 3, |ev, _| {
                let BoardWalEvent::Call { reply: Some(r), .. } = ev else { panic!() };
                let at = r.header_hex.len() / 2;
                let digit = if r.header_hex.as_bytes()[at] == b'0' { "1" } else { "0" };
                r.header_hex.replace_range(at..=at, digit);
            }),
            ("a shorter manifest", 3, |ev, _| {
                let BoardWalEvent::Call { reply: Some(r), .. } = ev else { panic!() };
                r.header_hex.truncate(r.header_hex.len() - 2);
            }),
            ("a body on a read reply", 3, |ev, blob| {
                let BoardWalEvent::Call { reply: Some(r), .. } = ev else { panic!() };
                r.body = Some(blob);
            }),
            ("no reply", 3, |ev, _| {
                let BoardWalEvent::Call { reply, .. } = ev else { panic!() };
                *reply = None;
            }),
            ("another object for the get", 4, |ev, blob| {
                let BoardWalEvent::Call { reply: Some(r), .. } = ev else { panic!() };
                r.body = Some(blob);
            }),
            ("no object for the get", 4, |ev, _| {
                let BoardWalEvent::Call { reply: Some(r), .. } = ev else { panic!() };
                r.body = None;
            }),
            ("another object for the post", 1, |ev, blob| {
                let BoardWalEvent::Call { request, .. } = ev else { panic!() };
                request.body = Some(blob);
            }),
            ("no object for the post", 1, |ev, _| {
                let BoardWalEvent::Call { request, .. } = ev else { panic!() };
                request.body = None;
            }),
        ];
        for (what, at, change) in changes {
            let forged = forge(&wal, *at, |ev| change(ev, other));
            assert_ne!(forged, wal.store.bytes);
            assert!(
                verify_board_wal(&forged, &wal.objects).is_err(),
                "forged_reply: replay accepted {what} at seq {at}"
            );
        }

        // A digest that was checked at one size says nothing about another size.
        let forged = forge(&wal, 4, |ev| {
            let BoardWalEvent::Call { reply: Some(r), .. } = ev else { panic!() };
            r.body.as_mut().unwrap().bytes = 4;
        });
        let err = verify_board_wal(&forged, &wal.objects).unwrap_err();
        assert!(
            err.to_string().contains("unrooted_evidence"),
            "unrooted_evidence: took a checked digest at another size: {err}"
        );

        // `seq`, `prev`, `hash` and `ev` of a record each break the chain on the fast path too.
        let lines: Vec<&[u8]> = wal.store.bytes.split_inclusive(|&b| b == b'\n').collect();
        let line = std::str::from_utf8(lines[3]).unwrap();
        let hash_at = line.find(r#""hash":""#).unwrap() + 8;
        let prev_at = line.find(r#""prev":""#).unwrap() + 8;
        let hex_at = line.find(r#""header_hex":""#).unwrap() + 14;
        for (what, at) in [
            ("hash", hash_at),
            ("prev", prev_at),
            ("ev", hex_at),
            ("seq", line.len() - 3),
        ] {
            let mut bad = lines[3].to_vec();
            bad[at] = if bad[at] == b'7' { b'8' } else { b'7' };
            assert!(decode_canonical_call(&bad).is_some(), "{what} must reach the chain check");
            let mut raw = lines[..3].concat();
            raw.extend_from_slice(&bad);
            let err = verify_board_wal(&raw, &wal.objects)
                .map(|_| ())
                .expect_err(&format!("chain_break: replay accepted a changed {what}"));
            assert!(err.to_string().contains("mismatch"), "{what}: {err}");
        }
    }

    #[test]
    fn peers_that_fold_without_the_lock_lose_and_invent_nothing() {
        const EACH: u64 = 8;
        const TORN: &str = "{\"ev\":\"a0";
        let tmp = TempDir::new("peers");
        let dir = tmp.0.join("board");
        let members: Vec<String> = ["a", "b", "c", "d", "e"].map(str::to_owned).to_vec();
        let config = local_cooperative_config(&members).unwrap();
        let bindings = BoardBindings::default();
        drop(BoardWal::create_in_dir(&dir, TrustDomain::LocalCooperative, 1, config, bindings, &[]).unwrap());
        std::thread::scope(|s| {
            for m in &members {
                let dir = &dir;
                s.spawn(move || {
                    let mut fold = BoardFold::default();
                    for key in 0..EACH {
                        let body = format!("{m}{key}");
                        let req = BoardWireRequest::Post {
                            channel: m.clone(),
                            key,
                            turn: 0,
                            bytes: body.len() as u64,
                        };
                        for (req, body) in [(req, body.as_bytes()), (BoardWireRequest::Read { after: 0 }, b"")] {
                            let header = req.encode_header_line().unwrap();
                            let mut wal = BoardWal::open_local_in_dir(dir).unwrap();
                            assert!(wal.handle_wire_frame(m, &header, body).unwrap().committed);
                        }
                        // A watcher's view never goes back, and a new process sees the same.
                        let seen = fold.next_seq;
                        check_board_watch_predicate(dir, m, 0, &mut fold).unwrap();
                        assert!(fold.next_seq >= seen + 2, "peers: lost records");
                        if key % 3 == 0 {
                            // Die in the middle of an append, with the lock.
                            let mut wal = UnlockedWal::open(&dir.join("board.wal")).unwrap().lock().unwrap();
                            wal.append_and_sync(format!("{{\"ev\":\"{m}{key}").as_bytes()).unwrap();
                        }
                    }
                });
            }
        });
        drop(BoardWal::open_local_in_dir(&dir).unwrap());
        let summary = verify_board_dir(&dir, None).unwrap();
        let peers = members.len() as u64;
        assert!(summary.ok);
        assert_eq!(summary.publications as u64, peers * EACH);
        assert_eq!(summary.events, 1 + 2 * peers * EACH);
        // Two deaths in a row leave one longer tail, so count torn bytes and not files.
        let mut kept: Vec<String> = Vec::new();
        for entry in fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.file_name().unwrap().to_string_lossy().starts_with("quarantine-") {
                let tail = fs::read_to_string(path).unwrap();
                kept.extend(tail.split_inclusive("{\"ev\":\"").skip(1).map(|t| t[..2].to_owned()));
                assert_eq!(tail.len() % TORN.len(), 0, "peers: part of a torn tail is gone");
            }
        }
        kept.sort();
        let torn: Vec<String> =
            members.iter().flat_map(|m| (0..EACH).step_by(3).map(move |k| format!("{m}{k}"))).collect();
        assert_eq!(kept, torn, "peers: every torn tail is kept once");
    }

    #[test]
    fn watcher_that_carries_its_fold_answers_like_a_new_one() {
        let tmp = TempDir::new("carry");
        let dir = &tmp.0;
        let mut wal = local_board(&["a", "b", "c"]);
        let mut store = MemWalStore::default();
        let mut fold = BoardFold::default();
        for step in 0..24u64 {
            match step % 6 {
                0 => drop(post(&mut wal, "a", step, format!("s{step}").as_bytes())),
                1 => drop(post(&mut wal, "b", step, b"mine does not wake me")),
                2 => drop(call(&mut wal, "b", BoardWireRequest::Read { after: 0 }, b"")),
                _ => {}
            }
            store.bytes = wal.store.bytes.clone();
            store.synced.clear();
            if step % 6 == 4 {
                // A writer died in the middle of an append.
                store.bytes.extend_from_slice(b"{\"ev\":{\"torn");
            }
            for after in 0..3 {
                let mut fresh = store.clone();
                let expected =
                    check_board_watch_with_stores(&mut fresh, &wal.objects, Some(dir), "b", after);
                let got = check_board_watch_locked(
                    &mut store,
                    &wal.objects,
                    &mut fold,
                    Some(dir),
                    "b",
                    after,
                );
                assert_eq!(got.unwrap(), expected.unwrap(), "carried_watch: step {step}");
                assert_eq!(store.bytes, wal.store.bytes, "carried_watch: torn tail stayed");
                assert_eq!(store.synced, store.bytes, "dirty_ready: carried watcher did not sync");
                store.synced.clear();
            }
            assert_fold_matches(&fold, &wal, "carried_watch");
        }
        assert_eq!(fs::read_dir(dir).unwrap().count(), 4, "one quarantine file per torn tail");
        wal.close(CloseReason::Normal).unwrap();
        store.bytes = wal.store.bytes.clone();
        let state = check_board_watch_locked(&mut store, &wal.objects, &mut fold, None, "b", 0);
        assert!(matches!(state.unwrap(), WatchState::Closed { .. }), "closed_ready");
    }

    #[test]
    fn open_kvm_with_fold_enforces_pre_gates_without_touching_objects_or_wal() {
        let tmp = TempDir::new("kvm-gates");
        let dir = tmp.0.join("board");
        let group = [0xab; 32];
        let bindings = BoardBindings {
            group: Some(group),
            runs: BTreeMap::from([("a".into(), "r0001".into()), ("b".into(), "r0002".into())]),
        };
        drop(
            BoardWal::create_in_dir(
                &dir,
                TrustDomain::KvmComputer,
                7,
                live_two_peer_config(),
                bindings,
                &[],
            )
            .unwrap(),
        );

        // Append a torn trailing fragment AND remove `objects/` completely so any premature
        // `objects/` open or torn-tail truncation/quarantine would be caught immediately.
        let wal_path = dir.join("board.wal");
        let mut raw = fs::read(&wal_path).unwrap();
        raw.extend_from_slice(b"{\"torn\":1");
        fs::write(&wal_path, &raw).unwrap();
        fs::remove_dir_all(dir.join("objects")).unwrap();

        let count_quarantine = |d: &Path| {
            fs::read_dir(d)
                .unwrap()
                .filter(|e| {
                    e.as_ref()
                        .unwrap()
                        .file_name()
                        .to_string_lossy()
                        .starts_with("quarantine-")
                })
                .count()
        };

        // 0. Direct `prelock_head_start` proof: closure opening objects/ is NEVER called on wrong
        //    mode, wrong attempt, or wrong group.
        for bad_gate in [
            OpenGate::Kvm { mode: BoardMode::KvmReplay, attempt: 7, group },
            OpenGate::Kvm { mode: BoardMode::KvmLive, attempt: 8, group },
            OpenGate::Kvm { mode: BoardMode::KvmLive, attempt: 7, group: [0xcd; 32] },
        ] {
            let unlocked = UnlockedWal::open(&wal_path).unwrap();
            let mut fold = BoardFold::default();
            let mut opened = 0usize;
            prelock_head_start(&mut fold, &unlocked, bad_gate, || {
                opened += 1;
                Ok::<_, io::Error>(MemObjectStore::default())
            });
            assert_eq!(opened, 0, "prelock_head_start opened objects/ for {bad_gate:?}");
            assert!(fold.board.is_none());
        }

        // 1. Wrong mode (LocalCooperative rejected upfront; KvmReplay mismatches KvmLive).
        for bad_mode in [BoardMode::LocalCooperative, BoardMode::KvmReplay] {
            let mut fold = BoardFold::default();
            let err = BoardWal::open_kvm_with_fold(&dir, bad_mode, 7, &group, &mut fold)
                .err()
                .expect("wrong mode must fail closed");
            assert!(err.to_string().contains("trust_mismatch"), "{bad_mode:?}: {err}");
            assert!(!dir.join("objects").exists());
            assert_eq!(fs::read(&wal_path).unwrap(), raw);
            assert_eq!(count_quarantine(&dir), 0);
        }

        // 2. Wrong attempt fails closed with attempt_mismatch without touching objects/ or WAL.
        {
            let mut fold = BoardFold::default();
            let err = BoardWal::open_kvm_with_fold(&dir, BoardMode::KvmLive, 8, &group, &mut fold)
                .err()
                .expect("wrong attempt must fail closed");
            assert!(err.to_string().contains("attempt_mismatch"), "{err}");
            assert!(!dir.join("objects").exists());
            assert_eq!(fs::read(&wal_path).unwrap(), raw);
            assert_eq!(count_quarantine(&dir), 0);
        }

        // 3. Wrong group fails closed with group_mismatch without touching objects/ or WAL.
        {
            let wrong_group = [0xcd; 32];
            let mut fold = BoardFold::default();
            let err =
                BoardWal::open_kvm_with_fold(&dir, BoardMode::KvmLive, 7, &wrong_group, &mut fold)
                    .err()
                    .expect("wrong group must fail closed");
            assert!(err.to_string().contains("group_mismatch"), "{err}");
            assert!(!dir.join("objects").exists());
            assert_eq!(fs::read(&wal_path).unwrap(), raw);
            assert_eq!(count_quarantine(&dir), 0);
        }

        // 4. LocalCooperative board rejected by open_kvm_with_fold BEFORE touching objects/ or WAL.
        let local_dir = tmp.0.join("local-board");
        drop(
            BoardWal::create_in_dir(
                &local_dir,
                TrustDomain::LocalCooperative,
                7,
                local_cooperative_config(&["a".into(), "b".into()]).unwrap(),
                BoardBindings {
                    group: Some(group),
                    runs: BTreeMap::new(),
                },
                &[],
            )
            .unwrap(),
        );
        let local_wal = local_dir.join("board.wal");
        let mut local_raw = fs::read(&local_wal).unwrap();
        local_raw.extend_from_slice(b"{\"torn\":2");
        fs::write(&local_wal, &local_raw).unwrap();
        fs::remove_dir_all(local_dir.join("objects")).unwrap();
        {
            let mut fold = BoardFold::default();
            let err =
                BoardWal::open_kvm_with_fold(&local_dir, BoardMode::KvmLive, 7, &group, &mut fold)
                    .err()
                    .expect("local board must fail trust gate");
            assert!(err.to_string().contains("trust_mismatch"), "{err}");
            assert!(!local_dir.join("objects").exists());
            assert_eq!(fs::read(&local_wal).unwrap(), local_raw);
            assert_eq!(count_quarantine(&local_dir), 0);
        }

        // 5. Missing bindings.group on a KvmLive board fails closed with group_mismatch.
        let no_group_dir = tmp.0.join("no-group-board");
        drop(
            BoardWal::create_in_dir(
                &no_group_dir,
                TrustDomain::KvmComputer,
                7,
                live_two_peer_config(),
                BoardBindings::default(),
                &[],
            )
            .unwrap(),
        );
        fs::remove_dir_all(no_group_dir.join("objects")).unwrap();
        {
            let mut fold = BoardFold::default();
            let err = BoardWal::open_kvm_with_fold(
                &no_group_dir,
                BoardMode::KvmLive,
                7,
                &group,
                &mut fold,
            )
            .err()
            .expect("missing group must fail closed");
            assert!(err.to_string().contains("group_mismatch"), "{err}");
            assert!(!no_group_dir.join("objects").exists());
        }
    }

    #[test]
    fn open_kvm_with_fold_warm_into_fold_matches_cold_open_and_rejects_cross_board() {
        let tmp = TempDir::new("kvm-warm-fold");
        let dir = tmp.0.join("board");
        let group = [0x42; 32];
        let bindings = BoardBindings {
            group: Some(group),
            runs: BTreeMap::from([("a".into(), "r0001".into()), ("b".into(), "r0002".into())]),
        };
        let mut wal = BoardWal::create_in_dir(
            &dir,
            TrustDomain::KvmComputer,
            3,
            live_two_peer_config(),
            bindings,
            &[],
        )
        .unwrap();
        wal.grant_opening_batch().unwrap();
        wal.issue("a", 1, "main").unwrap();
        wal.issue("b", 1, "main").unwrap();

        let post_hdr = BoardWireRequest::Post {
            channel: "a".into(),
            key: 1,
            turn: 1,
            bytes: 5,
        }
        .encode_header_line()
        .unwrap();
        assert!(wal.handle_wire_frame("a", &post_hdr, b"hello").unwrap().committed);
        let mut warm = wal.into_fold();

        // Warm open with zero external changes matches cold open exactly.
        let mut reopened_warm =
            BoardWal::open_kvm_with_fold(&dir, BoardMode::KvmLive, 3, &group, &mut warm).unwrap();
        let read_hdr = BoardWireRequest::Read { after: 0 }
            .encode_header_line()
            .unwrap();
        assert!(reopened_warm.handle_wire_frame("b", &read_hdr, b"").unwrap().committed);
        reopened_warm
            .finish(
                "a",
                1,
                vec![AgentExitObs {
                    agent: "main".into(),
                    status: AgentExitStatus::Ok,
                    evidence: None,
                }],
            )
            .unwrap();
        let mut warm_after_write = reopened_warm.into_fold();

        // Another process appends externally; warm fold catches up seamlessly.
        {
            let mut ext = BoardWal::open_kvm_with_fold(
                &dir,
                BoardMode::KvmLive,
                3,
                &group,
                &mut BoardFold::default(),
            )
            .unwrap();
            ext.finish(
                "b",
                1,
                vec![AgentExitObs {
                    agent: "main".into(),
                    status: AgentExitStatus::Ok,
                    evidence: None,
                }],
            )
            .unwrap();
            ext.grant_member("b").unwrap();
            ext.issue("b", 2, "main").unwrap();
        }

        let warm_wal = BoardWal::open_kvm_with_fold(
            &dir,
            BoardMode::KvmLive,
            3,
            &group,
            &mut warm_after_write,
        )
        .unwrap();
        let warm_fold = warm_wal.into_fold();
        let cold_wal = BoardWal::open_kvm_with_fold(
            &dir,
            BoardMode::KvmLive,
            3,
            &group,
            &mut BoardFold::default(),
        )
        .unwrap();
        assert_fold_matches(&warm_fold, &cold_wal, "warm_into_fold_vs_cold");
        drop(cold_wal);

        // Passing a warm fold from board A into a DIFFERENT board B with wrong group/missing
        // objects/ MUST fail closed on group_mismatch without touching board B's objects/.
        let dir_b = tmp.0.join("board-b");
        let group_b = [0x99; 32];
        drop(
            BoardWal::create_in_dir(
                &dir_b,
                TrustDomain::KvmComputer,
                3,
                live_two_peer_config(),
                BoardBindings {
                    group: Some(group_b),
                    runs: BTreeMap::new(),
                },
                &[],
            )
            .unwrap(),
        );
        fs::remove_dir_all(dir_b.join("objects")).unwrap();
        let mut carried = warm_fold;
        let err = BoardWal::open_kvm_with_fold(&dir_b, BoardMode::KvmLive, 3, &group, &mut carried)
            .err()
            .expect("warm fold from another board must still enforce gate on target dir");
        assert!(err.to_string().contains("group_mismatch"), "{err}");
        assert!(!dir_b.join("objects").exists());

        // A poisoned handle's `into_fold` drops state and returns an empty fold.
        let mut poisoned_wal = BoardWal::create_with_stores(
            MemWalStore {
                fail_next_append: None,
                ..MemWalStore::default()
            },
            MemObjectStore::default(),
            TrustDomain::KvmComputer,
            1,
            live_two_peer_config(),
            BoardBindings::default(),
        )
        .unwrap();
        poisoned_wal.store_mut().fail_next_append = Some(io::ErrorKind::Other);
        assert!(poisoned_wal.grant_opening_batch().is_err());
        assert!(poisoned_wal.is_poisoned());
        let empty = poisoned_wal.into_fold();
        assert!(empty.board.is_none() && empty.next_seq == 0 && empty.good_offset == 0);
    }
}
