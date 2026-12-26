//! Host client for one run-less KvmLive member. Called only by board-op as
//! boards:boards, under the lifecycle lock (parent) and WAL lock (here).
use super::{close_reason_str, parse_attempt, parse_group_hex};
use lab_engine::{
    board::{BoardFold, BoardWal},
    engine::FileWalStore,
};
use lab_primitives::{
    board::{
        digest_to_halves, halves_to_digest, AgentExitObs, AgentExitStatus, BoardWireRequest,
        CallResultRecord, FileObjectStore, ObjectStore,
    },
    hash::{encode_hex, sha256},
    io::{invalid_data_error, io_error},
};
use rules::board::{has_bit, BoardMode};
use serde_json::{json, Value};
use std::{io, path::Path};

type Live = BoardWal<FileWalStore, FileObjectStore>;

pub(super) fn operate(
    dir: &str,
    attempt: &str,
    group: &str,
    member: &str,
    args: &[&str],
    body: &[u8],
) -> io::Result<Value> {
    let mut wal = BoardWal::open_kvm_with_fold(
        Path::new(dir),
        BoardMode::KvmLive,
        parse_attempt(attempt)?,
        &parse_group_hex(group)?,
        &mut BoardFold::default(),
    )?;
    let h = *wal
        .spec()
        .member_to_idx
        .get(member)
        .filter(|_| !wal.bindings().runs.contains_key(member))
        .ok_or_else(|| invalid_data_error("not a host member"))?;
    match args {
        ["refresh"] | ["settle"] => {
            drive(&mut wal, h, args[0] == "settle")?;
            Ok(json!({"ok": true}))
        }
        ["say", channel, key, gate] => {
            let key = key.parse().map_err(|_| io_error("invalid retry key"))?;
            say(&mut wal, h, channel, key, body, *gate == "live")
        }
        ["feed", after] => feed(
            &wal,
            h,
            after.parse().map_err(|_| io_error("invalid cursor"))?,
        ),
        _ => Err(io_error("invalid human operation")),
    }
}

// Each append below is its own crash boundary. In particular, a partial Get
// batch must complete at its old cut even if another wake has since arrived.
pub(super) fn drive(wal: &mut Live, h: usize, settle: bool) -> io::Result<()> {
    let name = wal.spec().member_names[h].clone();
    loop {
        let s = wal.core().member_state(h);
        let progress = wal.read_progress(h);
        if s.active_turn == 0 {
            if wal.core().is_member_ready(h) {
                wal.grant_member(&name)?;
                continue;
            }
            if progress.fetched != wal.core().visible_count(h, u64::MAX) {
                return Err(invalid_data_error("human inbox coverage incomplete"));
            }
            return Ok(());
        }
        if s.issued_mask == 0 {
            wal.issue(&name, s.active_turn, "human")?;
            continue;
        }
        let request = if progress.listed < s.granted_p {
            BoardWireRequest::Read {
                after: progress.listed,
            }
        } else if progress.fetched < s.granted_p {
            BoardWireRequest::Get {
                i: progress.fetched + 1,
            }
        } else if settle || wal.core().has_wake_after(h, s.granted_p, u64::MAX) {
            wal.finish(
                &name,
                s.active_turn,
                vec![AgentExitObs {
                    agent: "human".into(),
                    status: AgentExitStatus::Ok,
                    evidence: None,
                }],
            )?;
            continue;
        } else {
            return Ok(());
        };
        wal.handle_wire_frame(&name, &request.encode_header_line()?, &[])?;
        if wal.read_progress(h) == progress {
            return Err(invalid_data_error("human inbox fetch failed"));
        }
    }
}

pub(super) fn say(
    wal: &mut Live,
    h: usize,
    channel: &str,
    key: u64,
    body: &[u8],
    healthy: bool,
) -> io::Result<Value> {
    let core = wal.core();
    let digest = sha256(body);
    let ch = *wal
        .spec()
        .channel_to_idx
        .get(channel)
        .ok_or_else(|| io_error("undeclared channel"))?;
    let route = core.channel_spec(ch);
    if route.from != h {
        return Err(io_error("channel is not yours"));
    }
    // A lost acknowledgement is recoverable even past Finish or Close, with
    // no new Call and no dependency on the current turn or available credits.
    for p in (0..core.pub_len()).map(|i| core.get_pub(i)) {
        if p.from == h && p.key == key {
            if p.channel != ch
                || p.body_hash != digest_to_halves(&digest)
                || p.body_bytes != body.len() as u64
            {
                return Err(io_error("retry key conflict"));
            }
            return Ok(json!({"recorded":true,"retry":true}));
        }
    }
    if !healthy || core.had_failure() || core.is_closed() {
        return Err(io_error("board stopped or draining"));
    }
    let peers = || (0..core.num_members()).filter(|&i| i != h);
    if !peers().any(|i| core.member_state(i).active_turn != 0 || core.is_member_ready(i)) {
        return Err(io_error("VMs quiescent"));
    }
    if !peers().any(|i| {
        let peer = core.member_state(i);
        has_bit(route.wake_mask, i)
            && !peer.retired
            && peer.completed_turns < core.member_spec(i).max_requests
    }) {
        return Err(io_error("no target has another turn"));
    }
    let s = core.member_state(h);
    if s.active_turn == 0 || s.issued_mask == 0 || wal.read_progress(h).fetched != s.granted_p {
        return Err(io_error("client refreshing; try again"));
    }
    if s.fresh_posts >= core.max_posts_per_member() {
        return Err(io_error("post budget exhausted"));
    }
    // Invalid submissions must not consume the calls reserved for inbox reads.
    if body.is_empty()
        || body.len() as u64 > core.max_body_bytes()
        || wal.config().channels[ch]
            .allow
            .as_ref()
            .is_some_and(|a| !a.contains(&digest))
    {
        return Err(io_error("body outside channel limits"));
    }
    let member = wal.spec().member_names[h].clone();
    let header = BoardWireRequest::Post {
        channel: channel.into(),
        key,
        turn: s.active_turn,
        bytes: body.len() as u64,
    }
    .encode_header_line()?;
    let result = wal.handle_wire_frame(&member, &header, body)?;
    if !matches!(result.result, CallResultRecord::Fresh { .. }) {
        return Err(io_error("post not recorded"));
    }
    Ok(json!({"recorded":true,"retry":false}))
}

// Only replay the contiguous prefix already fetched by this member. The
// cursor counts local publications, never global indices or hidden traffic.
fn feed(wal: &Live, h: usize, after: u64) -> io::Result<Value> {
    let fetched = wal.read_progress(h).fetched;
    if after > fetched {
        return Err(io_error("cursor beyond inbox"));
    }
    // Reattach in bounded pages, never materialize the entire inbox in a single
    // subprocess response. The cursor counts only this member's messages.
    let mut messages = Vec::new();
    let mut bytes = 0;
    let core = wal.core();
    for (index, p) in (0..core.pub_len())
        .map(|i| core.get_pub(i))
        .filter(|p| has_bit(p.to_mask, h))
        .take(fetched as usize)
        .enumerate()
        .skip(after as usize)
    {
        if bytes >= lab_primitives::board::MAX_BOARD_REPLY_BYTES { break; }
        bytes += p.body_bytes * 2 + 256; // hex and per-message envelope
        let body = wal
            .objects()
            .get(&halves_to_digest(p.body_hash), p.body_bytes)?;
        messages.push(json!({
            "i":index + 1, "from":wal.spec().member_names[p.from],
            "channel":wal.spec().channel_names[p.channel], "hex":encode_hex(&body),
        }));
    }
    Ok(json!({
        "more":after + (messages.len() as u64) < fetched, "messages":messages, "reason":wal.close_reason().map(close_reason_str),
        "root":wal.closed_root()?.map(|d| encode_hex(&d)),
    }))
}
