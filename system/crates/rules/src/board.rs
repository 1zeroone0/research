//! Formally verified sans-I/O state machine for `rsc-board/1` (Verus / `vstd`).
//!
//! Models one board attempt (`KvmLive`, `KvmReplay`, or `LocalCooperative`) as a pure,
//! deterministic, append-only reducer over finite member/channel indices, bitmasks,
//! 32-byte SHA-256 digest halves, and checked budgets.
//!
//! Proved in Verus (zero `assume`/`admit`):
//!   1. Prefix, order & deduplication: every legal committed transition satisfies
//!      `monotonic_board_history` (transitive); publications have strictly increasing `wal_pos`
//!      strictly after their `causal_cut`, positive bounded size (`1..=max_body_bytes`), and
//!      unique `(from, key)` keys; `Close` is terminal forever; for admitted (`can_admit_call_spec`),
//!      active-session, size-valid posts, matching `(channel, body_hash, body_bytes)` retries are
//!      never refused, add no publication, and debit no fresh-post credit, while mismatching
//!      `(channel, body_hash, body_bytes)` under an existing `(from, key)` is proved to return
//!      `BoardError::Conflict`; rejected calls never mutate publications.
//!   2. Authority, projection & observable noninterference: `Fresh` publications require valid
//!      attempt, active issued turn matching `turn` (in `KvmLive`), channel ownership, positive
//!      bounded body size, allowlist membership, and fresh-post credit, and copy the channel's
//!      exact `to_mask`/`wake_mask` and grant `causal_cut` without mutating peer `member_states`;
//!      `KvmReplay` is strictly read-only over prefiltered source publications; `read` returns
//!      the exact dense 1-based suffix `(after + 1)..=G` (rejecting `after > G` as `Invalid`)
//!      with `(local_index, from, channel, body_bytes, body_hash)`; `get` cannot fetch outside
//!      `1..=G`; at the post-reserve floor (`calls_left <= post_reserve`), `call_read`/`call_get`
//!      return `None` without mutating state or spending call credit (`lab-engine::BoardWal`
//!      emits unlogged `Exhausted`); `lemma_two_run_noninterference` proves that any two
//!      well-formed histories with identical observable projections `(from, channel, body_hash,
//!      body_bytes, wakes_member)` — erasing `wal_pos`, `key`, `causal_cut`, and other members'
//!      masks — yield identical `member_ready_spec`, `spec_read_outcome`, and `spec_get_outcome`.
//!   3. Cursor & activation integrity: `0 <= F <= G <= P` for every member at every state; `G` is
//!      immutable during an open activation; `Finish(Ok)` requires every expected agent issued
//!      and sets `F := G` (never `P`); `Finish(Fail)` retires the member without advancing `F`;
//!      every late wake-eligible post in `(G, P]` keeps an unretired member with remaining slots
//!      ready; `Close(Normal)` requires zero active turns, no prior failure, opening batch done
//!      (`KvmLive`), and zero ready members; `Issue` sets exactly one unissued expected agent bit
//!      and preserves peers; constructor enforces `max_requests == max(agent_max_requests)`.
//!   4. Credit conservation & transition termination: checked arithmetic throughout; every
//!      post-open committed transition strictly decreases `total_tickets_of(self@)` (bounding
//!      the representable log, not imposing a research horizon; liveness of external schedulers/locks/providers is not
//!      proved here).
//!
//! Checked outside Verus (by `lab-primitives`, `lab-engine`, DST, and mutants):
//!   - Canonical JSON wire/WAL framing, SHA-256 hash chaining, CAS byte-to-digest integrity,
//!     WAL-before-Core durability, `flock` exclusion, transport `(attempt, member)` binding,
//!     and `Clone` equivalence of `BoardCore`.

use vstd::prelude::*;

verus! {

pub const MAX_BOARD_MEMBERS: usize = 32;
pub const MAX_BOARD_CHANNELS: usize = 64;
// Native sequence space, not a policy. Every successful call and grant
// advances wal_seq; no log can consume more than the entire sequence space.
// Older finite experiments replay with their original explicit credits.
pub const MAX_FRESH_POSTS_PER_MEMBER: u64 = u64::MAX;
pub const MAX_BODY_BYTES: u64 = 65_536;
pub const MAX_CALLS_PER_MEMBER: u64 = u64::MAX;
pub const MAX_BOARD_REQUESTS_PER_MEMBER: u64 = usize::MAX as u64 - 1; // next index into replay cuts
pub const MAX_AGENTS_PER_MEMBER: usize = 32;

#[derive(Clone, Copy)]
pub enum BoardMode {
    KvmLive,
    KvmReplay,
    LocalCooperative,
}

#[derive(Clone, Copy)]
pub enum BoardError {
    Invalid,
    Unavailable,
    PostDenied,
    Conflict,
    TooLarge,
    Exhausted,
}

#[derive(Clone, Copy)]
pub enum CloseReason {
    Normal,
    Failure,
    Cancelled,
}

#[derive(Clone, Copy)]
pub struct ChannelSpec {
    pub from: usize,
    pub to_mask: u32,
    pub wake_mask: u32,
    pub has_allowlist: bool,
    pub allow_start: usize,
    pub allow_len: usize,
}

#[derive(Clone, Copy)]
pub struct MemberSpec {
    pub max_requests: u64,
    pub agents_start: usize,
    pub agents_len: usize,
}

#[derive(Clone, Copy)]
pub struct Publication {
    pub wal_pos: u64,
    pub from: usize,
    pub channel: usize,
    pub key: u64,
    pub body_hash: (u128, u128),
    pub body_bytes: u64,
    pub to_mask: u32,
    pub wake_mask: u32,
    pub causal_cut: u64,
}

#[derive(Clone, Copy)]
pub struct VisibleEntry {
    pub local_index: u64,
    pub from: usize,
    pub channel: usize,
    pub body_bytes: u64,
    pub body_hash: (u128, u128),
}

#[derive(Clone, Copy)]
pub struct MemberRuntime {
    pub active_turn: u64,
    pub grant_wal_cut: u64,
    pub granted_p: u64,
    pub finished_p: u64,
    pub completed_turns: u64,
    pub issued_mask: u32,
    pub retired: bool,
    pub fresh_posts: u64,
    pub calls_used: u64,
}

#[derive(Clone, Copy)]
pub enum PostResult {
    Fresh { key: u64, pub_index: usize },
    Retry { key: u64, pub_index: usize },
    Err(BoardError),
}

pub enum ReadResult {
    Ok {
        turn: u64,
        visible_total: u64,
        entries: Vec<VisibleEntry>,
    },
    Err(BoardError),
}

#[derive(Clone, Copy)]
pub enum GetResult {
    Found { pub_index: usize, entry: Publication },
    Err(BoardError),
}

// ============================================================================
// Bitmask helpers (fixed-width u32 bit_vector lemmas)
// ============================================================================

pub open spec fn bit_set_u32(mask: u32, idx: u32) -> bool {
    idx < 32u32 && ((mask >> idx) & 1u32) != 0u32
}

pub open spec fn bit_set(mask: u32, idx: usize) -> bool {
    idx < 32 && bit_set_u32(mask, idx as u32)
}

pub fn has_bit(mask: u32, idx: usize) -> (b: bool)
    ensures
        b == bit_set(mask, idx),
{
    if idx < 32 {
        ((mask >> (idx as u32)) & 1u32) != 0u32
    } else {
        false
    }
}

proof fn lemma_set_bit_u32(mask: u32, idx: u32, j: u32)
    requires
        idx < 32u32,
        j < 32u32,
    ensures
        bit_set_u32(mask | (1u32 << idx), idx),
        j != idx ==> bit_set_u32(mask | (1u32 << idx), j) == bit_set_u32(mask, j),
{
    assert((((mask | (1u32 << idx)) >> idx) & 1u32) != 0u32) by (bit_vector)
        requires
            idx < 32u32,
    ;
    if j != idx {
        assert((((mask | (1u32 << idx)) >> j) & 1u32) == ((mask >> j) & 1u32)) by (bit_vector)
            requires
                idx < 32u32,
                j < 32u32,
                j != idx,
        ;
    }
}

proof fn lemma_zero_mask_empty(j: u32)
    requires
        j < 32u32,
    ensures
        !bit_set_u32(0u32, j),
{
    assert(((0u32 >> j) & 1u32) == 0u32) by (bit_vector)
        requires
            j < 32u32,
    ;
}

pub fn set_bit(mask: u32, idx: usize) -> (out: u32)
    requires
        idx < 32,
    ensures
        bit_set(out, idx),
        forall|j: usize| j < 32 && j != idx ==> bit_set(out, j) == bit_set(mask, j),
{
    let idx_u32 = idx as u32;
    let out = mask | (1u32 << idx_u32);
    proof {
        lemma_set_bit_u32(mask, idx_u32, idx_u32);
        assert forall|j: usize| j < 32 && j != idx implies bit_set(out, j) == bit_set(mask, j) by {
            lemma_set_bit_u32(mask, idx_u32, j as u32);
        }
    }
    out
}

// ============================================================================
// Pure specification helpers: projections, wake predicate, issue/ticket counts
// ============================================================================

pub open spec fn pub_visible_at(p: Publication, member: usize, cut: u64) -> bool {
    bit_set(p.to_mask, member) && p.wal_pos <= cut
}

pub open spec fn visible_seq_prefix(
    pubs: Seq<Publication>,
    member: usize,
    cut: u64,
    n: int,
) -> Seq<Publication>
    decreases n,
{
    if n <= 0 {
        Seq::empty()
    } else {
        let prev = visible_seq_prefix(pubs, member, cut, n - 1);
        let p = pubs[n - 1];
        if pub_visible_at(p, member, cut) {
            prev.push(p)
        } else {
            prev
        }
    }
}

pub open spec fn visible_seq(pubs: Seq<Publication>, member: usize, cut: u64) -> Seq<Publication> {
    visible_seq_prefix(pubs, member, cut, pubs.len() as int)
}

pub open spec fn wake_eligible_in_slice(vis: Seq<Publication>, member: usize, lo: nat, hi: nat) -> bool {
    exists|idx: int| lo <= idx < hi && idx < vis.len() && bit_set((#[trigger] vis[idx]).wake_mask, member)
}

pub open spec fn pubs_ordered(pubs: Seq<Publication>, wal_seq: u64) -> bool {
    &&& forall|i: int| 0 <= i < pubs.len() ==> {
        let p = #[trigger] pubs[i];
        &&& p.wal_pos < wal_seq
        &&& p.causal_cut < p.wal_pos
    }
    &&& forall|i: int, j: int|
        0 <= i < j < pubs.len() ==> (#[trigger] pubs[i]).wal_pos < (#[trigger] pubs[j]).wal_pos
}

pub open spec fn pubs_unique_keys(pubs: Seq<Publication>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < pubs.len() ==> !(#[trigger] pubs[i].from == #[trigger] pubs[j].from
            && pubs[i].key == pubs[j].key)
}

pub open spec fn agent_expected_at(
    agent_max: Seq<u64>,
    ms: MemberSpec,
    a: usize,
    turn: u64,
) -> bool {
    turn > 0 && a < ms.agents_len && agent_max[ms.agents_start + a] >= turn
}

pub open spec fn count_unissued_prefix(
    agent_max: Seq<u64>,
    ms: MemberSpec,
    turn: u64,
    issued_mask: u32,
    k: int,
) -> nat
    decreases k,
{
    if k <= 0 {
        0
    } else {
        count_unissued_prefix(agent_max, ms, turn, issued_mask, k - 1)
            + if agent_expected_at(agent_max, ms, (k - 1) as usize, turn)
                && !bit_set(issued_mask, (k - 1) as usize)
            {
                1nat
            } else {
                0nat
            }
    }
}

pub open spec fn count_agents_at_turn(
    agent_max: Seq<u64>,
    ms: MemberSpec,
    turn: u64,
) -> nat {
    count_unissued_prefix(agent_max, ms, turn, 0u32, ms.agents_len as int)
}

pub open spec fn remaining_future_issues_prefix(
    agent_max: Seq<u64>,
    ms: MemberSpec,
    next_turn: u64,
    remaining_turns: nat,
) -> nat
    decreases remaining_turns,
{
    if remaining_turns == 0 {
        0
    } else {
        count_agents_at_turn(agent_max, ms, next_turn)
            + remaining_future_issues_prefix(
                agent_max,
                ms,
                (next_turn + 1) as u64,
                (remaining_turns - 1) as nat,
            )
    }
}

pub open spec fn member_tickets(
    mode: BoardMode,
    closed: bool,
    ms: MemberSpec,
    mr: MemberRuntime,
    agent_max: Seq<u64>,
    max_calls: u64,
) -> nat {
    if closed || mr.retired {
        0
    } else {
        let call_tickets: nat = if mr.calls_used <= max_calls {
            (max_calls - mr.calls_used) as nat
        } else {
            0
        };
        match mode {
            BoardMode::LocalCooperative => call_tickets,
            BoardMode::KvmLive | BoardMode::KvmReplay => {
                let rem_turns: nat = if mr.completed_turns <= ms.max_requests {
                    (ms.max_requests - mr.completed_turns) as nat
                } else {
                    0
                };
                let grant_tickets: nat = rem_turns;
                let finish_tickets: nat = rem_turns + if mr.active_turn > 0 { 1nat } else { 0nat };
                let active_issue_tickets: nat = if mr.active_turn > 0 {
                    count_unissued_prefix(
                        agent_max,
                        ms,
                        mr.active_turn,
                        mr.issued_mask,
                        ms.agents_len as int,
                    )
                } else {
                    0
                };
                let future_issue_tickets: nat = remaining_future_issues_prefix(
                    agent_max,
                    ms,
                    (mr.completed_turns + 1) as u64,
                    rem_turns,
                );
                grant_tickets + finish_tickets + active_issue_tickets + future_issue_tickets + call_tickets
            }
        }
    }
}

pub open spec fn sum_member_tickets_prefix(
    mode: BoardMode,
    closed: bool,
    members: Seq<MemberSpec>,
    states: Seq<MemberRuntime>,
    agent_max: Seq<u64>,
    max_calls: u64,
    n: int,
) -> nat
    decreases n,
{
    if n <= 0 {
        0
    } else {
        sum_member_tickets_prefix(mode, closed, members, states, agent_max, max_calls, n - 1)
            + member_tickets(mode, closed, members[n - 1], states[n - 1], agent_max, max_calls)
    }
}

pub open spec fn total_tickets_of(v: BoardCoreView) -> nat {
    (if v.closed { 0nat } else { 1nat })
        + sum_member_tickets_prefix(
            v.mode,
            v.closed,
            v.members,
            v.member_states,
            v.agent_max_requests,
            v.max_calls_per_member,
            v.members.len() as int,
        )
}

// ============================================================================
// Core View, Monotonicity & Noninterference Lemmas
// ============================================================================

pub ghost struct BoardCoreView {
    pub attempt: u64,
    pub mode: BoardMode,
    pub channels: Seq<ChannelSpec>,
    pub members: Seq<MemberSpec>,
    pub agent_max_requests: Seq<u64>,
    pub allowlist: Seq<(u128, u128)>,
    pub replay_cuts: Seq<u64>,
    pub max_posts_per_member: u64,
    pub max_calls_per_member: u64,
    pub max_body_bytes: u64,
    pub wal_seq: u64,
    pub opened_batch: bool,
    pub closed: bool,
    pub had_failure: bool,
    pub member_states: Seq<MemberRuntime>,
    pub pubs: Seq<Publication>,
}

pub open spec fn monotonic_board_history(a: BoardCoreView, b: BoardCoreView) -> bool {
    &&& a.attempt == b.attempt
    &&& a.mode == b.mode
    &&& a.channels == b.channels
    &&& a.members == b.members
    &&& a.agent_max_requests == b.agent_max_requests
    &&& a.allowlist == b.allowlist
    &&& a.replay_cuts == b.replay_cuts
    &&& a.max_posts_per_member == b.max_posts_per_member
    &&& a.max_calls_per_member == b.max_calls_per_member
    &&& a.max_body_bytes == b.max_body_bytes
    &&& a.wal_seq <= b.wal_seq
    &&& (a.opened_batch ==> b.opened_batch)
    &&& (a.closed ==> b == a)
    &&& (a.had_failure ==> b.had_failure)
    &&& a.pubs.len() <= b.pubs.len()
    &&& forall|i: int| 0 <= i < a.pubs.len() ==> #[trigger] b.pubs[i] == a.pubs[i]
    &&& a.member_states.len() == b.member_states.len()
    &&& forall|m: int| 0 <= m < a.member_states.len() ==> {
        let ma = #[trigger] a.member_states[m];
        let mb = b.member_states[m];
        &&& (ma.retired ==> mb.retired)
        &&& ma.completed_turns <= mb.completed_turns
        &&& ma.finished_p <= mb.finished_p
        &&& ma.fresh_posts <= mb.fresh_posts
        &&& ma.calls_used <= mb.calls_used
    }
}

pub proof fn monotonic_board_history_transitive(
    a: BoardCoreView,
    b: BoardCoreView,
    c: BoardCoreView,
)
    requires
        monotonic_board_history(a, b),
        monotonic_board_history(b, c),
    ensures
        monotonic_board_history(a, c),
{
    assert forall|i: int| 0 <= i < a.pubs.len() implies #[trigger] c.pubs[i] == a.pubs[i] by {
        assert(b.pubs[i] == a.pubs[i]);
        assert(c.pubs[i] == b.pubs[i]);
    }
    assert forall|m: int| 0 <= m < a.member_states.len() implies {
        let ma = #[trigger] a.member_states[m];
        let mc = c.member_states[m];
        &&& (ma.retired ==> mc.retired)
        &&& ma.completed_turns <= mc.completed_turns
        &&& ma.finished_p <= mc.finished_p
        &&& ma.fresh_posts <= mc.fresh_posts
        &&& ma.calls_used <= mc.calls_used
    } by {
        let ma = a.member_states[m];
        let mb = b.member_states[m];
        let mc = c.member_states[m];
        assert(ma.completed_turns <= mb.completed_turns && mb.completed_turns <= mc.completed_turns);
        assert(ma.finished_p <= mb.finished_p && mb.finished_p <= mc.finished_p);
        assert(ma.fresh_posts <= mb.fresh_posts && mb.fresh_posts <= mc.fresh_posts);
        assert(ma.calls_used <= mb.calls_used && mb.calls_used <= mc.calls_used);
    }
}

proof fn lemma_visible_prefix_eq(
    pubs: Seq<Publication>,
    p: Publication,
    member: usize,
    cut: u64,
    n: int,
)
    requires
        0 <= n <= pubs.len(),
    ensures
        visible_seq_prefix(pubs.push(p), member, cut, n) == visible_seq_prefix(pubs, member, cut, n),
    decreases n,
{
    if n > 0 {
        lemma_visible_prefix_eq(pubs, p, member, cut, n - 1);
        assert(pubs.push(p)[n - 1] == pubs[n - 1]);
    }
}

pub proof fn lemma_visible_push(
    pubs: Seq<Publication>,
    p: Publication,
    member: usize,
    cut: u64,
)
    ensures
        visible_seq(pubs.push(p), member, cut) == (if pub_visible_at(p, member, cut) {
            visible_seq(pubs, member, cut).push(p)
        } else {
            visible_seq(pubs, member, cut)
        }),
{
    let n = pubs.len() as int;
    lemma_visible_prefix_eq(pubs, p, member, cut, n);
    assert(pubs.push(p)[n] == p);
}

pub proof fn lemma_visible_elements_valid(
    pubs: Seq<Publication>,
    member: usize,
    cut: u64,
    n: int,
)
    requires
        0 <= n <= pubs.len(),
    ensures
        forall|k: int|
            0 <= k < visible_seq_prefix(pubs, member, cut, n).len() ==>
                pub_visible_at(#[trigger] visible_seq_prefix(pubs, member, cut, n)[k], member, cut),
    decreases n,
{
    if n > 0 {
        lemma_visible_elements_valid(pubs, member, cut, n - 1);
        let prev = visible_seq_prefix(pubs, member, cut, n - 1);
        let p = pubs[n - 1];
        if pub_visible_at(p, member, cut) {
            assert forall|k: int| 0 <= k < prev.push(p).len() implies
                pub_visible_at(#[trigger] prev.push(p)[k], member, cut)
            by {
                if k < prev.len() {
                    assert(prev.push(p)[k] == prev[k]);
                } else {
                    assert(prev.push(p)[k] == p);
                }
            }
        }
    }
}

pub proof fn lemma_visible_all_below_cut(
    pubs: Seq<Publication>,
    member: usize,
    cut1: u64,
    cut2: u64,
    n: int,
)
    requires
        0 <= n <= pubs.len(),
        cut1 <= cut2,
        forall|i: int| 0 <= i < n ==> (#[trigger] pubs[i]).wal_pos <= cut1,
    ensures
        visible_seq_prefix(pubs, member, cut1, n) == visible_seq_prefix(pubs, member, cut2, n),
    decreases n,
{
    if n > 0 {
        lemma_visible_all_below_cut(pubs, member, cut1, cut2, n - 1);
        assert(pubs[n - 1].wal_pos <= cut1);
        assert(pubs[n - 1].wal_pos <= cut2);
    }
}

pub proof fn lemma_visible_mono_prefix(
    pubs: Seq<Publication>,
    member: usize,
    cut1: u64,
    cut2: u64,
    n: int,
)
    requires
        0 <= n <= pubs.len(),
        cut1 <= cut2,
        forall|i: int, j: int|
            0 <= i < j < pubs.len() ==> (#[trigger] pubs[i]).wal_pos < (#[trigger] pubs[j]).wal_pos,
    ensures
        visible_seq_prefix(pubs, member, cut1, n).len() <= visible_seq_prefix(pubs, member, cut2, n).len(),
        forall|k: int|
            0 <= k < visible_seq_prefix(pubs, member, cut1, n).len() ==>
                #[trigger] visible_seq_prefix(pubs, member, cut2, n)[k]
                    == visible_seq_prefix(pubs, member, cut1, n)[k],
    decreases n,
{
    if n > 0 {
        lemma_visible_mono_prefix(pubs, member, cut1, cut2, n - 1);
        let p = pubs[n - 1];
        if p.wal_pos <= cut1 {
            assert forall|i: int| 0 <= i < n - 1 implies (#[trigger] pubs[i]).wal_pos <= cut1 by {
                assert(pubs[i].wal_pos < pubs[n - 1].wal_pos);
            }
            lemma_visible_all_below_cut(pubs, member, cut1, cut2, n - 1);
        } else {
            let v1 = visible_seq_prefix(pubs, member, cut1, n - 1);
            let v2 = visible_seq_prefix(pubs, member, cut2, n - 1);
            if pub_visible_at(p, member, cut2) {
                assert forall|k: int| 0 <= k < v1.len() implies #[trigger] v2.push(p)[k] == v1[k] by {
                    assert(v2.push(p)[k] == v2[k]);
                }
            }
        }
    }
}

pub proof fn lemma_visible_len_le_pubs(
    pubs: Seq<Publication>,
    member: usize,
    cut: u64,
    n: int,
)
    requires
        0 <= n <= pubs.len(),
    ensures
        visible_seq_prefix(pubs, member, cut, n).len() <= n,
    decreases n,
{
    if n > 0 {
        lemma_visible_len_le_pubs(pubs, member, cut, n - 1);
    }
}

/// Observable projection of a publication as seen by one member: erases global `wal_pos`,
/// sender-local `key`, `causal_cut`, and every other member's `to_mask`/`wake_mask` bits.
pub ghost struct ObservablePub {
    pub from: usize,
    pub channel: usize,
    pub body_hash: (u128, u128),
    pub body_bytes: u64,
    pub wakes_member: bool,
}

pub open spec fn observe_pub(p: Publication, member: usize) -> ObservablePub {
    ObservablePub {
        from: p.from,
        channel: p.channel,
        body_hash: p.body_hash,
        body_bytes: p.body_bytes,
        wakes_member: bit_set(p.wake_mask, member),
    }
}

pub open spec fn observable_seq(
    pubs: Seq<Publication>,
    member: usize,
    cut: u64,
) -> Seq<ObservablePub> {
    let vis = visible_seq(pubs, member, cut);
    Seq::new(vis.len(), |i: int| observe_pub(vis[i], member))
}

pub open spec fn observable_wake_in_slice(obs: Seq<ObservablePub>, lo: nat, hi: nat) -> bool {
    exists|idx: int| lo <= idx < hi && idx < obs.len() && (#[trigger] obs[idx]).wakes_member
}

pub open spec fn spec_member_has_writable_channel(v: BoardCoreView, member: usize) -> bool {
    exists|c: int| 0 <= c < v.channels.len() && (#[trigger] v.channels[c]).from == member
}

pub open spec fn spec_remaining_calls(v: BoardCoreView, member: usize) -> nat {
    let mr = v.member_states[member as int];
    if mr.calls_used <= v.max_calls_per_member {
        (v.max_calls_per_member - mr.calls_used) as nat
    } else {
        0
    }
}

pub open spec fn spec_post_reserve(v: BoardCoreView, member: usize) -> nat {
    match v.mode {
        BoardMode::KvmReplay => 0,
        BoardMode::KvmLive | BoardMode::LocalCooperative => {
            if v.max_calls_per_member != u64::MAX && spec_member_has_writable_channel(v, member) {
                let mr = v.member_states[member as int];
                if mr.fresh_posts <= v.max_posts_per_member {
                    (v.max_posts_per_member - mr.fresh_posts) as nat
                } else {
                    0
                }
            } else {
                0
            }
        }
    }
}

pub open spec fn spec_read_reserved_for_posts(v: BoardCoreView, member: usize) -> bool {
    spec_remaining_calls(v, member) <= spec_post_reserve(v, member)
}

pub open spec fn spec_session_active(v: BoardCoreView, member: usize) -> bool {
    let mr = v.member_states[member as int];
    match v.mode {
        BoardMode::KvmLive | BoardMode::KvmReplay => mr.active_turn > 0 && mr.issued_mask != 0,
        BoardMode::LocalCooperative => true,
    }
}

pub open spec fn spec_eff_cut(v: BoardCoreView, member: usize) -> u64 {
    match v.mode {
        BoardMode::LocalCooperative => (v.wal_seq - 1) as u64,
        BoardMode::KvmLive | BoardMode::KvmReplay => v.member_states[member as int].grant_wal_cut,
    }
}

pub ghost enum SpecReadOutcome {
    Ok {
        turn: u64,
        visible_total: u64,
        entries: Seq<VisibleEntry>,
    },
    Err(BoardError),
}

pub ghost enum SpecGetOutcome {
    Found {
        from: usize,
        channel: usize,
        body_bytes: u64,
        body_hash: (u128, u128),
    },
    Err(BoardError),
}

pub open spec fn spec_read_outcome(v: BoardCoreView, member: usize, after: u64) -> SpecReadOutcome {
    let mr = v.member_states[member as int];
    if !spec_session_active(v, member) {
        SpecReadOutcome::Err(BoardError::Unavailable)
    } else if spec_read_reserved_for_posts(v, member) {
        SpecReadOutcome::Err(BoardError::Exhausted)
    } else {
        let obs = observable_seq(v.pubs, member, spec_eff_cut(v, member));
        let vis_total = obs.len() as u64;
        if after > vis_total {
            SpecReadOutcome::Err(BoardError::Invalid)
        } else {
            let count = (vis_total - after) as nat;
            let entries = Seq::new(count, |k: int| {
                let idx = (after as int) + k;
                VisibleEntry {
                    local_index: (after + 1 + (k as u64)) as u64,
                    from: obs[idx].from,
                    channel: obs[idx].channel,
                    body_bytes: obs[idx].body_bytes,
                    body_hash: obs[idx].body_hash,
                }
            });
            SpecReadOutcome::Ok {
                turn: mr.active_turn,
                visible_total: vis_total,
                entries,
            }
        }
    }
}

pub open spec fn spec_get_outcome(v: BoardCoreView, member: usize, local_index: u64) -> SpecGetOutcome {
    if !spec_session_active(v, member) {
        SpecGetOutcome::Err(BoardError::Unavailable)
    } else if spec_read_reserved_for_posts(v, member) {
        SpecGetOutcome::Err(BoardError::Exhausted)
    } else {
        let obs = observable_seq(v.pubs, member, spec_eff_cut(v, member));
        if local_index == 0 || (local_index as nat) > obs.len() {
            SpecGetOutcome::Err(BoardError::Invalid)
        } else {
            let p = obs[(local_index - 1) as int];
            SpecGetOutcome::Found {
                from: p.from,
                channel: p.channel,
                body_bytes: p.body_bytes,
                body_hash: p.body_hash,
            }
        }
    }
}

pub proof fn lemma_wake_iff_observable(
    pubs: Seq<Publication>,
    member: usize,
    cut: u64,
    lo: nat,
    hi: nat,
)
    ensures
        wake_eligible_in_slice(visible_seq(pubs, member, cut), member, lo, hi)
            == observable_wake_in_slice(observable_seq(pubs, member, cut), lo, hi),
{
    let vis = visible_seq(pubs, member, cut);
    let obs = observable_seq(pubs, member, cut);
    if wake_eligible_in_slice(vis, member, lo, hi) {
        let idx = choose|i: int| lo <= i < hi && i < vis.len() && bit_set((#[trigger] vis[i]).wake_mask, member);
        assert(obs[idx] == observe_pub(vis[idx], member));
        assert(obs[idx].wakes_member);
    }
    if observable_wake_in_slice(obs, lo, hi) {
        let idx = choose|i: int| lo <= i < hi && i < obs.len() && (#[trigger] obs[i]).wakes_member;
        assert(obs[idx] == observe_pub(vis[idx], member));
        assert(bit_set(vis[idx].wake_mask, member));
    }
}

/// Real two-run noninterference theorem:
/// Given two well-formed board states `b1`, `b2` that may have completely different hidden
/// traffic, `wal_seq`, `wal_pos`, `key`s, `causal_cut`s, `grant_wal_cut`s, and peer masks,
/// if `member`'s own config/runtime state and observable projections match, then:
///   1. `member_ready_spec` is identical,
///   2. `spec_read_outcome` (error or exact dense `(i, from, channel, bytes, sha256)` suffix) is identical,
///   3. `spec_get_outcome` (error or `(from, channel, bytes, sha256)`) is identical.
pub proof fn lemma_two_run_noninterference(
    b1: BoardCore,
    b2: BoardCore,
    member: usize,
    after: u64,
    local_index: u64,
)
    requires
        b1.wf(),
        b2.wf(),
        b1@.mode == b2@.mode,
        b1@.closed == b2@.closed,
        b1@.opened_batch == b2@.opened_batch,
        member < b1@.members.len(),
        member < b2@.members.len(),
        b1@.members[member as int] == b2@.members[member as int],
        b1@.max_posts_per_member == b2@.max_posts_per_member,
        b1@.max_calls_per_member == b2@.max_calls_per_member,
        spec_member_has_writable_channel(b1@, member) == spec_member_has_writable_channel(b2@, member),
        b1@.member_states[member as int].active_turn == b2@.member_states[member as int].active_turn,
        b1@.member_states[member as int].granted_p == b2@.member_states[member as int].granted_p,
        b1@.member_states[member as int].finished_p == b2@.member_states[member as int].finished_p,
        b1@.member_states[member as int].completed_turns == b2@.member_states[member as int].completed_turns,
        b1@.member_states[member as int].issued_mask == b2@.member_states[member as int].issued_mask,
        b1@.member_states[member as int].retired == b2@.member_states[member as int].retired,
        b1@.member_states[member as int].fresh_posts == b2@.member_states[member as int].fresh_posts,
        b1@.member_states[member as int].calls_used == b2@.member_states[member as int].calls_used,
        observable_seq(b1@.pubs, member, spec_eff_cut(b1@, member))
            == observable_seq(b2@.pubs, member, spec_eff_cut(b2@, member)),
        observable_seq(b1@.pubs, member, u64::MAX)
            == observable_seq(b2@.pubs, member, u64::MAX),
    ensures
        b1.member_ready_spec(member as int) == b2.member_ready_spec(member as int),
        spec_read_outcome(b1@, member, after) == spec_read_outcome(b2@, member, after),
        spec_get_outcome(b1@, member, local_index) == spec_get_outcome(b2@, member, local_index),
{
    lemma_wake_iff_observable(
        b1@.pubs,
        member,
        u64::MAX,
        b1@.member_states[member as int].finished_p as nat,
        visible_seq(b1@.pubs, member, u64::MAX).len(),
    );
    lemma_wake_iff_observable(
        b2@.pubs,
        member,
        u64::MAX,
        b2@.member_states[member as int].finished_p as nat,
        visible_seq(b2@.pubs, member, u64::MAX).len(),
    );
}

/// Hidden publication invariance: appending an entry not addressed to `member` leaves
/// `member`'s observable projection and wake eligibility unchanged.
pub proof fn lemma_hidden_pub_invisible(
    pubs: Seq<Publication>,
    p: Publication,
    member: usize,
    cut: u64,
    finished: nat,
)
    requires
        !bit_set(p.to_mask, member),
    ensures
        visible_seq(pubs.push(p), member, cut) == visible_seq(pubs, member, cut),
        observable_seq(pubs.push(p), member, cut) == observable_seq(pubs, member, cut),
        wake_eligible_in_slice(
            visible_seq(pubs.push(p), member, cut),
            member,
            finished,
            visible_seq(pubs.push(p), member, cut).len(),
        ) == wake_eligible_in_slice(
            visible_seq(pubs, member, cut),
            member,
            finished,
            visible_seq(pubs, member, cut).len(),
        ),
{
    lemma_visible_push(pubs, p, member, cut);
}

/// Shift invariance: if two histories (e.g., one with hidden traffic inserted earlier, shifting
/// `wal_pos`/`key`/`causal_cut`/other-member masks) have the same visible count and elementwise
/// equal `observe_pub`, their `observable_seq` projections are identical.
pub proof fn lemma_observable_erases_hidden_metadata(
    pubs1: Seq<Publication>,
    pubs2: Seq<Publication>,
    member: usize,
    cut1: u64,
    cut2: u64,
)
    requires
        visible_seq(pubs1, member, cut1).len() == visible_seq(pubs2, member, cut2).len(),
        forall|i: int| 0 <= i < visible_seq(pubs1, member, cut1).len() ==>
            observe_pub(#[trigger] visible_seq(pubs1, member, cut1)[i], member)
                == observe_pub(visible_seq(pubs2, member, cut2)[i], member),
    ensures
        observable_seq(pubs1, member, cut1) == observable_seq(pubs2, member, cut2),
{
    assert(observable_seq(pubs1, member, cut1) =~= observable_seq(pubs2, member, cut2));
}

/// Subtractive replay property: every entry in a replay reader's view comes from the
/// pre-filtered source publication set at `wal_pos <= cut`, never inventing new publications.
pub proof fn lemma_replay_subtractive(
    source_pubs: Seq<Publication>,
    cut: u64,
)
    requires
        forall|i: int| 0 <= i < source_pubs.len() ==> bit_set((#[trigger] source_pubs[i]).to_mask, 0),
    ensures
        visible_seq(source_pubs, 0, cut).len() <= source_pubs.len(),
        forall|k: int| 0 <= k < visible_seq(source_pubs, 0, cut).len() ==>
            (#[trigger] visible_seq(source_pubs, 0, cut)[k]).wal_pos <= cut
                && bit_set(visible_seq(source_pubs, 0, cut)[k].to_mask, 0),
{
    lemma_visible_len_le_pubs(source_pubs, 0, cut, source_pubs.len() as int);
    lemma_visible_elements_valid(source_pubs, 0, cut, source_pubs.len() as int);
}

// ============================================================================
// Ticket accounting lemmas
// ============================================================================

proof fn lemma_count_unissued_all_issued(
    agent_max: Seq<u64>,
    ms: MemberSpec,
    turn: u64,
    issued_mask: u32,
    k: int,
)
    requires
        0 <= k <= ms.agents_len,
        forall|a: usize| a < k && #[trigger] agent_expected_at(agent_max, ms, a, turn) ==> bit_set(issued_mask, a),
    ensures
        count_unissued_prefix(agent_max, ms, turn, issued_mask, k) == 0,
    decreases k,
{
    if k > 0 {
        lemma_count_unissued_all_issued(agent_max, ms, turn, issued_mask, k - 1);
    }
}

proof fn lemma_count_unissued_set_bit(
    agent_max: Seq<u64>,
    ms: MemberSpec,
    turn: u64,
    issued_mask: u32,
    new_mask: u32,
    agent: usize,
    k: int,
)
    requires
        0 <= k <= ms.agents_len,
        ms.agents_len <= 32,
        agent < ms.agents_len,
        agent_expected_at(agent_max, ms, agent, turn),
        !bit_set(issued_mask, agent),
        bit_set(new_mask, agent),
        forall|j: usize| j < 32 && j != agent ==> bit_set(new_mask, j) == bit_set(issued_mask, j),
    ensures
        k <= agent ==> count_unissued_prefix(agent_max, ms, turn, new_mask, k)
            == count_unissued_prefix(agent_max, ms, turn, issued_mask, k),
        agent < k ==> count_unissued_prefix(agent_max, ms, turn, new_mask, k) + 1
            == count_unissued_prefix(agent_max, ms, turn, issued_mask, k),
    decreases k,
{
    if k > 0 {
        lemma_count_unissued_set_bit(agent_max, ms, turn, issued_mask, new_mask, agent, k - 1);
        let idx = (k - 1) as usize;
        if idx != agent {
            assert(bit_set(new_mask, idx) == bit_set(issued_mask, idx));
        }
    }
}

proof fn lemma_sum_member_tickets_update(
    mode: BoardMode,
    closed: bool,
    members: Seq<MemberSpec>,
    states: Seq<MemberRuntime>,
    agent_max: Seq<u64>,
    max_calls: u64,
    idx: int,
    new_state: MemberRuntime,
    n: int,
)
    requires
        0 <= n <= members.len(),
        states.len() == members.len(),
        0 <= idx < members.len(),
    ensures
        n <= idx ==> sum_member_tickets_prefix(
            mode,
            closed,
            members,
            states.update(idx, new_state),
            agent_max,
            max_calls,
            n,
        ) == sum_member_tickets_prefix(mode, closed, members, states, agent_max, max_calls, n),
        idx < n ==> sum_member_tickets_prefix(
            mode,
            closed,
            members,
            states.update(idx, new_state),
            agent_max,
            max_calls,
            n,
        ) + member_tickets(mode, closed, members[idx], states[idx], agent_max, max_calls)
            == sum_member_tickets_prefix(mode, closed, members, states, agent_max, max_calls, n)
                + member_tickets(mode, closed, members[idx], new_state, agent_max, max_calls),
    decreases n,
{
    if n > 0 {
        lemma_sum_member_tickets_update(
            mode,
            closed,
            members,
            states,
            agent_max,
            max_calls,
            idx,
            new_state,
            n - 1,
        );
    }
}

proof fn lemma_sum_member_tickets_closed_zero(
    mode: BoardMode,
    members: Seq<MemberSpec>,
    states: Seq<MemberRuntime>,
    agent_max: Seq<u64>,
    max_calls: u64,
    n: int,
)
    requires
        0 <= n <= members.len(),
        states.len() == members.len(),
    ensures
        sum_member_tickets_prefix(mode, true, members, states, agent_max, max_calls, n) == 0,
    decreases n,
{
    if n > 0 {
        lemma_sum_member_tickets_closed_zero(mode, members, states, agent_max, max_calls, n - 1);
    }
}

// ============================================================================
// BoardCore: executable Verus reducer
// ============================================================================

pub struct BoardCore {
    attempt: u64,
    mode: BoardMode,
    channels: Vec<ChannelSpec>,
    members: Vec<MemberSpec>,
    agent_max_requests: Vec<u64>,
    allowlist: Vec<(u128, u128)>,
    replay_cuts: Vec<u64>,
    max_posts_per_member: u64,
    max_calls_per_member: u64,
    max_body_bytes: u64,
    wal_seq: u64,
    opened_batch: bool,
    closed: bool,
    had_failure: bool,
    member_states: Vec<MemberRuntime>,
    pubs: Vec<Publication>,
}

impl BoardCore {
    pub closed spec fn view(self) -> BoardCoreView {
        BoardCoreView {
            attempt: self.attempt,
            mode: self.mode,
            channels: self.channels@,
            members: self.members@,
            agent_max_requests: self.agent_max_requests@,
            allowlist: self.allowlist@,
            replay_cuts: self.replay_cuts@,
            max_posts_per_member: self.max_posts_per_member,
            max_calls_per_member: self.max_calls_per_member,
            max_body_bytes: self.max_body_bytes,
            wal_seq: self.wal_seq,
            opened_batch: self.opened_batch,
            closed: self.closed,
            had_failure: self.had_failure,
            member_states: self.member_states@,
            pubs: self.pubs@,
        }
    }

    pub open spec fn valid_config(self) -> bool {
        let v = self@;
        &&& 1 <= v.members.len() <= MAX_BOARD_MEMBERS
        &&& v.channels.len() <= MAX_BOARD_CHANNELS
        &&& v.max_posts_per_member <= MAX_FRESH_POSTS_PER_MEMBER
        &&& v.max_calls_per_member <= MAX_CALLS_PER_MEMBER
        &&& 1 <= v.max_body_bytes <= MAX_BODY_BYTES
        &&& forall|c: int| 0 <= c < v.channels.len() ==> {
            let ch = #[trigger] v.channels[c];
            &&& ch.from < v.members.len()
            &&& ch.allow_start + ch.allow_len <= v.allowlist.len()
            &&& forall|m: usize| m < 32 && bit_set(ch.to_mask, m) ==> (m as int) < v.members.len()
            &&& forall|m: usize| m < 32 && bit_set(ch.wake_mask, m) ==> bit_set(ch.to_mask, m)
        }
        &&& forall|m: int| 0 <= m < v.members.len() ==> {
            let ms = #[trigger] v.members[m];
            &&& ms.max_requests <= MAX_BOARD_REQUESTS_PER_MEMBER
            &&& ms.agents_len <= MAX_AGENTS_PER_MEMBER
            &&& ms.agents_start + ms.agents_len <= v.agent_max_requests.len()
            &&& match v.mode {
                BoardMode::KvmLive | BoardMode::KvmReplay => {
                    &&& ms.max_requests >= 1
                    &&& ms.agents_len >= 1
                    &&& forall|a: int| 0 <= a < ms.agents_len ==>
                        1 <= (#[trigger] v.agent_max_requests[ms.agents_start + a]) <= ms.max_requests
                    &&& exists|a: int| 0 <= a < ms.agents_len
                        && (#[trigger] v.agent_max_requests[ms.agents_start + a]) == ms.max_requests
                }
                BoardMode::LocalCooperative => true,
            }
        }
        &&& match v.mode {
            BoardMode::KvmReplay => {
                &&& v.members.len() == 1
                &&& v.channels.len() == 0
                &&& v.replay_cuts.len() == v.members[0].max_requests
                &&& forall|i: int, j: int|
                    0 <= i < j < v.replay_cuts.len() ==> (#[trigger] v.replay_cuts[i]) <= (#[trigger] v.replay_cuts[j])
            }
            BoardMode::KvmLive | BoardMode::LocalCooperative => v.replay_cuts.len() == 0,
        }
    }

    pub open spec fn member_ready_spec(self, m: int) -> bool {
        let v = self@;
        &&& 0 <= m < v.members.len()
        &&& !v.closed
        &&& !v.member_states[m].retired
        &&& v.member_states[m].active_turn == 0
        &&& v.member_states[m].completed_turns < v.members[m].max_requests
        &&& match v.mode {
            BoardMode::KvmLive => {
                let vis = visible_seq(v.pubs, m as usize, u64::MAX);
                &&& v.opened_batch
                &&& wake_eligible_in_slice(vis, m as usize, v.member_states[m].finished_p as nat, vis.len())
            }
            BoardMode::KvmReplay => true,
            BoardMode::LocalCooperative => false,
        }
    }

    pub open spec fn wf(self) -> bool {
        let v = self@;
        &&& self.valid_config()
        &&& v.member_states.len() == v.members.len()
        &&& v.wal_seq >= 1
        &&& (v.mode is KvmLive && !v.opened_batch ==> v.pubs.len() == 0)
        &&& forall|i: int| 0 <= i < v.pubs.len() ==>
            1 <= (#[trigger] v.pubs[i]).body_bytes <= v.max_body_bytes
        &&& match v.mode {
            BoardMode::KvmReplay => {
                &&& forall|i: int| 0 <= i < v.pubs.len() ==>
                    bit_set((#[trigger] v.pubs[i]).to_mask, 0) && v.pubs[i].wake_mask == 0
                &&& forall|i: int, j: int|
                    0 <= i < j < v.pubs.len() ==> (#[trigger] v.pubs[i]).wal_pos < (#[trigger] v.pubs[j]).wal_pos
            }
            BoardMode::KvmLive | BoardMode::LocalCooperative => {
                &&& pubs_ordered(v.pubs, v.wal_seq)
                &&& pubs_unique_keys(v.pubs)
            }
        }
        &&& forall|m: int| 0 <= m < v.members.len() ==> {
            let ms = #[trigger] v.members[m];
            let mr = v.member_states[m];
            let p_len = visible_seq(v.pubs, m as usize, u64::MAX).len();
            &&& mr.completed_turns <= ms.max_requests
            &&& mr.fresh_posts <= v.max_posts_per_member
            &&& mr.calls_used <= v.max_calls_per_member
            &&& mr.finished_p <= mr.granted_p
            &&& (mr.granted_p as nat) <= p_len
            &&& (mr.active_turn == 0 ==> mr.issued_mask == 0)
            &&& (mr.retired ==> mr.active_turn == 0)
            &&& (mr.completed_turns == 0 ==> mr.active_turn == 0 && mr.finished_p == 0 && mr.granted_p == 0)
            &&& (mr.active_turn > 0 ==> {
                &&& mr.active_turn == mr.completed_turns
                &&& mr.active_turn <= ms.max_requests
                &&& (mr.granted_p as nat) == visible_seq(v.pubs, m as usize, mr.grant_wal_cut).len()
                &&& match v.mode {
                    BoardMode::KvmLive => mr.grant_wal_cut < v.wal_seq,
                    BoardMode::KvmReplay => true,
                    BoardMode::LocalCooperative => false,
                }
            })
            &&& (mr.completed_turns > 0 && mr.active_turn == 0 && !mr.retired ==> {
                &&& (mr.granted_p as nat) == visible_seq(v.pubs, m as usize, mr.grant_wal_cut).len()
                &&& mr.finished_p == mr.granted_p
                &&& match v.mode {
                    BoardMode::KvmLive => mr.grant_wal_cut < v.wal_seq,
                    BoardMode::KvmReplay => true,
                    BoardMode::LocalCooperative => false,
                }
            })
            &&& (v.mode is KvmLive && !v.opened_batch ==> mr.completed_turns == 0 && !mr.retired)
            &&& (v.mode is LocalCooperative ==> mr.completed_turns == 0 && !mr.retired)
            &&& (v.mode is KvmReplay && mr.completed_turns > 0 ==>
                mr.grant_wal_cut == v.replay_cuts[(mr.completed_turns - 1) as int])
        }
    }

    /// Constructs a fresh live or local-cooperative `BoardCore` right after `Open` (`wal_seq == 1`).
    pub fn new(
        attempt: u64,
        mode: BoardMode,
        channels: Vec<ChannelSpec>,
        members: Vec<MemberSpec>,
        agent_max_requests: Vec<u64>,
        allowlist: Vec<(u128, u128)>,
        max_posts_per_member: u64,
        max_calls_per_member: u64,
        max_body_bytes: u64,
    ) -> (res: Option<BoardCore>)
        ensures
            match res {
                Some(b) => {
                    &&& b.wf()
                    &&& b@.attempt == attempt
                    &&& b@.mode == mode
                    &&& !(b@.mode is KvmReplay)
                    &&& b@.wal_seq == 1
                    &&& !b@.closed
                    &&& !b@.opened_batch
                    &&& b@.pubs.len() == 0
                }
                None => true,
            },
    {
        if matches!(mode, BoardMode::KvmReplay) {
            return None;
        }
        let num_members = members.len();
        if num_members == 0 || num_members > MAX_BOARD_MEMBERS {
            return None;
        }
        if channels.len() > MAX_BOARD_CHANNELS
            || max_posts_per_member > MAX_FRESH_POSTS_PER_MEMBER
            || max_calls_per_member > MAX_CALLS_PER_MEMBER
            || max_body_bytes == 0
            || max_body_bytes > MAX_BODY_BYTES
        {
            return None;
        }

        let mut c: usize = 0;
        while c < channels.len()
            invariant
                c <= channels@.len(),
                1 <= num_members <= MAX_BOARD_MEMBERS,
                num_members == members@.len(),
                forall|ci: int| 0 <= ci < c ==> {
                    let ch = #[trigger] channels@[ci];
                    &&& ch.from < members@.len()
                    &&& ch.allow_start + ch.allow_len <= allowlist@.len()
                    &&& forall|m: usize| m < 32 && bit_set(ch.to_mask, m) ==> (m as int) < members@.len()
                    &&& forall|m: usize| m < 32 && bit_set(ch.wake_mask, m) ==> bit_set(ch.to_mask, m)
                },
            decreases channels@.len() - c,
        {
            let ch = channels[c];
            if ch.from >= num_members {
                return None;
            }
            if ch.allow_start > allowlist.len() || ch.allow_len > allowlist.len() - ch.allow_start {
                return None;
            }
            let mut bit: usize = 0;
            while bit < 32
                invariant
                    bit <= 32,
                    num_members == members@.len(),
                    forall|m: usize| m < bit && bit_set(ch.to_mask, m) ==> (m as int) < members@.len(),
                    forall|m: usize| m < bit && bit_set(ch.wake_mask, m) ==> bit_set(ch.to_mask, m),
                decreases 32 - bit,
            {
                if has_bit(ch.to_mask, bit) && bit >= num_members {
                    return None;
                }
                if has_bit(ch.wake_mask, bit) && !has_bit(ch.to_mask, bit) {
                    return None;
                }
                bit += 1;
            }
            c += 1;
        }

        let mut m: usize = 0;
        while m < num_members
            invariant
                m <= num_members,
                num_members == members@.len(),
                !(mode is KvmReplay),
                forall|mi: int| 0 <= mi < m ==> {
                    let ms = #[trigger] members@[mi];
                    &&& ms.max_requests <= MAX_BOARD_REQUESTS_PER_MEMBER
                    &&& ms.agents_len <= MAX_AGENTS_PER_MEMBER
                    &&& ms.agents_start + ms.agents_len <= agent_max_requests@.len()
                    &&& match mode {
                        BoardMode::KvmLive | BoardMode::KvmReplay => {
                            &&& ms.max_requests >= 1
                            &&& ms.agents_len >= 1
                            &&& forall|a: int| 0 <= a < ms.agents_len ==>
                                1 <= (#[trigger] agent_max_requests@[ms.agents_start + a]) <= ms.max_requests
                            &&& exists|a: int| 0 <= a < ms.agents_len
                                && (#[trigger] agent_max_requests@[ms.agents_start + a]) == ms.max_requests
                        }
                        BoardMode::LocalCooperative => true,
                    }
                },
            decreases num_members - m,
        {
            let ms = members[m];
            if ms.max_requests > MAX_BOARD_REQUESTS_PER_MEMBER || ms.agents_len > MAX_AGENTS_PER_MEMBER {
                return None;
            }
            if ms.agents_start > agent_max_requests.len()
                || ms.agents_len > agent_max_requests.len() - ms.agents_start
            {
                return None;
            }
            if matches!(mode, BoardMode::KvmLive) {
                if ms.max_requests == 0 || ms.agents_len == 0 {
                    return None;
                }
                let mut max_seen: u64 = 0;
                let ghost mut max_idx: int = 0;
                let mut a: usize = 0;
                while a < ms.agents_len
                    invariant
                        a <= ms.agents_len,
                        ms.agents_start + ms.agents_len <= agent_max_requests@.len(),
                        ms.agents_start + ms.agents_len <= usize::MAX,
                        a == 0 ==> max_seen == 0,
                        a > 0 ==> 0 <= max_idx < a
                            && agent_max_requests@[ms.agents_start + max_idx] == max_seen,
                        forall|ai: int| 0 <= ai < a ==>
                            1 <= (#[trigger] agent_max_requests@[ms.agents_start + ai]) <= ms.max_requests,
                    decreases ms.agents_len - a,
                {
                    let req = agent_max_requests[ms.agents_start + a];
                    if req == 0 || req > ms.max_requests {
                        return None;
                    }
                    if req > max_seen {
                        max_seen = req;
                        proof {
                            max_idx = a as int;
                        }
                    }
                    a += 1;
                }
                if max_seen != ms.max_requests {
                    return None;
                }
                proof {
                    assert(0 <= max_idx < ms.agents_len);
                    assert(agent_max_requests@[ms.agents_start + max_idx] == ms.max_requests);
                }
            }
            m += 1;
        }

        let mut member_states: Vec<MemberRuntime> = Vec::new();
        let mut k: usize = 0;
        while k < num_members
            invariant
                k <= num_members,
                member_states@.len() == k,
                forall|mi: int| 0 <= mi < k ==> {
                    let mr = #[trigger] member_states@[mi];
                    &&& mr.active_turn == 0
                    &&& mr.grant_wal_cut == 0
                    &&& mr.granted_p == 0
                    &&& mr.finished_p == 0
                    &&& mr.completed_turns == 0
                    &&& mr.issued_mask == 0
                    &&& !mr.retired
                    &&& mr.fresh_posts == 0
                    &&& mr.calls_used == 0
                },
            decreases num_members - k,
        {
            member_states.push(MemberRuntime {
                active_turn: 0,
                grant_wal_cut: 0,
                granted_p: 0,
                finished_p: 0,
                completed_turns: 0,
                issued_mask: 0,
                retired: false,
                fresh_posts: 0,
                calls_used: 0,
            });
            k += 1;
        }

        Some(BoardCore {
            attempt,
            mode,
            channels,
            members,
            agent_max_requests,
            allowlist,
            replay_cuts: Vec::new(),
            max_posts_per_member,
            max_calls_per_member,
            max_body_bytes,
            wal_seq: 1,
            opened_batch: false,
            closed: false,
            had_failure: false,
            member_states,
            pubs: Vec::new(),
        })
    }

    /// Constructs a read-only `KvmReplay` `BoardCore` over a subtractive, ordered snapshot of
    /// publications already addressed to member `0` and nondecreasing `replay_cuts`.
    pub fn new_replay(
        attempt: u64,
        member: MemberSpec,
        agent_max_requests: Vec<u64>,
        replay_cuts: Vec<u64>,
        source_pubs: Vec<Publication>,
        max_calls_per_member: u64,
        max_body_bytes: u64,
    ) -> (res: Option<BoardCore>)
        ensures
            match res {
                Some(b) => {
                    &&& b.wf()
                    &&& b@.attempt == attempt
                    &&& b@.mode is KvmReplay
                    &&& b@.channels.len() == 0
                    &&& b@.pubs == source_pubs@
                    &&& b@.replay_cuts == replay_cuts@
                    &&& !b@.closed
                }
                None => true,
            },
    {
        if member.max_requests == 0
            || member.max_requests > MAX_BOARD_REQUESTS_PER_MEMBER
            || member.agents_len == 0
            || member.agents_len > MAX_AGENTS_PER_MEMBER
            || member.agents_start > agent_max_requests.len()
            || member.agents_len > agent_max_requests.len() - member.agents_start
            || replay_cuts.len() as u64 != member.max_requests
            || max_calls_per_member > MAX_CALLS_PER_MEMBER
            || max_body_bytes == 0
            || max_body_bytes > MAX_BODY_BYTES
        {
            return None;
        }

        let mut max_seen: u64 = 0;
        let ghost mut max_idx: int = 0;
        let mut a: usize = 0;
        while a < member.agents_len
            invariant
                a <= member.agents_len,
                member.agents_start + member.agents_len <= agent_max_requests@.len(),
                member.agents_start + member.agents_len <= usize::MAX,
                a == 0 ==> max_seen == 0,
                a > 0 ==> 0 <= max_idx < a
                    && agent_max_requests@[member.agents_start + max_idx] == max_seen,
                forall|ai: int| 0 <= ai < a ==>
                    1 <= (#[trigger] agent_max_requests@[member.agents_start + ai]) <= member.max_requests,
            decreases member.agents_len - a,
        {
            let req = agent_max_requests[member.agents_start + a];
            if req == 0 || req > member.max_requests {
                return None;
            }
            if req > max_seen {
                max_seen = req;
                proof {
                    max_idx = a as int;
                }
            }
            a += 1;
        }
        if max_seen != member.max_requests {
            return None;
        }
        proof {
            assert(0 <= max_idx < member.agents_len);
            assert(agent_max_requests@[member.agents_start + max_idx] == member.max_requests);
        }

        let mut ci: usize = 0;
        while ci < replay_cuts.len()
            invariant
                ci <= replay_cuts@.len(),
                forall|i: int, j: int|
                    0 <= i < j < ci ==> (#[trigger] replay_cuts@[i]) <= (#[trigger] replay_cuts@[j]),
            decreases replay_cuts@.len() - ci,
        {
            if ci > 0 && replay_cuts[ci - 1] > replay_cuts[ci] {
                return None;
            }
            ci += 1;
        }

        let mut pi: usize = 0;
        while pi < source_pubs.len()
            invariant
                pi <= source_pubs@.len(),
                forall|i: int| 0 <= i < pi ==>
                    bit_set((#[trigger] source_pubs@[i]).to_mask, 0)
                        && source_pubs@[i].wake_mask == 0
                        && 1 <= source_pubs@[i].body_bytes <= max_body_bytes,
                forall|i: int, j: int|
                    0 <= i < j < pi ==> (#[trigger] source_pubs@[i]).wal_pos < (#[trigger] source_pubs@[j]).wal_pos,
            decreases source_pubs@.len() - pi,
        {
            if pi > 0 && source_pubs[pi - 1].wal_pos >= source_pubs[pi].wal_pos {
                return None;
            }
            if !has_bit(source_pubs[pi].to_mask, 0)
                || source_pubs[pi].wake_mask != 0
                || source_pubs[pi].body_bytes == 0
                || source_pubs[pi].body_bytes > max_body_bytes
            {
                return None;
            }
            pi += 1;
        }

        let mut members = Vec::new();
        members.push(member);
        let mut member_states = Vec::new();
        member_states.push(MemberRuntime {
            active_turn: 0,
            grant_wal_cut: 0,
            granted_p: 0,
            finished_p: 0,
            completed_turns: 0,
            issued_mask: 0,
            retired: false,
            fresh_posts: 0,
            calls_used: 0,
        });

        Some(BoardCore {
            attempt,
            mode: BoardMode::KvmReplay,
            channels: Vec::new(),
            members,
            agent_max_requests,
            allowlist: Vec::new(),
            replay_cuts,
            max_posts_per_member: 0,
            max_calls_per_member,
            max_body_bytes,
            wal_seq: 1,
            opened_batch: true,
            closed: false,
            had_failure: false,
            member_states,
            pubs: source_pubs,
        })
    }

    // ------------------------------------------------------------------------
    // Read-only queries
    // ------------------------------------------------------------------------

    pub fn attempt(&self) -> (a: u64)
        ensures
            a == self@.attempt,
    {
        self.attempt
    }

    pub fn mode(&self) -> (m: BoardMode)
        ensures
            m == self@.mode,
    {
        self.mode
    }

    pub fn num_members(&self) -> (n: usize)
        ensures
            n == self@.members.len(),
    {
        self.members.len()
    }

    pub fn num_channels(&self) -> (n: usize)
        ensures
            n == self@.channels.len(),
    {
        self.channels.len()
    }

    pub fn wal_seq(&self) -> (s: u64)
        ensures
            s == self@.wal_seq,
    {
        self.wal_seq
    }

    pub fn opened_batch(&self) -> (b: bool)
        ensures
            b == self@.opened_batch,
    {
        self.opened_batch
    }

    pub fn is_closed(&self) -> (b: bool)
        ensures
            b == self@.closed,
    {
        self.closed
    }

    pub fn had_failure(&self) -> (b: bool)
        ensures
            b == self@.had_failure,
    {
        self.had_failure
    }

    pub fn max_posts_per_member(&self) -> (n: u64)
        ensures
            n == self@.max_posts_per_member,
    {
        self.max_posts_per_member
    }

    pub fn max_calls_per_member(&self) -> (n: u64)
        ensures
            n == self@.max_calls_per_member,
    {
        self.max_calls_per_member
    }

    pub fn max_body_bytes(&self) -> (n: u64)
        ensures
            n == self@.max_body_bytes,
    {
        self.max_body_bytes
    }

    pub fn member_state(&self, m: usize) -> (s: MemberRuntime)
        requires
            self.wf(),
            m < self@.members.len(),
        ensures
            s == self@.member_states[m as int],
    {
        self.member_states[m]
    }

    pub fn member_spec(&self, m: usize) -> (s: MemberSpec)
        requires
            m < self@.members.len(),
        ensures
            s == self@.members[m as int],
    {
        self.members[m]
    }

    pub fn channel_spec(&self, c: usize) -> (s: ChannelSpec)
        requires
            c < self@.channels.len(),
        ensures
            s == self@.channels[c as int],
    {
        self.channels[c]
    }

    pub fn pub_len(&self) -> (n: usize)
        ensures
            n == self@.pubs.len(),
    {
        self.pubs.len()
    }

    pub fn get_pub(&self, idx: usize) -> (p: Publication)
        requires
            idx < self@.pubs.len(),
        ensures
            p == self@.pubs[idx as int],
    {
        self.pubs[idx]
    }

    pub fn visible_count(&self, member: usize, cut: u64) -> (cnt: u64)
        requires
            self.wf(),
            member < self@.members.len(),
        ensures
            cnt as nat == visible_seq(self@.pubs, member, cut).len(),
    {
        let mut i: usize = 0;
        let mut cnt: u64 = 0;
        while i < self.pubs.len()
            invariant
                i <= self@.pubs.len(),
                cnt as nat == visible_seq_prefix(self@.pubs, member, cut, i as int).len(),
                cnt as nat <= i as nat,
            decreases self@.pubs.len() - i,
        {
            let p = self.pubs[i];
            if has_bit(p.to_mask, member) && p.wal_pos <= cut {
                cnt += 1;
            }
            i += 1;
        }
        cnt
    }

    pub fn has_wake_after(&self, member: usize, after_local: u64, cut: u64) -> (found: bool)
        requires
            self.wf(),
            member < self@.members.len(),
        ensures
            found == wake_eligible_in_slice(
                visible_seq(self@.pubs, member, cut),
                member,
                after_local as nat,
                visible_seq(self@.pubs, member, cut).len(),
            ),
    {
        let mut i: usize = 0;
        let mut local_seen: u64 = 0;
        let mut found = false;
        while i < self.pubs.len()
            invariant
                i <= self@.pubs.len(),
                local_seen as nat == visible_seq_prefix(self@.pubs, member, cut, i as int).len(),
                local_seen as nat <= i as nat,
                found == wake_eligible_in_slice(
                    visible_seq_prefix(self@.pubs, member, cut, i as int),
                    member,
                    after_local as nat,
                    visible_seq_prefix(self@.pubs, member, cut, i as int).len(),
                ),
            decreases self@.pubs.len() - i,
        {
            let p = self.pubs[i];
            let ghost prev_vis = visible_seq_prefix(self@.pubs, member, cut, i as int);
            if has_bit(p.to_mask, member) && p.wal_pos <= cut {
                let idx_now = local_seen;
                local_seen += 1;
                if idx_now >= after_local && has_bit(p.wake_mask, member) {
                    found = true;
                }
                proof {
                    let next_vis = prev_vis.push(p);
                    assert(visible_seq_prefix(self@.pubs, member, cut, i as int + 1) == next_vis);
                    if found {
                        if idx_now >= after_local && bit_set(p.wake_mask, member) {
                            assert(next_vis[idx_now as int] == p);
                            assert(after_local as nat <= idx_now as nat && idx_now < next_vis.len());
                        } else {
                            let w = choose|k: int|
                                after_local as nat <= k < prev_vis.len()
                                    && bit_set((#[trigger] prev_vis[k]).wake_mask, member);
                            assert(next_vis[w] == prev_vis[w]);
                        }
                    } else {
                        assert forall|k: int|
                            after_local as nat <= k < next_vis.len()
                        implies !bit_set((#[trigger] next_vis[k]).wake_mask, member)
                        by {
                            if k < prev_vis.len() {
                                assert(next_vis[k] == prev_vis[k]);
                            } else {
                                assert(next_vis[k] == p);
                                assert(k == idx_now as int);
                            }
                        }
                    }
                }
            }
            i += 1;
        }
        found
    }

    pub fn is_member_ready(&self, m: usize) -> (ready: bool)
        requires
            self.wf(),
        ensures
            ready == self.member_ready_spec(m as int),
    {
        if self.closed || m >= self.members.len() {
            return false;
        }
        let mr = self.member_states[m];
        let ms = self.members[m];
        if mr.retired || mr.active_turn != 0 || mr.completed_turns >= ms.max_requests {
            return false;
        }
        match self.mode {
            BoardMode::KvmLive => {
                if !self.opened_batch {
                    return false;
                }
                self.has_wake_after(m, mr.finished_p, u64::MAX)
            }
            BoardMode::KvmReplay => true,
            BoardMode::LocalCooperative => false,
        }
    }

    pub fn any_active(&self) -> (b: bool)
        requires
            self.wf(),
        ensures
            b <==> exists|m: int|
                0 <= m < self@.members.len() && (#[trigger] self@.member_states[m]).active_turn > 0,
    {
        let mut m: usize = 0;
        while m < self.members.len()
            invariant
                m <= self@.members.len(),
                self@.member_states.len() == self@.members.len(),
                forall|j: int| 0 <= j < m ==> (#[trigger] self@.member_states[j]).active_turn == 0,
            decreases self@.members.len() - m,
        {
            if self.member_states[m].active_turn > 0 {
                return true;
            }
            m += 1;
        }
        false
    }

    pub fn any_ready(&self) -> (b: bool)
        requires
            self.wf(),
        ensures
            b <==> exists|m: int| 0 <= m < self@.members.len() && self.member_ready_spec(m),
    {
        let mut m: usize = 0;
        while m < self.members.len()
            invariant
                self.wf(),
                m <= self@.members.len(),
                forall|j: int| 0 <= j < m ==> !self.member_ready_spec(j),
            decreases self@.members.len() - m,
        {
            if self.is_member_ready(m) {
                return true;
            }
            m += 1;
        }
        false
    }

    fn expected_agents_mask(&self, m: usize, turn: u64) -> (mask: u32)
        requires
            self.wf(),
            m < self@.members.len(),
            turn > 0,
        ensures
            forall|a: usize| a < self@.members[m as int].agents_len ==>
                #[trigger] bit_set(mask, a) == agent_expected_at(self@.agent_max_requests, self@.members[m as int], a, turn),
    {
        let ms = self.members[m];
        let _am_len = self.agent_max_requests.len();
        let mut mask: u32 = 0;
        let mut a: usize = 0;
        proof {
            assert forall|j: usize| j < ms.agents_len implies !bit_set(mask, j) by {
                lemma_zero_mask_empty(j as u32);
            }
        }
        while a < ms.agents_len
            invariant
                a <= ms.agents_len,
                m < self@.members.len(),
                turn > 0,
                ms == self@.members[m as int],
                ms.agents_len <= MAX_AGENTS_PER_MEMBER,
                ms.agents_start + ms.agents_len <= self@.agent_max_requests.len(),
                ms.agents_start + ms.agents_len <= usize::MAX,
                forall|j: usize| j < a ==>
                    #[trigger] bit_set(mask, j) == agent_expected_at(self@.agent_max_requests, ms, j, turn),
                forall|j: usize| a <= j < ms.agents_len ==> !#[trigger] bit_set(mask, j),
            decreases ms.agents_len - a,
        {
            if self.agent_max_requests[ms.agents_start + a] >= turn {
                mask = set_bit(mask, a);
            }
            a += 1;
        }
        mask
    }

    fn all_expected_agents_issued(&self, m: usize, turn: u64, issued_mask: u32) -> (ok: bool)
        requires
            self.wf(),
            m < self@.members.len(),
            turn > 0,
        ensures
            ok <==> forall|a: usize|
                a < self@.members[m as int].agents_len
                    && #[trigger] agent_expected_at(self@.agent_max_requests, self@.members[m as int], a, turn)
                    ==> bit_set(issued_mask, a),
    {
        let ms = self.members[m];
        let _am_len = self.agent_max_requests.len();
        let mut a: usize = 0;
        while a < ms.agents_len
            invariant
                a <= ms.agents_len,
                m < self@.members.len(),
                turn > 0,
                ms == self@.members[m as int],
                ms.agents_len <= MAX_AGENTS_PER_MEMBER,
                ms.agents_start + ms.agents_len <= self@.agent_max_requests.len(),
                ms.agents_start + ms.agents_len <= usize::MAX,
                forall|j: usize|
                    j < a && #[trigger] agent_expected_at(self@.agent_max_requests, ms, j, turn)
                        ==> bit_set(issued_mask, j),
            decreases ms.agents_len - a,
        {
            if self.agent_max_requests[ms.agents_start + a] >= turn && !has_bit(issued_mask, a) {
                proof {
                    assert(agent_expected_at(self@.agent_max_requests, ms, a, turn));
                }
                return false;
            }
            a += 1;
        }
        true
    }

    fn find_pub_by_key(&self, member: usize, key: u64) -> (r: Option<usize>)
        ensures
            match r {
                Some(i) => i < self@.pubs.len()
                    && self@.pubs[i as int].from == member
                    && self@.pubs[i as int].key == key,
                None => forall|j: int|
                    0 <= j < self@.pubs.len() ==> !(#[trigger] self@.pubs[j].from == member
                        && self@.pubs[j].key == key),
            },
    {
        let mut i: usize = 0;
        while i < self.pubs.len()
            invariant
                i <= self@.pubs.len(),
                forall|j: int|
                    0 <= j < i ==> !(#[trigger] self@.pubs[j].from == member
                        && self@.pubs[j].key == key),
            decreases self@.pubs.len() - i,
        {
            if self.pubs[i].from == member && self.pubs[i].key == key {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn allowlist_contains(&self, ch: ChannelSpec, body_hash: (u128, u128)) -> (ok: bool)
        requires
            ch.allow_start + ch.allow_len <= self@.allowlist.len(),
        ensures
            ok <==> (!ch.has_allowlist || exists|k: int|
                0 <= k < ch.allow_len
                    && (#[trigger] self@.allowlist[ch.allow_start + k]) == body_hash),
    {
        if !ch.has_allowlist {
            return true;
        }
        let _al_len = self.allowlist.len();
        let mut k: usize = 0;
        while k < ch.allow_len
            invariant
                k <= ch.allow_len,
                ch.allow_start + ch.allow_len <= self@.allowlist.len(),
                ch.allow_start + ch.allow_len <= usize::MAX,
                forall|j: int| 0 <= j < k ==> (#[trigger] self@.allowlist[ch.allow_start + j]) != body_hash,
            decreases ch.allow_len - k,
        {
            let h = self.allowlist[ch.allow_start + k];
            if h.0 == body_hash.0 && h.1 == body_hash.1 {
                proof {
                    assert(self@.allowlist[ch.allow_start + k as int] == body_hash);
                }
                return true;
            }
            k += 1;
        }
        false
    }

    /// Checks whether a `Call` frame from `(attempt, member)` may be admitted to the WAL.
    pub open spec fn can_admit_call_spec(self, attempt: u64, member: usize) -> bool {
        attempt == self@.attempt
            && !self@.closed
            && member < self@.members.len()
            && !self@.member_states[member as int].retired
            && self@.member_states[member as int].calls_used < self@.max_calls_per_member
            && self@.wal_seq < u64::MAX
    }

    pub fn can_admit_call(&self, attempt: u64, member: usize) -> (ok: bool)
        requires
            self.wf(),
        ensures
            ok == self.can_admit_call_spec(attempt, member),
    {
        attempt == self.attempt
            && !self.closed
            && member < self.members.len()
            && !self.member_states[member].retired
            && self.member_states[member].calls_used < self.max_calls_per_member
            && self.wal_seq < u64::MAX
    }

    /// Helper: finds the `pub_index` of the 1-based `local_index`-th visible publication at `cut`.
    fn find_visible_nth(&self, member: usize, cut: u64, local_index: u64) -> (r: Option<usize>)
        requires
            self.wf(),
            member < self@.members.len(),
            1 <= local_index,
            (local_index as nat) <= visible_seq(self@.pubs, member, cut).len(),
        ensures
            match r {
                Some(idx) => idx < self@.pubs.len()
                    && self@.pubs[idx as int] == visible_seq(self@.pubs, member, cut)[(local_index - 1) as int]
                    && pub_visible_at(self@.pubs[idx as int], member, cut),
                None => false,
            },
    {
        let mut i: usize = 0;
        let mut seen: u64 = 0;
        while i < self.pubs.len()
            invariant
                i <= self@.pubs.len(),
                seen as nat == visible_seq_prefix(self@.pubs, member, cut, i as int).len(),
                seen as nat <= i as nat,
                seen < local_index,
                (local_index as nat) <= visible_seq(self@.pubs, member, cut).len(),
            decreases self@.pubs.len() - i,
        {
            let p = self.pubs[i];
            if has_bit(p.to_mask, member) && p.wal_pos <= cut {
                let ghost prev_vis = visible_seq_prefix(self@.pubs, member, cut, i as int);
                seen += 1;
                if seen == local_index {
                    proof {
                        let next_vis = prev_vis.push(p);
                        assert(visible_seq_prefix(self@.pubs, member, cut, i as int + 1) == next_vis);
                        assert(next_vis[(local_index - 1) as int] == p);
                        // Show next_vis is a prefix of visible_seq(self@.pubs, member, cut)
                        lemma_visible_prefix_stable(self@.pubs, member, cut, i as int + 1, self@.pubs.len() as int);
                        assert(visible_seq(self@.pubs, member, cut)[(local_index - 1) as int] == p);
                    }
                    return Some(i);
                }
            }
            i += 1;
        }
        None
    }

    pub fn member_has_writable_channel(&self, member: usize) -> (has: bool)
        ensures
            has == spec_member_has_writable_channel(self@, member),
    {
        let mut c: usize = 0;
        while c < self.channels.len()
            invariant
                c <= self@.channels.len(),
                forall|ci: int| 0 <= ci < c ==> (#[trigger] self@.channels[ci]).from != member,
            decreases self@.channels.len() - c,
        {
            if self.channels[c].from == member {
                return true;
            }
            c += 1;
        }
        false
    }

    pub fn is_read_reserved_for_posts(&self, member: usize) -> (reserved: bool)
        requires
            self.wf(),
            member < self@.members.len(),
        ensures
            reserved == spec_read_reserved_for_posts(self@, member),
    {
        proof {
            let _ = self@.members[member as int];
        }
        let mr = self.member_states[member];
        let calls_left = self.max_calls_per_member - mr.calls_used;
        let reserve = match self.mode {
            BoardMode::KvmReplay => 0,
            BoardMode::KvmLive | BoardMode::LocalCooperative => {
                if self.max_calls_per_member != u64::MAX && self.member_has_writable_channel(member) {
                    self.max_posts_per_member - mr.fresh_posts
                } else {
                    0
                }
            }
        };
        calls_left <= reserve
    }

    pub open spec fn can_admit_read_or_get_spec(self, attempt: u64, member: usize) -> bool {
        self.can_admit_call_spec(attempt, member)
            && !spec_read_reserved_for_posts(self@, member)
    }

    pub fn can_admit_read_or_get(&self, attempt: u64, member: usize) -> (ok: bool)
        requires
            self.wf(),
        ensures
            ok == self.can_admit_read_or_get_spec(attempt, member),
    {
        self.can_admit_call(attempt, member) && !self.is_read_reserved_for_posts(member)
    }

    /// Pure read-only projection on a closed `LocalCooperative` board (no WAL append, no credit debit).
    pub fn read_closed_local(&self, member: usize, after: u64) -> (res: ReadResult)
        requires
            self.wf(),
            self@.mode is LocalCooperative,
            self@.closed,
            member < self@.members.len(),
        ensures
            match res {
                ReadResult::Ok { turn, visible_total, entries } => {
                    let vis = visible_seq(self@.pubs, member, u64::MAX);
                    &&& turn == 0
                    &&& (visible_total as nat) == vis.len()
                    &&& after <= visible_total
                    &&& entries@.len() == (visible_total - after) as nat
                    &&& forall|k: int| 0 <= k < entries@.len() ==> {
                        let e = #[trigger] entries@[k];
                        &&& e.local_index == after + 1 + (k as u64)
                        &&& (e.local_index as nat) <= vis.len()
                        &&& e.from == vis[(e.local_index - 1) as int].from
                        &&& e.channel == vis[(e.local_index - 1) as int].channel
                        &&& e.body_bytes == vis[(e.local_index - 1) as int].body_bytes
                        &&& e.body_hash == vis[(e.local_index - 1) as int].body_hash
                    }
                }
                ReadResult::Err(BoardError::Invalid) => {
                    (after as nat) > visible_seq(self@.pubs, member, u64::MAX).len()
                }
                _ => false,
            },
    {
        let total = self.visible_count(member, u64::MAX);
        if after > total {
            ReadResult::Err(BoardError::Invalid)
        } else {
            let (visible_total, entries) = self.collect_visible_entries(member, u64::MAX, after);
            ReadResult::Ok {
                turn: 0,
                visible_total,
                entries,
            }
        }
    }

    /// Pure read-only fetch on a closed `LocalCooperative` board (no WAL append, no credit debit).
    pub fn get_closed_local(&self, member: usize, local_index: u64) -> (res: GetResult)
        requires
            self.wf(),
            self@.mode is LocalCooperative,
            self@.closed,
            member < self@.members.len(),
        ensures
            match res {
                GetResult::Found { pub_index, entry } => {
                    let vis = visible_seq(self@.pubs, member, u64::MAX);
                    &&& 1 <= local_index
                    &&& (local_index as nat) <= vis.len()
                    &&& pub_index < self@.pubs.len()
                    &&& entry == self@.pubs[pub_index as int]
                    &&& entry == vis[(local_index - 1) as int]
                    &&& pub_visible_at(entry, member, u64::MAX)
                }
                GetResult::Err(BoardError::Invalid) => {
                    local_index == 0 || (local_index as nat) > visible_seq(self@.pubs, member, u64::MAX).len()
                }
                _ => false,
            },
    {
        let total = self.visible_count(member, u64::MAX);
        if local_index == 0 || local_index > total {
            GetResult::Err(BoardError::Invalid)
        } else {
            match self.find_visible_nth(member, u64::MAX, local_index) {
                Some(pub_index) => GetResult::Found {
                    pub_index,
                    entry: self.pubs[pub_index],
                },
                None => GetResult::Err(BoardError::Invalid),
            }
        }
    }

    /// Helper: collects dense 1-based entries `(after + 1)..=visible_count(member, cut)`.
    fn collect_visible_entries(&self, member: usize, cut: u64, after: u64) -> (res: (u64, Vec<VisibleEntry>))
        requires
            self.wf(),
            member < self@.members.len(),
        ensures
            res.0 as nat == visible_seq(self@.pubs, member, cut).len(),
            forall|k: int| 0 <= k < res.1@.len() ==> {
                let e = #[trigger] res.1@[k];
                let vis = visible_seq(self@.pubs, member, cut);
                &&& e.local_index == after + 1 + (k as u64)
                &&& (e.local_index as nat) <= vis.len()
                &&& e.from == vis[(e.local_index - 1) as int].from
                &&& e.channel == vis[(e.local_index - 1) as int].channel
                &&& e.body_bytes == vis[(e.local_index - 1) as int].body_bytes
                &&& e.body_hash == vis[(e.local_index - 1) as int].body_hash
            },
            res.1@.len() == (if (after as nat) < visible_seq(self@.pubs, member, cut).len() {
                (visible_seq(self@.pubs, member, cut).len() - (after as nat)) as nat
            } else {
                0nat
            }),
    {
        let mut i: usize = 0;
        let mut seen: u64 = 0;
        let mut out: Vec<VisibleEntry> = Vec::new();
        while i < self.pubs.len()
            invariant
                i <= self@.pubs.len(),
                seen as nat == visible_seq_prefix(self@.pubs, member, cut, i as int).len(),
                seen as nat <= i as nat,
                out@.len() == (if (after as nat) < (seen as nat) { ((seen as nat) - (after as nat)) as nat } else { 0nat }),
                forall|k: int| 0 <= k < out@.len() ==> {
                    let e = #[trigger] out@[k];
                    let vis = visible_seq_prefix(self@.pubs, member, cut, i as int);
                    &&& e.local_index == after + 1 + (k as u64)
                    &&& (e.local_index as nat) <= vis.len()
                    &&& e.from == vis[(e.local_index - 1) as int].from
                    &&& e.channel == vis[(e.local_index - 1) as int].channel
                    &&& e.body_bytes == vis[(e.local_index - 1) as int].body_bytes
                    &&& e.body_hash == vis[(e.local_index - 1) as int].body_hash
                },
            decreases self@.pubs.len() - i,
        {
            let p = self.pubs[i];
            let ghost prev_vis = visible_seq_prefix(self@.pubs, member, cut, i as int);
            if has_bit(p.to_mask, member) && p.wal_pos <= cut {
                seen += 1;
                if seen > after {
                    out.push(VisibleEntry {
                        local_index: seen,
                        from: p.from,
                        channel: p.channel,
                        body_bytes: p.body_bytes,
                        body_hash: p.body_hash,
                    });
                }
                proof {
                    let next_vis = prev_vis.push(p);
                    assert(visible_seq_prefix(self@.pubs, member, cut, i as int + 1) == next_vis);
                    assert forall|k: int| 0 <= k < out@.len() implies {
                        let e = #[trigger] out@[k];
                        &&& e.local_index == after + 1 + (k as u64)
                        &&& (e.local_index as nat) <= next_vis.len()
                        &&& e.from == next_vis[(e.local_index - 1) as int].from
                        &&& e.channel == next_vis[(e.local_index - 1) as int].channel
                        &&& e.body_bytes == next_vis[(e.local_index - 1) as int].body_bytes
                        &&& e.body_hash == next_vis[(e.local_index - 1) as int].body_hash
                    } by {
                        let e = out@[k];
                        if e.local_index < seen {
                            assert(next_vis[(e.local_index - 1) as int] == prev_vis[(e.local_index - 1) as int]);
                        } else {
                            assert(next_vis[(e.local_index - 1) as int] == p);
                        }
                    }
                }
            }
            i += 1;
        }
        (seen, out)
    }

    // ------------------------------------------------------------------------
    // Lifecycle transitions (each burns >= 1 distinct ticket on success)
    // ------------------------------------------------------------------------

    /// Opening batch grant in `KvmLive`: grants every member turn 1 at the same empty cut
    /// before any member is issued.
    pub fn grant_opening_batch(&mut self, attempt: u64) -> (ok: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_board_history(old(self)@, final(self)@),
            ok <==> (attempt == old(self)@.attempt
                && old(self)@.mode is KvmLive
                && !old(self)@.closed
                && !old(self)@.opened_batch
                && old(self)@.wal_seq < u64::MAX),
            !ok ==> final(self)@ == old(self)@,
            ok ==> {
                &&& final(self)@.opened_batch
                &&& final(self)@.wal_seq == old(self)@.wal_seq + 1
                &&& total_tickets_of(final(self)@) < total_tickets_of(old(self)@)
                &&& forall|m: int| 0 <= m < final(self)@.members.len() ==> {
                    let mr = #[trigger] final(self)@.member_states[m];
                    &&& mr.active_turn == 1
                    &&& mr.completed_turns == 1
                    &&& mr.grant_wal_cut == old(self)@.wal_seq - 1
                    &&& mr.granted_p == 0
                    &&& mr.finished_p == 0
                    &&& mr.issued_mask == 0
                }
            },
    {
        if attempt != self.attempt
            || !matches!(self.mode, BoardMode::KvmLive)
            || self.closed
            || self.opened_batch
            || self.wal_seq == u64::MAX
        {
            return false;
        }
        let ghost old_view = self@;
        let cut = self.wal_seq - 1;
        let n = self.members.len();
        let mut m: usize = 0;
        while m < n
            invariant
                old(self).wf(),
                old_view == old(self)@,
                old_view.member_states.len() == n,
                m <= n,
                n == self@.members.len(),
                self@.member_states.len() == n,
                self@.attempt == old_view.attempt,
                self@.mode == old_view.mode,
                self@.mode is KvmLive,
                self@.channels == old_view.channels,
                self@.members == old_view.members,
                self@.agent_max_requests == old_view.agent_max_requests,
                self@.allowlist == old_view.allowlist,
                self@.replay_cuts == old_view.replay_cuts,
                self@.max_posts_per_member == old_view.max_posts_per_member,
                self@.max_calls_per_member == old_view.max_calls_per_member,
                self@.max_body_bytes == old_view.max_body_bytes,
                self@.wal_seq == old_view.wal_seq,
                !self@.closed,
                !self@.opened_batch,
                self@.had_failure == old_view.had_failure,
                self@.pubs == old_view.pubs,
                self@.pubs.len() == 0,
                cut == old_view.wal_seq - 1,
                forall|mi: int| 0 <= mi < m ==> {
                    let mr = #[trigger] self@.member_states[mi];
                    &&& mr.active_turn == 1
                    &&& mr.completed_turns == 1
                    &&& mr.grant_wal_cut == cut
                    &&& mr.granted_p == 0
                    &&& mr.finished_p == 0
                    &&& mr.issued_mask == 0
                    &&& !mr.retired
                    &&& mr.fresh_posts == old_view.member_states[mi].fresh_posts
                    &&& mr.calls_used == old_view.member_states[mi].calls_used
                },
                forall|mi: int| m <= mi < n ==> #[trigger] self@.member_states[mi] == old_view.member_states[mi],
                sum_member_tickets_prefix(
                    self@.mode,
                    false,
                    self@.members,
                    self@.member_states,
                    self@.agent_max_requests,
                    self@.max_calls_per_member,
                    n as int,
                ) + (m as nat) == sum_member_tickets_prefix(
                    old_view.mode,
                    false,
                    old_view.members,
                    old_view.member_states,
                    old_view.agent_max_requests,
                    old_view.max_calls_per_member,
                    n as int,
                ),
            decreases n - m,
        {
            let cur = self.member_states[m];
            let next = MemberRuntime {
                active_turn: 1,
                grant_wal_cut: cut,
                granted_p: 0,
                finished_p: 0,
                completed_turns: 1,
                issued_mask: 0,
                retired: false,
                fresh_posts: cur.fresh_posts,
                calls_used: cur.calls_used,
            };
            proof {
                let ms = old_view.members[m as int];
                assert(!cur.retired);
                assert(cur.completed_turns == 0);
                assert(cur.active_turn == 0);
                assert(ms.max_requests >= 1);
                lemma_sum_member_tickets_update(
                    self@.mode,
                    false,
                    self@.members,
                    self@.member_states,
                    self@.agent_max_requests,
                    self@.max_calls_per_member,
                    m as int,
                    next,
                    n as int,
                );
                assert(remaining_future_issues_prefix(
                    self@.agent_max_requests,
                    ms,
                    1u64,
                    ms.max_requests as nat,
                ) == count_agents_at_turn(self@.agent_max_requests, ms, 1u64)
                    + remaining_future_issues_prefix(
                        self@.agent_max_requests,
                        ms,
                        2u64,
                        (ms.max_requests - 1) as nat,
                    ));
                assert(member_tickets(self@.mode, false, ms, next, self@.agent_max_requests, self@.max_calls_per_member) + 1
                    == member_tickets(self@.mode, false, ms, cur, self@.agent_max_requests, self@.max_calls_per_member));
            }
            self.member_states.set(m, next);
            m += 1;
        }
        self.opened_batch = true;
        self.wal_seq = self.wal_seq + 1;
        proof {
            assert(n >= 1);
            assert forall|mi: int| 0 <= mi < self@.members.len() implies {
                let mr = #[trigger] self@.member_states[mi];
                let old_mr = old_view.member_states[mi];
                &&& !old_mr.retired
                &&& old_mr.completed_turns == 0
                &&& old_mr.finished_p == 0
                &&& (mr.granted_p as nat) == visible_seq(self@.pubs, mi as usize, mr.grant_wal_cut).len()
                &&& (mr.granted_p as nat) <= visible_seq(self@.pubs, mi as usize, u64::MAX).len()
            } by {
                let _ = old_view.members[mi];
                assert(visible_seq(self@.pubs, mi as usize, cut) == Seq::<Publication>::empty());
                assert(visible_seq(self@.pubs, mi as usize, u64::MAX) == Seq::<Publication>::empty());
            }
        }
        true
    }

    /// Grants a ready member its next turn at the current WAL head (`KvmLive`) or next
    /// configured replay cut (`KvmReplay`).
    pub fn grant_member(&mut self, attempt: u64, member: usize) -> (turn: Option<u64>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_board_history(old(self)@, final(self)@),
            (turn is Some) <==> (attempt == old(self)@.attempt
                && old(self).member_ready_spec(member as int)
                && old(self)@.wal_seq < u64::MAX),
            (turn is None) ==> final(self)@ == old(self)@,
            match turn {
                Some(t) => {
                    let old_mr = old(self)@.member_states[member as int];
                    let new_mr = final(self)@.member_states[member as int];
                    let expected_cut = match old(self)@.mode {
                        BoardMode::KvmLive => (old(self)@.wal_seq - 1) as u64,
                        BoardMode::KvmReplay => old(self)@.replay_cuts[(t - 1) as int],
                        BoardMode::LocalCooperative => 0u64,
                    };
                    &&& t == old_mr.completed_turns + 1
                    &&& new_mr.active_turn == t
                    &&& new_mr.completed_turns == t
                    &&& new_mr.grant_wal_cut == expected_cut
                    &&& (new_mr.granted_p as nat) == visible_seq(old(self)@.pubs, member, expected_cut).len()
                    &&& new_mr.finished_p == old_mr.finished_p
                    &&& new_mr.finished_p <= new_mr.granted_p
                    &&& new_mr.issued_mask == 0
                    &&& !new_mr.retired
                    &&& new_mr.fresh_posts == old_mr.fresh_posts
                    &&& new_mr.calls_used == old_mr.calls_used
                    &&& final(self)@.pubs == old(self)@.pubs
                    &&& forall|m: int| 0 <= m < old(self)@.members.len() && m != member as int ==>
                        (#[trigger] final(self)@.member_states[m]) == old(self)@.member_states[m]
                    &&& final(self)@.wal_seq == old(self)@.wal_seq + 1
                    &&& total_tickets_of(final(self)@) < total_tickets_of(old(self)@)
                }
                None => true,
            },
    {
        if attempt != self.attempt || !self.is_member_ready(member) || self.wal_seq == u64::MAX {
            return None;
        }
        let ghost old_view = self@;
        let cur = self.member_states[member];
        let next_turn = cur.completed_turns + 1;
        let cut = match self.mode {
            BoardMode::KvmLive => self.wal_seq - 1,
            BoardMode::KvmReplay => self.replay_cuts[(next_turn - 1) as usize],
            BoardMode::LocalCooperative => return None,
        };
        let granted_p = self.visible_count(member, cut);
        let next_state = MemberRuntime {
            active_turn: next_turn,
            grant_wal_cut: cut,
            granted_p,
            finished_p: cur.finished_p,
            completed_turns: next_turn,
            issued_mask: 0,
            retired: false,
            fresh_posts: cur.fresh_posts,
            calls_used: cur.calls_used,
        };
        proof {
            let ms = self@.members[member as int];
            if cur.completed_turns > 0 {
                assert(cur.grant_wal_cut <= cut);
                lemma_visible_mono_prefix(
                    self@.pubs,
                    member,
                    cur.grant_wal_cut,
                    cut,
                    self@.pubs.len() as int,
                );
                assert(cur.finished_p <= granted_p);
            }
            lemma_visible_mono_prefix(self@.pubs, member, cut, u64::MAX, self@.pubs.len() as int);
            assert((granted_p as nat) <= visible_seq(self@.pubs, member, u64::MAX).len());
            lemma_sum_member_tickets_update(
                self@.mode,
                false,
                self@.members,
                self@.member_states,
                self@.agent_max_requests,
                self@.max_calls_per_member,
                member as int,
                next_state,
                self@.members.len() as int,
            );
            let rem = (ms.max_requests - cur.completed_turns) as nat;
            assert(rem >= 1);
            assert(remaining_future_issues_prefix(
                self@.agent_max_requests,
                ms,
                (cur.completed_turns + 1) as u64,
                rem,
            ) == count_agents_at_turn(self@.agent_max_requests, ms, next_turn)
                + remaining_future_issues_prefix(
                    self@.agent_max_requests,
                    ms,
                    (next_turn + 1) as u64,
                    (rem - 1) as nat,
                ));
            assert(member_tickets(self@.mode, false, ms, next_state, self@.agent_max_requests, self@.max_calls_per_member) + 1
                == member_tickets(self@.mode, false, ms, cur, self@.agent_max_requests, self@.max_calls_per_member));
        }
        self.member_states.set(member, next_state);
        self.wal_seq = self.wal_seq + 1;
        proof {
            assert forall|m: int| 0 <= m < self@.members.len() implies {
                let mr = #[trigger] self@.member_states[m];
                (mr.active_turn > 0 && self@.mode is KvmLive ==> mr.grant_wal_cut < self@.wal_seq)
            } by {
                let _ = old_view.members[m];
                if m != member as int {
                    assert(self@.member_states[m] == old_view.member_states[m]);
                }
            }
        }
        Some(next_turn)
    }

    /// Irrevocably spends one local agent launch slot `(member, turn, agent)` inside an active grant.
    pub fn issue(&mut self, attempt: u64, member: usize, turn: u64, agent: usize) -> (ok: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_board_history(old(self)@, final(self)@),
            ok <==> (attempt == old(self)@.attempt
                && !old(self)@.closed
                && !(old(self)@.mode is LocalCooperative)
                && member < old(self)@.members.len()
                && turn > 0
                && old(self)@.member_states[member as int].active_turn == turn
                && agent_expected_at(
                    old(self)@.agent_max_requests,
                    old(self)@.members[member as int],
                    agent,
                    turn,
                )
                && !bit_set(old(self)@.member_states[member as int].issued_mask, agent)
                && old(self)@.wal_seq < u64::MAX),
            !ok ==> final(self)@ == old(self)@,
            ok ==> {
                let old_mr = old(self)@.member_states[member as int];
                let new_mr = final(self)@.member_states[member as int];
                &&& bit_set(new_mr.issued_mask, agent)
                &&& forall|j: usize| j < 32 && j != agent ==>
                    #[trigger] bit_set(new_mr.issued_mask, j) == bit_set(old_mr.issued_mask, j)
                &&& new_mr.active_turn == old_mr.active_turn
                &&& new_mr.grant_wal_cut == old_mr.grant_wal_cut
                &&& new_mr.granted_p == old_mr.granted_p
                &&& new_mr.finished_p == old_mr.finished_p
                &&& new_mr.completed_turns == old_mr.completed_turns
                &&& new_mr.retired == old_mr.retired
                &&& new_mr.fresh_posts == old_mr.fresh_posts
                &&& new_mr.calls_used == old_mr.calls_used
                &&& final(self)@.pubs == old(self)@.pubs
                &&& forall|m: int| 0 <= m < old(self)@.members.len() && m != member as int ==>
                    (#[trigger] final(self)@.member_states[m]) == old(self)@.member_states[m]
                &&& final(self)@.wal_seq == old(self)@.wal_seq + 1
                &&& total_tickets_of(final(self)@) < total_tickets_of(old(self)@)
            },
    {
        if attempt != self.attempt
            || self.closed
            || matches!(self.mode, BoardMode::LocalCooperative)
            || member >= self.members.len()
            || turn == 0
            || self.wal_seq == u64::MAX
        {
            return false;
        }
        let mr = self.member_states[member];
        if mr.active_turn != turn {
            return false;
        }
        let ms = self.members[member];
        if agent >= ms.agents_len {
            return false;
        }
        let expected = self.expected_agents_mask(member, turn);
        if !has_bit(expected, agent) || has_bit(mr.issued_mask, agent) {
            return false;
        }
        let new_mask = set_bit(mr.issued_mask, agent);
        let next_state = MemberRuntime {
            issued_mask: new_mask,
            ..mr
        };
        proof {
            lemma_count_unissued_set_bit(
                self@.agent_max_requests,
                ms,
                turn,
                mr.issued_mask,
                new_mask,
                agent,
                ms.agents_len as int,
            );
            lemma_sum_member_tickets_update(
                self@.mode,
                false,
                self@.members,
                self@.member_states,
                self@.agent_max_requests,
                self@.max_calls_per_member,
                member as int,
                next_state,
                self@.members.len() as int,
            );
        }
        self.member_states.set(member, next_state);
        self.wal_seq = self.wal_seq + 1;
        true
    }

    /// Settles an active turn for `member`.
    /// - `all_ok == true`: requires every expected local agent to have been issued; advances
    ///   `F := G` (NEVER `P`!), leaving any late wake-eligible post in `(G, P]` pending!
    /// - `all_ok == false`: retires `member` without advancing `F` (`had_failure := true`).
    pub fn finish(&mut self, attempt: u64, member: usize, turn: u64, all_ok: bool) -> (ok: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_board_history(old(self)@, final(self)@),
            ok <==> (attempt == old(self)@.attempt
                && !old(self)@.closed
                && !(old(self)@.mode is LocalCooperative)
                && member < old(self)@.members.len()
                && turn > 0
                && old(self)@.wal_seq < u64::MAX
                && old(self)@.member_states[member as int].active_turn == turn
                && (!all_ok || forall|a: usize|
                    a < old(self)@.members[member as int].agents_len
                        && #[trigger] agent_expected_at(
                            old(self)@.agent_max_requests,
                            old(self)@.members[member as int],
                            a,
                            turn,
                        )
                        ==> bit_set(old(self)@.member_states[member as int].issued_mask, a))),
            !ok ==> final(self)@ == old(self)@,
            ok ==> {
                let old_mr = old(self)@.member_states[member as int];
                let new_mr = final(self)@.member_states[member as int];
                &&& new_mr.active_turn == 0
                &&& new_mr.issued_mask == 0
                &&& new_mr.grant_wal_cut == old_mr.grant_wal_cut
                &&& new_mr.granted_p == old_mr.granted_p
                &&& new_mr.completed_turns == old_mr.completed_turns
                &&& new_mr.fresh_posts == old_mr.fresh_posts
                &&& new_mr.calls_used == old_mr.calls_used
                &&& final(self)@.pubs == old(self)@.pubs
                &&& forall|m: int| 0 <= m < old(self)@.members.len() && m != member as int ==>
                    (#[trigger] final(self)@.member_states[m]) == old(self)@.member_states[m]
                &&& final(self)@.wal_seq == old(self)@.wal_seq + 1
                &&& total_tickets_of(final(self)@) < total_tickets_of(old(self)@)
                &&& (all_ok ==> {
                    &&& !new_mr.retired
                    &&& new_mr.finished_p == old_mr.granted_p
                    &&& final(self)@.had_failure == old(self)@.had_failure
                    &&& (old(self)@.mode is KvmLive
                        && old_mr.completed_turns < old(self)@.members[member as int].max_requests
                        && wake_eligible_in_slice(
                            visible_seq(old(self)@.pubs, member, u64::MAX),
                            member,
                            old_mr.granted_p as nat,
                            visible_seq(old(self)@.pubs, member, u64::MAX).len(),
                        )
                        ==> final(self).member_ready_spec(member as int))
                })
                &&& (!all_ok ==> {
                    &&& new_mr.retired
                    &&& new_mr.finished_p == old_mr.finished_p
                    &&& final(self)@.had_failure
                })
            },
    {
        if attempt != self.attempt
            || self.closed
            || matches!(self.mode, BoardMode::LocalCooperative)
            || member >= self.members.len()
            || turn == 0
            || self.wal_seq == u64::MAX
        {
            return false;
        }
        let ghost old_view = self@;
        let mr = self.member_states[member];
        if mr.active_turn != turn {
            return false;
        }
        if all_ok && !self.all_expected_agents_issued(member, turn, mr.issued_mask) {
            return false;
        }
        let next_state = if all_ok {
            MemberRuntime {
                active_turn: 0,
                issued_mask: 0,
                finished_p: mr.granted_p,
                ..mr
            }
        } else {
            MemberRuntime {
                active_turn: 0,
                issued_mask: 0,
                retired: true,
                finished_p: mr.finished_p,
                ..mr
            }
        };
        proof {
            let ms = old_view.members[member as int];
            if all_ok {
                lemma_count_unissued_all_issued(
                    self@.agent_max_requests,
                    ms,
                    turn,
                    mr.issued_mask,
                    ms.agents_len as int,
                );
            }
            lemma_sum_member_tickets_update(
                self@.mode,
                false,
                self@.members,
                self@.member_states,
                self@.agent_max_requests,
                self@.max_calls_per_member,
                member as int,
                next_state,
                self@.members.len() as int,
            );
            assert(member_tickets(self@.mode, false, ms, next_state, self@.agent_max_requests, self@.max_calls_per_member)
                < member_tickets(self@.mode, false, ms, mr, self@.agent_max_requests, self@.max_calls_per_member));
        }
        self.member_states.set(member, next_state);
        if !all_ok {
            self.had_failure = true;
        }
        self.wal_seq = self.wal_seq + 1;
        proof {
            assert forall|m: int| 0 <= m < self@.members.len() implies {
                let _ms = #[trigger] self@.members[m];
                let rm = self@.member_states[m];
                (rm.active_turn > 0 && self@.mode is KvmLive ==> rm.grant_wal_cut < self@.wal_seq)
                && (rm.completed_turns > 0 && rm.active_turn == 0 && !rm.retired && self@.mode is KvmLive
                    ==> rm.grant_wal_cut < self@.wal_seq)
            } by {
                let _ = old_view.members[m];
            }
        }
        true
    }

    /// Helper: charges one call frame credit and advances `wal_seq` without modifying `pubs`.
    fn commit_call_no_pub(&mut self, member: usize)
        requires
            old(self).wf(),
            !old(self)@.closed,
            member < old(self)@.members.len(),
            !old(self)@.member_states[member as int].retired,
            old(self)@.member_states[member as int].calls_used < old(self)@.max_calls_per_member,
            old(self)@.wal_seq < u64::MAX,
        ensures
            final(self).wf(),
            monotonic_board_history(old(self)@, final(self)@),
            final(self)@.pubs == old(self)@.pubs,
            final(self)@.wal_seq == old(self)@.wal_seq + 1,
            final(self)@.member_states == old(self)@.member_states.update(
                member as int,
                MemberRuntime {
                    calls_used: (old(self)@.member_states[member as int].calls_used + 1) as u64,
                    ..old(self)@.member_states[member as int]
                },
            ),
            total_tickets_of(final(self)@) < total_tickets_of(old(self)@),
    {
        let ghost old_view = self@;
        let mr = self.member_states[member];
        let next_mr = MemberRuntime { calls_used: mr.calls_used + 1, ..mr };
        proof {
            let _ = old_view.members[member as int];
            lemma_sum_member_tickets_update(
                self@.mode, false, self@.members, self@.member_states,
                self@.agent_max_requests, self@.max_calls_per_member,
                member as int, next_mr, self@.members.len() as int,
            );
        }
        self.member_states.set(member, next_mr);
        self.wal_seq = self.wal_seq + 1;
        proof {
            assert forall|m: int| 0 <= m < self@.members.len() implies {
                let rm = #[trigger] self@.member_states[m];
                (rm.active_turn > 0 && self@.mode is KvmLive ==> rm.grant_wal_cut < self@.wal_seq)
                && (rm.completed_turns > 0 && rm.active_turn == 0 && !rm.retired && self@.mode is KvmLive
                    ==> rm.grant_wal_cut < self@.wal_seq)
            } by {
                let _ = old_view.members[m];
            }
        }
    }

    /// Helper: commits a validated fresh publication (all authorization, dedup, size, allowlist,
    /// and credit checks already passed).
    fn commit_fresh_post(
        &mut self,
        member: usize,
        channel: usize,
        key: u64,
        body_hash: (u128, u128),
        body_bytes: u64,
    ) -> (pub_index: usize)
        requires
            old(self).wf(),
            !old(self)@.closed,
            !(old(self)@.mode is KvmReplay),
            member < old(self)@.members.len(),
            !old(self)@.member_states[member as int].retired,
            old(self)@.member_states[member as int].calls_used < old(self)@.max_calls_per_member,
            old(self)@.member_states[member as int].fresh_posts < old(self)@.max_posts_per_member,
            old(self)@.wal_seq < u64::MAX,
            old(self)@.mode is KvmLive ==> (
                old(self)@.member_states[member as int].active_turn > 0
                    && old(self)@.member_states[member as int].issued_mask != 0
            ),
            1 <= body_bytes <= old(self)@.max_body_bytes,
            channel < old(self)@.channels.len(),
            old(self)@.channels[channel as int].from == member,
            forall|j: int|
                0 <= j < old(self)@.pubs.len() ==> !(#[trigger] old(self)@.pubs[j].from == member
                    && old(self)@.pubs[j].key == key),
        ensures
            final(self).wf(),
            monotonic_board_history(old(self)@, final(self)@),
            pub_index == old(self)@.pubs.len(),
            final(self)@.pubs.len() == old(self)@.pubs.len() + 1,
            final(self)@.pubs[pub_index as int].wal_pos == old(self)@.wal_seq,
            final(self)@.pubs[pub_index as int].from == member,
            final(self)@.pubs[pub_index as int].channel == channel,
            final(self)@.pubs[pub_index as int].key == key,
            final(self)@.pubs[pub_index as int].body_hash == body_hash,
            final(self)@.pubs[pub_index as int].body_bytes == body_bytes,
            final(self)@.pubs[pub_index as int].to_mask == old(self)@.channels[channel as int].to_mask,
            final(self)@.pubs[pub_index as int].wake_mask == old(self)@.channels[channel as int].wake_mask,
            old(self)@.mode is KvmLive ==>
                final(self)@.pubs[pub_index as int].causal_cut
                    == old(self)@.member_states[member as int].grant_wal_cut,
            old(self)@.mode is LocalCooperative ==>
                final(self)@.pubs[pub_index as int].causal_cut == (old(self)@.wal_seq - 1) as u64,
            final(self)@.member_states[member as int].fresh_posts
                == old(self)@.member_states[member as int].fresh_posts + 1,
            final(self)@.member_states[member as int].calls_used
                == old(self)@.member_states[member as int].calls_used + 1,
            forall|m: int| 0 <= m < old(self)@.members.len() && m != member as int ==>
                (#[trigger] final(self)@.member_states[m]) == old(self)@.member_states[m],
            final(self)@.wal_seq == old(self)@.wal_seq + 1,
            total_tickets_of(final(self)@) < total_tickets_of(old(self)@),
    {
        let ghost old_view = self@;
        let mr = self.member_states[member];
        let ch = self.channels[channel];
        let causal_cut = match self.mode {
            BoardMode::KvmLive => mr.grant_wal_cut,
            BoardMode::LocalCooperative => self.wal_seq - 1,
            BoardMode::KvmReplay => 0,
        };
        let new_pub = Publication {
            wal_pos: self.wal_seq,
            from: member,
            channel,
            key,
            body_hash,
            body_bytes,
            to_mask: ch.to_mask,
            wake_mask: ch.wake_mask,
            causal_cut,
        };
        let pub_index = self.pubs.len();
        let next_mr = MemberRuntime {
            fresh_posts: mr.fresh_posts + 1,
            calls_used: mr.calls_used + 1,
            ..mr
        };
        proof {
            let _ = old_view.members[member as int];
            lemma_sum_member_tickets_update(
                self@.mode, false, self@.members, self@.member_states,
                self@.agent_max_requests, self@.max_calls_per_member,
                member as int, next_mr, self@.members.len() as int,
            );
        }
        self.pubs.push(new_pub);
        self.member_states.set(member, next_mr);
        self.wal_seq = self.wal_seq + 1;

        proof {
            assert(self@.pubs == old_view.pubs.push(new_pub));
            assert(new_pub.causal_cut < new_pub.wal_pos);
            assert forall|i: int| 0 <= i < self@.pubs.len() implies {
                let p = #[trigger] self@.pubs[i];
                &&& p.wal_pos < self@.wal_seq
                &&& p.causal_cut < p.wal_pos
                &&& 1 <= p.body_bytes <= self@.max_body_bytes
            } by {
                if i < old_view.pubs.len() {
                    assert(self@.pubs[i] == old_view.pubs[i]);
                } else {
                    assert(self@.pubs[i] == new_pub);
                }
            }
            assert forall|i: int, j: int|
                0 <= i < j < self@.pubs.len()
            implies
                (#[trigger] self@.pubs[i]).wal_pos < (#[trigger] self@.pubs[j]).wal_pos
            by {
                if j < old_view.pubs.len() {
                    assert(self@.pubs[i] == old_view.pubs[i]);
                    assert(self@.pubs[j] == old_view.pubs[j]);
                } else {
                    assert(self@.pubs[i] == old_view.pubs[i]);
                    assert(self@.pubs[j] == new_pub);
                    assert(old_view.pubs[i].wal_pos < old_view.wal_seq);
                }
            }
            assert forall|i: int, j: int|
                0 <= i < j < self@.pubs.len()
            implies
                !(#[trigger] self@.pubs[i].from == #[trigger] self@.pubs[j].from
                    && self@.pubs[i].key == self@.pubs[j].key)
            by {
                if j < old_view.pubs.len() {
                    assert(self@.pubs[i] == old_view.pubs[i]);
                    assert(self@.pubs[j] == old_view.pubs[j]);
                } else {
                    assert(self@.pubs[i] == old_view.pubs[i]);
                    assert(self@.pubs[j] == new_pub);
                }
            }
            assert forall|m: int| 0 <= m < self@.members.len() implies {
                let _ms = #[trigger] self@.members[m];
                let rm = self@.member_states[m];
                let p_len = visible_seq(self@.pubs, m as usize, u64::MAX).len();
                &&& (rm.granted_p as nat) <= p_len
                &&& (rm.active_turn > 0 ==>
                    (rm.granted_p as nat) == visible_seq(self@.pubs, m as usize, rm.grant_wal_cut).len())
                &&& (rm.completed_turns > 0 && rm.active_turn == 0 && !rm.retired ==>
                    (rm.granted_p as nat) == visible_seq(self@.pubs, m as usize, rm.grant_wal_cut).len())
            } by {
                let _ = old_view.members[m];
                lemma_visible_push(old_view.pubs, new_pub, m as usize, u64::MAX);
                let rm = self@.member_states[m];
                if rm.active_turn > 0 || (rm.completed_turns > 0 && !rm.retired) {
                    assert(rm.grant_wal_cut < old_view.wal_seq);
                    assert(new_pub.wal_pos == old_view.wal_seq);
                    assert(!pub_visible_at(new_pub, m as usize, rm.grant_wal_cut));
                    lemma_visible_push(old_view.pubs, new_pub, m as usize, rm.grant_wal_cut);
                }
            }
        }
        pub_index
    }

    /// Commits a `post` Call from transport-authenticated `(attempt, member)`.
    /// Returns `None` if the frame is not admissible (over call limit, closed, retired, wrong attempt).
    pub fn call_post(
        &mut self,
        attempt: u64,
        member: usize,
        turn: u64,
        channel: usize,
        key: u64,
        body_hash: (u128, u128),
        body_bytes: u64,
    ) -> (res: Option<PostResult>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_board_history(old(self)@, final(self)@),
            (res is Some) <==> old(self).can_admit_call_spec(attempt, member),
            (res is None) ==> final(self)@ == old(self)@,
            (res is Some) ==> forall|m: int|
                0 <= m < old(self)@.members.len() && m != member as int ==>
                    (#[trigger] final(self)@.member_states[m]) == old(self)@.member_states[m],
            match res {
                Some(PostResult::Fresh { key: k, pub_index }) => {
                    let ch = old(self)@.channels[channel as int];
                    &&& k == key
                    &&& !(old(self)@.mode is KvmReplay)
                    &&& channel < old(self)@.channels.len()
                    &&& ch.from == member
                    &&& 1 <= body_bytes <= old(self)@.max_body_bytes
                    &&& (!ch.has_allowlist || exists|ak: int| 0 <= ak < ch.allow_len
                        && (#[trigger] old(self)@.allowlist[ch.allow_start + ak]) == body_hash)
                    &&& (old(self)@.mode is KvmLive ==> {
                        let mr = old(self)@.member_states[member as int];
                        &&& mr.active_turn > 0 && mr.issued_mask != 0 && turn == mr.active_turn
                        &&& final(self)@.pubs[pub_index as int].causal_cut == mr.grant_wal_cut
                    })
                    &&& (old(self)@.mode is LocalCooperative ==> {
                        &&& turn == 0
                        &&& final(self)@.pubs[pub_index as int].causal_cut == (old(self)@.wal_seq - 1) as u64
                    })
                    &&& pub_index == old(self)@.pubs.len()
                    &&& final(self)@.pubs.len() == old(self)@.pubs.len() + 1
                    &&& final(self)@.pubs[pub_index as int].wal_pos == old(self)@.wal_seq
                    &&& final(self)@.pubs[pub_index as int].from == member
                    &&& final(self)@.pubs[pub_index as int].channel == channel
                    &&& final(self)@.pubs[pub_index as int].key == key
                    &&& final(self)@.pubs[pub_index as int].body_hash == body_hash
                    &&& final(self)@.pubs[pub_index as int].body_bytes == body_bytes
                    &&& final(self)@.pubs[pub_index as int].to_mask == ch.to_mask
                    &&& final(self)@.pubs[pub_index as int].wake_mask == ch.wake_mask
                    &&& final(self)@.member_states[member as int].fresh_posts
                        == old(self)@.member_states[member as int].fresh_posts + 1
                    &&& final(self)@.member_states[member as int].calls_used
                        == old(self)@.member_states[member as int].calls_used + 1
                    &&& final(self)@.wal_seq == old(self)@.wal_seq + 1
                    &&& total_tickets_of(final(self)@) < total_tickets_of(old(self)@)
                }
                Some(PostResult::Retry { key: k, pub_index }) => {
                    &&& k == key
                    &&& pub_index < old(self)@.pubs.len()
                    &&& old(self)@.pubs[pub_index as int].from == member
                    &&& old(self)@.pubs[pub_index as int].key == key
                    &&& old(self)@.pubs[pub_index as int].channel == channel
                    &&& old(self)@.pubs[pub_index as int].body_hash == body_hash
                    &&& old(self)@.pubs[pub_index as int].body_bytes == body_bytes
                    &&& final(self)@.pubs == old(self)@.pubs
                    &&& final(self)@.member_states[member as int].fresh_posts
                        == old(self)@.member_states[member as int].fresh_posts
                    &&& final(self)@.member_states[member as int].calls_used
                        == old(self)@.member_states[member as int].calls_used + 1
                    &&& final(self)@.wal_seq == old(self)@.wal_seq + 1
                    &&& total_tickets_of(final(self)@) < total_tickets_of(old(self)@)
                }
                Some(PostResult::Err(err)) => {
                    &&& final(self)@.pubs == old(self)@.pubs
                    &&& final(self)@.member_states[member as int].fresh_posts
                        == old(self)@.member_states[member as int].fresh_posts
                    &&& final(self)@.member_states[member as int].calls_used
                        == old(self)@.member_states[member as int].calls_used + 1
                    &&& final(self)@.wal_seq == old(self)@.wal_seq + 1
                    &&& total_tickets_of(final(self)@) < total_tickets_of(old(self)@)
                    &&& (old(self)@.mode is LocalCooperative || (old(self)@.mode is KvmLive
                            && old(self)@.member_states[member as int].active_turn > 0
                            && old(self)@.member_states[member as int].issued_mask != 0)) ==>
                        !(exists|j: int| 0 <= j < old(self)@.pubs.len()
                            && (#[trigger] old(self)@.pubs[j]).from == member
                            && old(self)@.pubs[j].key == key
                            && old(self)@.pubs[j].channel == channel
                            && old(self)@.pubs[j].body_hash == body_hash
                            && old(self)@.pubs[j].body_bytes == body_bytes)
                    &&& ((old(self)@.mode is LocalCooperative || (old(self)@.mode is KvmLive
                            && old(self)@.member_states[member as int].active_turn > 0
                            && old(self)@.member_states[member as int].issued_mask != 0))
                        && 1 <= body_bytes <= old(self)@.max_body_bytes
                        && exists|j: int| 0 <= j < old(self)@.pubs.len()
                            && (#[trigger] old(self)@.pubs[j]).from == member
                            && old(self)@.pubs[j].key == key
                            && !(old(self)@.pubs[j].channel == channel
                                && old(self)@.pubs[j].body_hash == body_hash
                                && old(self)@.pubs[j].body_bytes == body_bytes))
                        ==> (err is Conflict)
                }
                None => true,
            },
    {
        if !self.can_admit_call(attempt, member) {
            return None;
        }
        let ghost old_view = self@;
        let mr = self.member_states[member];

        // Classify any non-fresh outcome (replay, inactive, invalid/oversize size, retry/conflict,
        // stale turn, unauthorized channel/allowlist, or exhausted post credits) into ONE path so
        // `commit_call_no_pub` runs once with minimal SMT branching.
        let session_active = match self.mode {
            BoardMode::KvmLive => mr.active_turn > 0 && mr.issued_mask != 0,
            BoardMode::LocalCooperative => true,
            BoardMode::KvmReplay => false,
        };
        let non_fresh: Option<PostResult> = if matches!(self.mode, BoardMode::KvmReplay) {
            Some(PostResult::Err(BoardError::PostDenied))
        } else if !session_active {
            Some(PostResult::Err(BoardError::Unavailable))
        } else if body_bytes == 0 {
            Some(PostResult::Err(BoardError::Invalid))
        } else if body_bytes > self.max_body_bytes {
            Some(PostResult::Err(BoardError::TooLarge))
        } else if let Some(existing_idx) = self.find_pub_by_key(member, key) {
            let existing = self.pubs[existing_idx];
            let same = existing.channel == channel
                && existing.body_hash.0 == body_hash.0
                && existing.body_hash.1 == body_hash.1
                && existing.body_bytes == body_bytes;
            if same {
                Some(PostResult::Retry { key, pub_index: existing_idx })
            } else {
                Some(PostResult::Err(BoardError::Conflict))
            }
        } else {
            let turn_ok = match self.mode {
                BoardMode::KvmLive => turn == mr.active_turn,
                BoardMode::LocalCooperative => turn == 0,
                BoardMode::KvmReplay => false,
            };
            if !turn_ok {
                Some(PostResult::Err(BoardError::Unavailable))
            } else if channel >= self.channels.len() {
                Some(PostResult::Err(BoardError::PostDenied))
            } else {
                let ch = self.channels[channel];
                if ch.from != member {
                    Some(PostResult::Err(BoardError::PostDenied))
                } else if !self.allowlist_contains(ch, body_hash) {
                    Some(PostResult::Err(BoardError::PostDenied))
                } else if mr.fresh_posts >= self.max_posts_per_member {
                    Some(PostResult::Err(BoardError::Exhausted))
                } else {
                    None
                }
            }
        };

        if let Some(outcome) = non_fresh {
            self.commit_call_no_pub(member);
            return Some(outcome);
        }

        let pub_index = self.commit_fresh_post(member, channel, key, body_hash, body_bytes);
        Some(PostResult::Fresh { key, pub_index })
    }

    /// Commits a `read` Call, returning dense 1-based local entries `(after + 1)..=G`.
    /// Returns `None` WITHOUT mutating state or spending call credit if the call cannot be
    /// admitted OR if `calls_left <= post_reserve` (so reading can never destroy a writer's
    /// remaining posts).
    pub fn call_read(
        &mut self,
        attempt: u64,
        member: usize,
        after: u64,
    ) -> (res: Option<ReadResult>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_board_history(old(self)@, final(self)@),
            (res is Some) <==> old(self).can_admit_read_or_get_spec(attempt, member),
            (res is None) ==> final(self)@ == old(self)@,
            (res is Some) ==> {
                &&& final(self)@.pubs == old(self)@.pubs
                &&& final(self)@.member_states[member as int].calls_used
                    == old(self)@.member_states[member as int].calls_used + 1
                &&& forall|m: int| 0 <= m < old(self)@.members.len() && m != member as int ==>
                    (#[trigger] final(self)@.member_states[m]) == old(self)@.member_states[m]
                &&& final(self)@.wal_seq == old(self)@.wal_seq + 1
                &&& total_tickets_of(final(self)@) < total_tickets_of(old(self)@)
            },
            match res {
                Some(ReadResult::Ok { turn, visible_total, entries }) => {
                    let eff_cut = spec_eff_cut(old(self)@, member);
                    let vis = visible_seq(old(self)@.pubs, member, eff_cut);
                    &&& spec_session_active(old(self)@, member)
                    &&& !spec_read_reserved_for_posts(old(self)@, member)
                    &&& turn == old(self)@.member_states[member as int].active_turn
                    &&& (visible_total as nat) == vis.len()
                    &&& after <= visible_total
                    &&& (!(old(self)@.mode is LocalCooperative) ==>
                        visible_total == old(self)@.member_states[member as int].granted_p)
                    &&& entries@.len() == (visible_total - after) as nat
                    &&& forall|k: int| 0 <= k < entries@.len() ==> {
                        let e = #[trigger] entries@[k];
                        &&& e.local_index == after + 1 + (k as u64)
                        &&& (e.local_index as nat) <= vis.len()
                        &&& e.from == vis[(e.local_index - 1) as int].from
                        &&& e.channel == vis[(e.local_index - 1) as int].channel
                        &&& e.body_bytes == vis[(e.local_index - 1) as int].body_bytes
                        &&& e.body_hash == vis[(e.local_index - 1) as int].body_hash
                    }
                    &&& spec_read_outcome(old(self)@, member, after) == SpecReadOutcome::Ok {
                        turn,
                        visible_total,
                        entries: entries@,
                    }
                }
                Some(ReadResult::Err(err)) => {
                    &&& spec_read_outcome(old(self)@, member, after) == SpecReadOutcome::Err(err)
                }
                None => true,
            },
    {
        if !self.can_admit_read_or_get(attempt, member) {
            return None;
        }
        let mr = self.member_states[member];
        let session_active = match self.mode {
            BoardMode::KvmLive | BoardMode::KvmReplay => mr.active_turn > 0 && mr.issued_mask != 0,
            BoardMode::LocalCooperative => true,
        };
        let result = if !session_active {
            ReadResult::Err(BoardError::Unavailable)
        } else {
            proof {
                let _ = self@.members[member as int];
            }
            let eff_cut = match self.mode {
                BoardMode::LocalCooperative => self.wal_seq - 1,
                BoardMode::KvmLive | BoardMode::KvmReplay => mr.grant_wal_cut,
            };
            let eff_g = match self.mode {
                BoardMode::LocalCooperative => self.visible_count(member, eff_cut),
                BoardMode::KvmLive | BoardMode::KvmReplay => mr.granted_p,
            };
            if after > eff_g {
                ReadResult::Err(BoardError::Invalid)
            } else {
                let (visible_total, entries) = self.collect_visible_entries(member, eff_cut, after);
                proof {
                    let obs = observable_seq(self@.pubs, member, eff_cut);
                    let spec_entries = Seq::new((visible_total - after) as nat, |k: int| {
                        let idx = (after as int) + k;
                        VisibleEntry {
                            local_index: (after + 1 + (k as u64)) as u64,
                            from: obs[idx].from,
                            channel: obs[idx].channel,
                            body_bytes: obs[idx].body_bytes,
                            body_hash: obs[idx].body_hash,
                        }
                    });
                    assert(entries@ =~= spec_entries);
                }
                ReadResult::Ok {
                    turn: mr.active_turn,
                    visible_total,
                    entries,
                }
            }
        };
        self.commit_call_no_pub(member);
        Some(result)
    }

    /// Commits a `get` Call for dense 1-based local index `1 <= local_index <= G`.
    /// Returns `None` WITHOUT mutating state or spending call credit if the call cannot be
    /// admitted OR if `calls_left <= post_reserve`.
    pub fn call_get(
        &mut self,
        attempt: u64,
        member: usize,
        local_index: u64,
    ) -> (res: Option<GetResult>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_board_history(old(self)@, final(self)@),
            (res is Some) <==> old(self).can_admit_read_or_get_spec(attempt, member),
            (res is None) ==> final(self)@ == old(self)@,
            (res is Some) ==> {
                &&& final(self)@.pubs == old(self)@.pubs
                &&& final(self)@.member_states[member as int].calls_used
                    == old(self)@.member_states[member as int].calls_used + 1
                &&& forall|m: int| 0 <= m < old(self)@.members.len() && m != member as int ==>
                    (#[trigger] final(self)@.member_states[m]) == old(self)@.member_states[m]
                &&& final(self)@.wal_seq == old(self)@.wal_seq + 1
                &&& total_tickets_of(final(self)@) < total_tickets_of(old(self)@)
            },
            match res {
                Some(GetResult::Found { pub_index, entry }) => {
                    let eff_cut = spec_eff_cut(old(self)@, member);
                    let vis = visible_seq(old(self)@.pubs, member, eff_cut);
                    &&& spec_session_active(old(self)@, member)
                    &&& !spec_read_reserved_for_posts(old(self)@, member)
                    &&& 1 <= local_index
                    &&& (local_index as nat) <= vis.len()
                    &&& (!(old(self)@.mode is LocalCooperative) ==>
                        local_index <= old(self)@.member_states[member as int].granted_p)
                    &&& pub_index < old(self)@.pubs.len()
                    &&& entry == old(self)@.pubs[pub_index as int]
                    &&& entry == vis[(local_index - 1) as int]
                    &&& pub_visible_at(entry, member, eff_cut)
                    &&& spec_get_outcome(old(self)@, member, local_index) == SpecGetOutcome::Found {
                        from: entry.from,
                        channel: entry.channel,
                        body_bytes: entry.body_bytes,
                        body_hash: entry.body_hash,
                    }
                }
                Some(GetResult::Err(err)) => {
                    &&& spec_get_outcome(old(self)@, member, local_index) == SpecGetOutcome::Err(err)
                }
                None => true,
            },
    {
        if !self.can_admit_read_or_get(attempt, member) {
            return None;
        }
        let mr = self.member_states[member];
        let session_active = match self.mode {
            BoardMode::KvmLive | BoardMode::KvmReplay => mr.active_turn > 0 && mr.issued_mask != 0,
            BoardMode::LocalCooperative => true,
        };
        let result = if !session_active {
            GetResult::Err(BoardError::Unavailable)
        } else {
            proof {
                let _ = self@.members[member as int];
            }
            let eff_cut = match self.mode {
                BoardMode::LocalCooperative => self.wal_seq - 1,
                BoardMode::KvmLive | BoardMode::KvmReplay => mr.grant_wal_cut,
            };
            let eff_g = match self.mode {
                BoardMode::LocalCooperative => self.visible_count(member, eff_cut),
                BoardMode::KvmLive | BoardMode::KvmReplay => mr.granted_p,
            };
            if local_index == 0 || local_index > eff_g {
                GetResult::Err(BoardError::Invalid)
            } else {
                match self.find_visible_nth(member, eff_cut, local_index) {
                    Some(pub_index) => GetResult::Found {
                        pub_index,
                        entry: self.pubs[pub_index],
                    },
                    None => GetResult::Err(BoardError::Invalid),
                }
            }
        };
        self.commit_call_no_pub(member);
        Some(result)
    }

    /// Commits a malformed/invalid Call refusal, consuming 1 frame credit and leaving state unchanged.
    pub fn call_invalid(&mut self, attempt: u64, member: usize) -> (admitted: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_board_history(old(self)@, final(self)@),
            admitted <==> old(self).can_admit_call_spec(attempt, member),
            !admitted ==> final(self)@ == old(self)@,
            admitted ==> {
                &&& final(self)@.pubs == old(self)@.pubs
                &&& final(self)@.member_states[member as int].calls_used
                    == old(self)@.member_states[member as int].calls_used + 1
                &&& forall|m: int| 0 <= m < old(self)@.members.len() && m != member as int ==>
                    (#[trigger] final(self)@.member_states[m]) == old(self)@.member_states[m]
                &&& final(self)@.wal_seq == old(self)@.wal_seq + 1
                &&& total_tickets_of(final(self)@) < total_tickets_of(old(self)@)
            },
    {
        if !self.can_admit_call(attempt, member) {
            return false;
        }
        self.commit_call_no_pub(member);
        true
    }

    /// Closes the board permanently.
    /// - `CloseReason::Normal`: requires zero active turns, zero ready members, no member failures,
    ///   and (in `KvmLive`) the opening batch must have been granted.
    /// - `CloseReason::Failure` / `Cancelled`: requires zero active turns (all activations settled).
    pub fn close(&mut self, attempt: u64, reason: CloseReason) -> (ok: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_board_history(old(self)@, final(self)@),
            ok <==> (attempt == old(self)@.attempt
                && !old(self)@.closed
                && old(self)@.wal_seq < u64::MAX
                && (forall|m: int| 0 <= m < old(self)@.members.len() ==>
                    (#[trigger] old(self)@.member_states[m]).active_turn == 0)
                && (reason is Normal ==> {
                    &&& !old(self)@.had_failure
                    &&& (old(self)@.mode is KvmLive ==> old(self)@.opened_batch)
                    &&& forall|m: int| 0 <= m < old(self)@.members.len() ==>
                        !old(self).member_ready_spec(m)
                })),
            !ok ==> final(self)@ == old(self)@,
            ok ==> {
                &&& final(self)@.closed
                &&& final(self)@.pubs == old(self)@.pubs
                &&& final(self)@.member_states == old(self)@.member_states
                &&& final(self)@.wal_seq == old(self)@.wal_seq + 1
                &&& total_tickets_of(final(self)@) == 0
                &&& total_tickets_of(final(self)@) < total_tickets_of(old(self)@)
            },
    {
        if attempt != self.attempt || self.closed || self.wal_seq == u64::MAX {
            return false;
        }
        if self.any_active() {
            return false;
        }
        if matches!(reason, CloseReason::Normal) {
            if self.had_failure {
                return false;
            }
            if matches!(self.mode, BoardMode::KvmLive) && !self.opened_batch {
                return false;
            }
            if self.any_ready() {
                return false;
            }
        }
        let ghost old_view = self@;
        self.closed = true;
        self.wal_seq = self.wal_seq + 1;
        proof {
            lemma_sum_member_tickets_closed_zero(
                self@.mode,
                self@.members,
                self@.member_states,
                self@.agent_max_requests,
                self@.max_calls_per_member,
                self@.members.len() as int,
            );
            if !(self@.mode is KvmReplay) {
                assert forall|i: int| 0 <= i < self@.pubs.len() implies {
                    let p = #[trigger] self@.pubs[i];
                    p.wal_pos < self@.wal_seq && p.causal_cut < p.wal_pos
                } by {
                    assert(self@.pubs[i] == old_view.pubs[i]);
                }
            }
            assert forall|m: int| 0 <= m < self@.members.len() implies {
                let _ms = #[trigger] self@.members[m];
                let rm = self@.member_states[m];
                &&& rm.active_turn == 0
                &&& (rm.completed_turns > 0 && !rm.retired && self@.mode is KvmLive
                    ==> rm.grant_wal_cut < self@.wal_seq)
            } by {
                let _ = old_view.members[m];
            }
        }
        true
    }
}

proof fn lemma_visible_prefix_stable(
    pubs: Seq<Publication>,
    member: usize,
    cut: u64,
    m: int,
    n: int,
)
    requires
        0 <= m <= n <= pubs.len(),
    ensures
        visible_seq_prefix(pubs, member, cut, m).len()
            <= visible_seq_prefix(pubs, member, cut, n).len(),
        forall|k: int|
            0 <= k < visible_seq_prefix(pubs, member, cut, m).len() ==>
                #[trigger] visible_seq_prefix(pubs, member, cut, n)[k]
                    == visible_seq_prefix(pubs, member, cut, m)[k],
    decreases n - m,
{
    if n > m {
        lemma_visible_prefix_stable(pubs, member, cut, m, n - 1);
        let prev = visible_seq_prefix(pubs, member, cut, n - 1);
        let p = pubs[n - 1];
        if pub_visible_at(p, member, cut) {
            assert forall|k: int|
                0 <= k < visible_seq_prefix(pubs, member, cut, m).len()
            implies
                #[trigger] prev.push(p)[k] == visible_seq_prefix(pubs, member, cut, m)[k]
            by {
                assert(prev.push(p)[k] == prev[k]);
            }
        }
    }
}

} // verus!

// Standard Rust traits implemented outside `verus!` so Verus never sees unverified trait derives.
impl PartialEq for BoardMode {
    fn eq(&self, other: &Self) -> bool {
        matches!(
            (*self, *other),
            (BoardMode::KvmLive, BoardMode::KvmLive)
                | (BoardMode::KvmReplay, BoardMode::KvmReplay)
                | (BoardMode::LocalCooperative, BoardMode::LocalCooperative)
        )
    }
}
impl Eq for BoardMode {}
impl std::fmt::Debug for BoardMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BoardMode::KvmLive => f.write_str("KvmLive"),
            BoardMode::KvmReplay => f.write_str("KvmReplay"),
            BoardMode::LocalCooperative => f.write_str("LocalCooperative"),
        }
    }
}

impl PartialEq for BoardError {
    fn eq(&self, other: &Self) -> bool {
        matches!(
            (*self, *other),
            (BoardError::Invalid, BoardError::Invalid)
                | (BoardError::Unavailable, BoardError::Unavailable)
                | (BoardError::PostDenied, BoardError::PostDenied)
                | (BoardError::Conflict, BoardError::Conflict)
                | (BoardError::TooLarge, BoardError::TooLarge)
                | (BoardError::Exhausted, BoardError::Exhausted)
        )
    }
}
impl Eq for BoardError {}
impl std::fmt::Debug for BoardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BoardError::Invalid => f.write_str("Invalid"),
            BoardError::Unavailable => f.write_str("Unavailable"),
            BoardError::PostDenied => f.write_str("PostDenied"),
            BoardError::Conflict => f.write_str("Conflict"),
            BoardError::TooLarge => f.write_str("TooLarge"),
            BoardError::Exhausted => f.write_str("Exhausted"),
        }
    }
}

impl PartialEq for CloseReason {
    fn eq(&self, other: &Self) -> bool {
        matches!(
            (*self, *other),
            (CloseReason::Normal, CloseReason::Normal)
                | (CloseReason::Failure, CloseReason::Failure)
                | (CloseReason::Cancelled, CloseReason::Cancelled)
        )
    }
}
impl Eq for CloseReason {}
impl std::fmt::Debug for CloseReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CloseReason::Normal => f.write_str("Normal"),
            CloseReason::Failure => f.write_str("Failure"),
            CloseReason::Cancelled => f.write_str("Cancelled"),
        }
    }
}

impl PartialEq for ChannelSpec {
    fn eq(&self, other: &Self) -> bool {
        self.from == other.from
            && self.to_mask == other.to_mask
            && self.wake_mask == other.wake_mask
            && self.has_allowlist == other.has_allowlist
            && self.allow_start == other.allow_start
            && self.allow_len == other.allow_len
    }
}
impl Eq for ChannelSpec {}
impl std::fmt::Debug for ChannelSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChannelSpec")
            .field("from", &self.from)
            .field("to_mask", &self.to_mask)
            .field("wake_mask", &self.wake_mask)
            .field("has_allowlist", &self.has_allowlist)
            .field("allow_start", &self.allow_start)
            .field("allow_len", &self.allow_len)
            .finish()
    }
}

impl PartialEq for MemberSpec {
    fn eq(&self, other: &Self) -> bool {
        self.max_requests == other.max_requests
            && self.agents_start == other.agents_start
            && self.agents_len == other.agents_len
    }
}
impl Eq for MemberSpec {}
impl std::fmt::Debug for MemberSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemberSpec")
            .field("max_requests", &self.max_requests)
            .field("agents_start", &self.agents_start)
            .field("agents_len", &self.agents_len)
            .finish()
    }
}

impl PartialEq for Publication {
    fn eq(&self, other: &Self) -> bool {
        self.wal_pos == other.wal_pos
            && self.from == other.from
            && self.channel == other.channel
            && self.key == other.key
            && self.body_hash == other.body_hash
            && self.body_bytes == other.body_bytes
            && self.to_mask == other.to_mask
            && self.wake_mask == other.wake_mask
            && self.causal_cut == other.causal_cut
    }
}
impl Eq for Publication {}
impl std::fmt::Debug for Publication {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Publication")
            .field("wal_pos", &self.wal_pos)
            .field("from", &self.from)
            .field("channel", &self.channel)
            .field("key", &self.key)
            .field("body_hash", &self.body_hash)
            .field("body_bytes", &self.body_bytes)
            .field("to_mask", &self.to_mask)
            .field("wake_mask", &self.wake_mask)
            .field("causal_cut", &self.causal_cut)
            .finish()
    }
}

impl PartialEq for VisibleEntry {
    fn eq(&self, other: &Self) -> bool {
        self.local_index == other.local_index
            && self.from == other.from
            && self.channel == other.channel
            && self.body_bytes == other.body_bytes
            && self.body_hash == other.body_hash
    }
}
impl Eq for VisibleEntry {}
impl std::fmt::Debug for VisibleEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VisibleEntry")
            .field("local_index", &self.local_index)
            .field("from", &self.from)
            .field("channel", &self.channel)
            .field("body_bytes", &self.body_bytes)
            .field("body_hash", &self.body_hash)
            .finish()
    }
}

impl PartialEq for MemberRuntime {
    fn eq(&self, other: &Self) -> bool {
        self.active_turn == other.active_turn
            && self.grant_wal_cut == other.grant_wal_cut
            && self.granted_p == other.granted_p
            && self.finished_p == other.finished_p
            && self.completed_turns == other.completed_turns
            && self.issued_mask == other.issued_mask
            && self.retired == other.retired
            && self.fresh_posts == other.fresh_posts
            && self.calls_used == other.calls_used
    }
}
impl Eq for MemberRuntime {}
impl std::fmt::Debug for MemberRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemberRuntime")
            .field("active_turn", &self.active_turn)
            .field("grant_wal_cut", &self.grant_wal_cut)
            .field("granted_p", &self.granted_p)
            .field("finished_p", &self.finished_p)
            .field("completed_turns", &self.completed_turns)
            .field("issued_mask", &self.issued_mask)
            .field("retired", &self.retired)
            .field("fresh_posts", &self.fresh_posts)
            .field("calls_used", &self.calls_used)
            .finish()
    }
}

impl PartialEq for PostResult {
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (PostResult::Fresh { key: k1, pub_index: p1 }, PostResult::Fresh { key: k2, pub_index: p2 }) => {
                k1 == k2 && p1 == p2
            }
            (PostResult::Retry { key: k1, pub_index: p1 }, PostResult::Retry { key: k2, pub_index: p2 }) => {
                k1 == k2 && p1 == p2
            }
            (PostResult::Err(e1), PostResult::Err(e2)) => e1 == e2,
            _ => false,
        }
    }
}
impl Eq for PostResult {}
impl std::fmt::Debug for PostResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PostResult::Fresh { key, pub_index } => f
                .debug_struct("Fresh")
                .field("key", key)
                .field("pub_index", pub_index)
                .finish(),
            PostResult::Retry { key, pub_index } => f
                .debug_struct("Retry")
                .field("key", key)
                .field("pub_index", pub_index)
                .finish(),
            PostResult::Err(e) => f.debug_tuple("Err").field(e).finish(),
        }
    }
}

impl PartialEq for ReadResult {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                ReadResult::Ok { turn: t1, visible_total: v1, entries: e1 },
                ReadResult::Ok { turn: t2, visible_total: v2, entries: e2 },
            ) => t1 == t2 && v1 == v2 && e1 == e2,
            (ReadResult::Err(e1), ReadResult::Err(e2)) => e1 == e2,
            _ => false,
        }
    }
}
impl Eq for ReadResult {}
impl std::fmt::Debug for ReadResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadResult::Ok { turn, visible_total, entries } => f
                .debug_struct("Ok")
                .field("turn", turn)
                .field("visible_total", visible_total)
                .field("entries", entries)
                .finish(),
            ReadResult::Err(e) => f.debug_tuple("Err").field(e).finish(),
        }
    }
}

impl PartialEq for GetResult {
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (
                GetResult::Found { pub_index: p1, entry: e1 },
                GetResult::Found { pub_index: p2, entry: e2 },
            ) => p1 == p2 && e1 == e2,
            (GetResult::Err(e1), GetResult::Err(e2)) => e1 == e2,
            _ => false,
        }
    }
}
impl Eq for GetResult {}
impl std::fmt::Debug for GetResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GetResult::Found { pub_index, entry } => f
                .debug_struct("Found")
                .field("pub_index", pub_index)
                .field("entry", entry)
                .finish(),
            GetResult::Err(e) => f.debug_tuple("Err").field(e).finish(),
        }
    }
}

impl Clone for BoardCore {
    fn clone(&self) -> Self {
        Self {
            attempt: self.attempt,
            mode: self.mode,
            channels: self.channels.clone(),
            members: self.members.clone(),
            agent_max_requests: self.agent_max_requests.clone(),
            allowlist: self.allowlist.clone(),
            replay_cuts: self.replay_cuts.clone(),
            max_posts_per_member: self.max_posts_per_member,
            max_calls_per_member: self.max_calls_per_member,
            max_body_bytes: self.max_body_bytes,
            wal_seq: self.wal_seq,
            opened_batch: self.opened_batch,
            closed: self.closed,
            had_failure: self.had_failure,
            member_states: self.member_states.clone(),
            pubs: self.pubs.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_peer_live() -> BoardCore {
        let channels = vec![
            ChannelSpec {
                from: 0,
                to_mask: 0b10,
                wake_mask: 0b10,
                has_allowlist: false,
                allow_start: 0,
                allow_len: 0,
            },
            ChannelSpec {
                from: 1,
                to_mask: 0b01,
                wake_mask: 0b01,
                has_allowlist: false,
                allow_start: 0,
                allow_len: 0,
            },
        ];
        let members = vec![
            MemberSpec { max_requests: 2, agents_start: 0, agents_len: 1 },
            MemberSpec { max_requests: 2, agents_start: 1, agents_len: 1 },
        ];
        BoardCore::new(
            7,
            BoardMode::KvmLive,
            channels,
            members,
            vec![2, 2],
            vec![],
            MAX_FRESH_POSTS_PER_MEMBER,
            MAX_CALLS_PER_MEMBER,
            MAX_BODY_BYTES,
        )
        .unwrap()
    }

    #[test]
    fn board_core_enforces_opening_batch_3_watermarks_dedup_and_close() {
        let mut b = two_peer_live();
        assert!(!b.is_member_ready(0));
        assert!(!b.close(7, CloseReason::Normal));

        assert!(b.grant_opening_batch(7));
        assert!(!b.grant_opening_batch(7));
        assert!(b.issue(7, 0, 1, 0));
        assert!(!b.issue(7, 0, 1, 0), "duplicate_issue: same agent issued twice");
        assert!(b.issue(7, 1, 1, 0));

        // Wrong attempt & wrong channel owner rejected.
        assert_eq!(b.call_post(99, 0, 1, 0, 1, (1, 2), 10), None);
        assert_eq!(
            b.call_post(7, 0, 1, 1, 1, (1, 2), 10),
            Some(PostResult::Err(BoardError::PostDenied)),
            "wrong_origin: non-owner posted on channel 1"
        );

        // Fresh post from A(0) while B(1) is active at cut G=0.
        let r = b.call_post(7, 0, 1, 0, 7, (11, 22), 14).unwrap();
        assert_eq!(r, PostResult::Fresh { key: 7, pub_index: 0 });

        // Exact retry returns Retry without adding a publication or charging fresh_posts.
        let r2 = b.call_post(7, 0, 1, 0, 7, (11, 22), 14).unwrap();
        assert_eq!(r2, PostResult::Retry { key: 7, pub_index: 0 });
        assert_eq!(b.pub_len(), 1);
        assert_eq!(b.member_state(0).fresh_posts, 1);

        // Changed bytes under same key -> Conflict.
        let r3 = b.call_post(7, 0, 1, 0, 7, (11, 23), 14).unwrap();
        assert_eq!(r3, PostResult::Err(BoardError::Conflict));

        // B's turn 1 has immutable cut G=0 -> read sees 0, get(1) is Invalid (no future_delivery!).
        assert_eq!(
            b.call_read(7, 1, 0),
            Some(ReadResult::Ok { turn: 1, visible_total: 0, entries: vec![] })
        );
        assert_eq!(
            b.call_get(7, 1, 1),
            Some(GetResult::Err(BoardError::Invalid)),
            "future_delivery: fetched outside pinned grant"
        );

        // B finishes turn 1 OK -> F advances to G=0 (NOT P=1!), so B becomes ready!
        assert!(b.finish(7, 1, 1, true));
        assert_eq!(b.member_state(1).finished_p, 0, "skipped_cut: finish moved F past G");
        assert!(b.is_member_ready(1), "skipped_cut: late post lost on finish");

        // A finishes turn 1 OK. Normal close must be refused while B is still ready!
        assert!(b.finish(7, 0, 1, true));
        assert!(!b.close(7, CloseReason::Normal));

        // B wakes on turn 2 seeing [1], reads and gets it, finishes, then Close(Normal) succeeds.
        assert_eq!(b.grant_member(7, 1), Some(2));
        assert!(b.issue(7, 1, 2, 0));
        assert_eq!(
            b.call_read(7, 1, 0),
            Some(ReadResult::Ok {
                turn: 2,
                visible_total: 1,
                entries: vec![VisibleEntry {
                    local_index: 1,
                    from: 0,
                    channel: 0,
                    body_bytes: 14,
                    body_hash: (11, 22),
                }],
            })
        );
        // `read --after` past visible_total (G) returns Invalid!
        assert_eq!(b.call_read(7, 1, 2), Some(ReadResult::Err(BoardError::Invalid)));
        // Empty post rejected as Invalid; oversize post rejected as TooLarge.
        assert_eq!(
            b.call_post(7, 1, 2, 1, 100, (1, 1), 0),
            Some(PostResult::Err(BoardError::Invalid))
        );
        assert_eq!(
            b.call_post(7, 1, 2, 1, 101, (1, 1), MAX_BODY_BYTES + 1),
            Some(PostResult::Err(BoardError::TooLarge))
        );
        assert!(matches!(b.call_get(7, 1, 1), Some(GetResult::Found { pub_index: 0, .. })));
        assert!(b.finish(7, 1, 2, true));
        assert_eq!(b.member_state(1).finished_p, 1);
        assert!(!b.is_member_ready(1));
        assert!(b.close(7, CloseReason::Normal));
        assert!(b.is_closed());
        assert_eq!(b.call_post(7, 0, 1, 0, 99, (1, 1), 1), None, "post_after_close");
    }

    #[test]
    fn board_core_post_reserve_protects_final_post_and_exempts_non_writers() {
        // Member 0 writes to Member 1; Member 1 is a pure non-writer (0 outgoing channels).
        let channels = vec![ChannelSpec {
            from: 0,
            to_mask: 0b10,
            wake_mask: 0b10,
            has_allowlist: false,
            allow_start: 0,
            allow_len: 0,
        }];
        let members = vec![
            MemberSpec { max_requests: 0, agents_start: 0, agents_len: 0 },
            MemberSpec { max_requests: 0, agents_start: 0, agents_len: 0 },
        ];
        // max_posts=1, max_calls=2: writer gets 1 read (calls_left 2->1 == reserve 1), then
        // read/get is refused WITHOUT debiting the last call credit, so post STILL succeeds!
        let mut b = BoardCore::new(
            1,
            BoardMode::LocalCooperative,
            channels,
            members,
            vec![],
            vec![],
            1,
            2,
            MAX_BODY_BYTES,
        )
        .unwrap();
        assert!(!b.is_read_reserved_for_posts(0));
        assert!(matches!(b.call_read(1, 0, 0), Some(ReadResult::Ok { .. })));
        assert_eq!(b.member_state(0).calls_used, 1);
        assert!(b.is_read_reserved_for_posts(0), "post_reserve: writer at 1 call, 1 post left");
        // Refused read MUST NOT debit call credit!
        assert_eq!(b.call_read(1, 0, 0), None);
        assert_eq!(b.call_get(1, 0, 1), None);
        assert_eq!(b.member_state(0).calls_used, 1, "post_reserve: refused read burned final call");
        // Final post succeeds!
        assert!(matches!(
            b.call_post(1, 0, 0, 0, 1, (9, 9), 5),
            Some(PostResult::Fresh { .. })
        ));
        assert_eq!(b.member_state(0).calls_used, 2);
        assert_eq!(b.member_state(0).fresh_posts, 1);

        // Member 1 (pure non-writer) has reserve == 0 and uses ALL 2 calls on read/get!
        assert!(!b.is_read_reserved_for_posts(1));
        assert!(matches!(b.call_read(1, 1, 0), Some(ReadResult::Ok { visible_total: 1, .. })));
        assert!(!b.is_read_reserved_for_posts(1));
        assert!(matches!(b.call_get(1, 1, 1), Some(GetResult::Found { .. })));
        assert_eq!(b.member_state(1).calls_used, 2);

        // Close board -> read_closed_local / get_closed_local still work without mutating WAL!
        assert!(b.close(1, CloseReason::Normal));
        assert!(matches!(b.read_closed_local(1, 0), ReadResult::Ok { visible_total: 1, .. }));
        assert!(matches!(b.read_closed_local(1, 2), ReadResult::Err(BoardError::Invalid)));
        assert!(matches!(b.get_closed_local(1, 1), GetResult::Found { .. }));
    }

    #[test]
    fn board_core_rejects_inconsistent_member_max_requests() {
        let members = vec![MemberSpec { max_requests: 2, agents_start: 0, agents_len: 1 }];
        // Agent capped at 1 while member declares 2 -> must reject!
        assert!(BoardCore::new(
            1,
            BoardMode::KvmLive,
            vec![],
            members,
            vec![1],
            vec![],
            16,
            256,
            MAX_BODY_BYTES,
        )
        .is_none());
    }

    #[test]
    fn board_core_passive_channel_and_failure_retirement() {
        let channels = vec![ChannelSpec {
            from: 0,
            to_mask: 0b10,
            wake_mask: 0, // passive!
            has_allowlist: false,
            allow_start: 0,
            allow_len: 0,
        }];
        let members = vec![
            MemberSpec { max_requests: 2, agents_start: 0, agents_len: 1 },
            MemberSpec { max_requests: 2, agents_start: 1, agents_len: 1 },
        ];
        let mut b = BoardCore::new(1, BoardMode::KvmLive, channels, members, vec![2, 2], vec![], 16, 256, 65536).unwrap();
        assert!(b.grant_opening_batch(1));
        assert!(b.issue(1, 0, 1, 0));
        assert!(b.issue(1, 1, 1, 0));
        assert!(matches!(b.call_post(1, 0, 1, 0, 1, (5, 6), 8), Some(PostResult::Fresh { .. })));
        assert!(b.finish(1, 1, 1, true));
        assert!(!b.is_member_ready(1), "hidden_wake: passive channel woke reader");
        // Failure retires member 0 without advancing F and prevents Close(Normal).
        assert!(b.finish(1, 0, 1, false));
        assert!(b.member_state(0).retired);
        assert!(b.had_failure());
        assert!(!b.close(1, CloseReason::Normal));
        assert!(b.close(1, CloseReason::Failure));
    }
}
