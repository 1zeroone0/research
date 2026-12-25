//! Formally verified state machines for `lab` (Verus / `vstd`).
//!
//! 1. `RequestTable`: At-most-once requests across a boundary (Birrell & Nelson's RPC semantics,
//!    OSTEP's write-ahead log). A caller invokes; the effect happens at most once; the reply goes
//!    only to that caller. If the process stops between the two, the outcome is `Unknown` and is
//!    never retried.
//!    Proved:
//!      - Each `(caller, key)` is admitted at most once, ever.
//!      - A `Permit` binds `(caller, key, record_index)` and can settle only the exact open
//!        record matching `(permit.caller, permit.key)` at `permit.record_index()`.
//!      - A record's identity and `input` hash never change; its status only moves from `Invoked`
//!        to `Replied` or `Unknown`.
//!      - `input_matches` returns true iff `(caller, key)` exists with the exact 32-byte `input`.
//!    Trusted: `lab-primitives::journal` syncs the log before spending a `Permit`, and the disk
//!    keeps what was synced.
//!
//! 2. `PlanCore`: Sans-I/O DAG admission, resource-pool conservation, budget reservation, and
//!    fenced attempt-id state machine for plan execution (`lab-engine`).
//!    Proved:
//!      - Invariant 1 (Fenced single-commit DAG & unique AttemptId): every `Active` and
//!        `Published` node has a strictly positive `attempt < next_attempt`; all positive attempt
//!        ids across nodes are pairwise distinct; no node can be `Active` or `Published` unless
//!        its parent (if any) is already `Published`; `publish`, `reap`, and `fail` accept only
//!        the exact currently `Active` attempt id.
//!      - Invariant 2 (Exact pool & budget conservation): for all 5 pools (`VmRam`, `Claude`,
//!        `Codex`, `Agy`, `Inkling`), `allocated` equals the exact sum of demands of all `Active`
//!        nodes and never exceeds `capacity`; `budget_reserved` equals the exact sum of
//!        `max_cost_micros` of all `Active` nodes; admitting a node keeps
//!        `budget_spent + budget_reserved <= budget_cap`, and releasing an active attempt whose
//!        actual cost is within its `max_cost_micros` preserves
//!        `budget_spent + budget_reserved <= budget_cap`.
//!      - Invariant 3 (Monotone history / published & failed terminality): every transition
//!        satisfies `monotonic_plan_history` (transitive), so `specs`, `capacity`, and
//!        `budget_cap` are fixed, `next_attempt` and `budget_spent` are monotone non-decreasing,
//!        and any `Published` or `Failed` node remains immutable forever.
//!    Trusted / Environmental Assumptions:
//!      - `lab-engine` persists and fsyncs each WAL record before calling the corresponding
//!        `PlanCore` transition, and performs host reconciliation / epoch fencing / disk-floor
//!        checks outside `PlanCore`.
//!      - `PlanCore` verifies in-bounds non-self parent indices; full DAG acyclicity is checked by
//!        `PlanIndex` (Kahn's algorithm) before constructing `PlanCore`.
//!      - Actual provider/VM cost reported on completion may exceed `max_cost_micros`;
//!        `budget_spent` records exact committed spend (saturating only at `u64::MAX`) and
//!        `budget_overrun()` reports any excess above `budget_cap`.
//!
//! 3. `on`: Who may start a computer that several plans share, and when an attempt may end. What is
//!    proved of it is in `on.rs`.

pub mod board;
pub mod on;
pub use on::{start, Start};

use vstd::prelude::*;

verus! {

#[derive(Clone, Copy)]
pub enum RequestStatus {
    Invoked,
    Replied,
    Unknown,
}

#[derive(Clone, Copy)]
pub struct RequestRecord {
    pub caller: u32,
    pub key: u64,
    pub input: (u128, u128),
    pub status: RequestStatus,
}

pub open spec fn same_request(a: RequestRecord, b: RequestRecord) -> bool {
    a.caller == b.caller && a.key == b.key
}

/// Every `(caller, key)` request appears at most once.
pub open spec fn unique(s: Seq<RequestRecord>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < s.len() ==> !same_request(#[trigger] s[i], #[trigger] s[j])
}

/// What any number of steps may do to the request table: add records and settle open ones.
pub open spec fn monotonic_request_history(a: Seq<RequestRecord>, b: Seq<RequestRecord>) -> bool {
    &&& a.len() <= b.len()
    &&& forall|i: int| 0 <= i < a.len() ==> {
        &&& same_request(#[trigger] a[i], b[i])
        &&& a[i].input == b[i].input
        &&& (!(a[i].status is Invoked) ==> b[i].status == a[i].status)
    }
}

/// The right to perform one effect, once. Non-Copy, unforgeable outside `rules`, and bound
/// directly to `(caller, key, record_index)` so callers can never settle the wrong key.
pub struct Permit {
    pub caller: u32,
    pub key: u64,
    record_index: usize,
}

impl Permit {
    pub closed spec fn caller_spec(self) -> u32 {
        self.caller
    }

    pub closed spec fn key_spec(self) -> u64 {
        self.key
    }

    pub closed spec fn record_index(self) -> int {
        self.record_index as int
    }
}

pub enum Admission {
    Fresh(Permit),
    Already(usize),
}

pub struct RequestTable {
    records: Vec<RequestRecord>,
}

impl RequestTable {
    pub closed spec fn view(self) -> Seq<RequestRecord> {
        self.records@
    }

    pub open spec fn wf(self) -> bool {
        unique(self@)
    }

    pub fn new() -> (t: RequestTable)
        ensures
            t.wf(),
            t@.len() == 0,
    {
        RequestTable { records: Vec::new() }
    }

    pub fn len(&self) -> (n: usize)
        ensures
            n == self@.len(),
    {
        self.records.len()
    }

    pub fn is_empty(&self) -> (b: bool)
        ensures
            b == (self@.len() == 0),
    {
        self.records.len() == 0
    }

    pub fn get(&self, i: usize) -> (r: RequestRecord)
        requires
            i < self@.len(),
        ensures
            r == self@[i as int],
    {
        self.records[i]
    }

    /// The record index of a request, for the caller that made it and nobody else.
    pub fn find(&self, caller: u32, key: u64) -> (r: Option<usize>)
        ensures
            match r {
                Some(i) => i < self@.len()
                    && self@[i as int].caller == caller
                    && self@[i as int].key == key,
                None => forall|j: int|
                    0 <= j < self@.len() ==> !((#[trigger] self@[j]).caller == caller
                        && self@[j].key == key),
            },
    {
        let mut i = 0;
        while i < self.records.len()
            invariant
                i <= self@.len(),
                forall|j: int|
                    0 <= j < i ==> !((#[trigger] self@[j]).caller == caller && self@[j].key == key),
            decreases self@.len() - i,
        {
            if self.records[i].caller == caller && self.records[i].key == key {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// Returns true iff `(caller, key)` exists in this table with the exact same 32-byte `input`.
    pub fn input_matches(&self, caller: u32, key: u64, input: (u128, u128)) -> (ok: bool)
        requires
            self.wf(),
        ensures
            ok <==> exists|i: int|
                0 <= i < self@.len()
                    && (#[trigger] self@[i]).caller == caller
                    && self@[i].key == key
                    && self@[i].input == input,
    {
        match self.find(caller, key) {
            Some(i) => {
                let r = self.records[i];
                let eq = r.input.0 == input.0 && r.input.1 == input.1;
                proof {
                    if eq {
                        assert(self@[i as int].caller == caller);
                        assert(self@[i as int].key == key);
                        assert(self@[i as int].input == input);
                    } else {
                        assert forall|j: int|
                            0 <= j < self@.len()
                                && (#[trigger] self@[j]).caller == caller
                                && self@[j].key == key
                        implies self@[j].input != input
                        by {
                            if j != i as int {
                                if j < i as int {
                                    assert(!same_request(self@[j], self@[i as int]));
                                } else {
                                    assert(!same_request(self@[i as int], self@[j]));
                                }
                            }
                        }
                    }
                }
                eq
            }
            None => false,
        }
    }

    /// Returns true iff `permit` currently refers to an open (`Invoked`) record in this table.
    pub fn permit_is_open(&self, permit: &Permit) -> (ok: bool)
        requires
            self.wf(),
        ensures
            ok <==> (0 <= permit.record_index() < self@.len()
                && self@[permit.record_index()].caller == permit.caller_spec()
                && self@[permit.record_index()].key == permit.key_spec()
                && self@[permit.record_index()].status is Invoked),
    {
        let i = permit.record_index;
        if i >= self.records.len() {
            return false;
        }
        let r = self.records[i];
        if r.caller != permit.caller || r.key != permit.key {
            return false;
        }
        match r.status {
            RequestStatus::Invoked => true,
            _ => false,
        }
    }

    /// A request seen before is never admitted again, whatever became of it.
    pub fn invoke(&mut self, caller: u32, key: u64, input: (u128, u128)) -> (r: Admission)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_request_history(old(self)@, final(self)@),
            match r {
                Admission::Fresh(p) => {
                    &&& forall|j: int|
                        0 <= j < old(self)@.len() ==> !((#[trigger] old(self)@[j]).caller == caller
                            && old(self)@[j].key == key)
                    &&& p.caller_spec() == caller
                    &&& p.key_spec() == key
                    &&& p.record_index() == old(self)@.len()
                    &&& p.record_index() < final(self)@.len()
                    &&& final(self)@[p.record_index()].caller == caller
                    &&& final(self)@[p.record_index()].key == key
                    &&& final(self)@ == old(self)@.push(RequestRecord {
                        caller,
                        key,
                        input,
                        status: RequestStatus::Invoked,
                    })
                },
                Admission::Already(i) => {
                    &&& final(self)@ == old(self)@
                    &&& i < final(self)@.len()
                    &&& final(self)@[i as int].caller == caller
                    &&& final(self)@[i as int].key == key
                },
            },
    {
        if let Some(i) = self.find(caller, key) {
            return Admission::Already(i);
        }
        let record_index = self.records.len();
        self.records.push(RequestRecord {
            caller,
            key,
            input,
            status: RequestStatus::Invoked,
        });
        Admission::Fresh(Permit { caller, key, record_index })
    }

    fn settle_permit(&mut self, permit: Permit, to: RequestStatus) -> (done: bool)
        requires
            old(self).wf(),
            !(to is Invoked),
        ensures
            final(self).wf(),
            monotonic_request_history(old(self)@, final(self)@),
            final(self)@.len() == old(self)@.len(),
            done <==> (0 <= permit.record_index() < old(self)@.len()
                && old(self)@[permit.record_index()].caller == permit.caller_spec()
                && old(self)@[permit.record_index()].key == permit.key_spec()
                && old(self)@[permit.record_index()].status is Invoked),
            done ==> final(self)@ == old(self)@.update(
                permit.record_index(),
                RequestRecord { status: to, ..old(self)@[permit.record_index()] },
            ),
            !done ==> final(self)@ == old(self)@,
    {
        let i = permit.record_index;
        if i >= self.records.len() {
            return false;
        }
        let r = self.records[i];
        if r.caller != permit.caller || r.key != permit.key {
            return false;
        }
        self.settle(i, to)
    }

    /// Spends the permit, marking the exact bound `(permit.caller, permit.key)` record `Replied`.
    pub fn mark_replied(&mut self, permit: Permit) -> (done: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_request_history(old(self)@, final(self)@),
            final(self)@.len() == old(self)@.len(),
            done <==> (0 <= permit.record_index() < old(self)@.len()
                && old(self)@[permit.record_index()].caller == permit.caller_spec()
                && old(self)@[permit.record_index()].key == permit.key_spec()
                && old(self)@[permit.record_index()].status is Invoked),
            done ==> final(self)@ == old(self)@.update(
                permit.record_index(),
                RequestRecord {
                    status: RequestStatus::Replied,
                    ..old(self)@[permit.record_index()]
                },
            ),
            !done ==> final(self)@ == old(self)@,
    {
        self.settle_permit(permit, RequestStatus::Replied)
    }

    /// Spends the permit, marking the exact bound `(permit.caller, permit.key)` record `Unknown`.
    pub fn mark_unknown(&mut self, permit: Permit) -> (done: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_request_history(old(self)@, final(self)@),
            final(self)@.len() == old(self)@.len(),
            done <==> (0 <= permit.record_index() < old(self)@.len()
                && old(self)@[permit.record_index()].caller == permit.caller_spec()
                && old(self)@[permit.record_index()].key == permit.key_spec()
                && old(self)@[permit.record_index()].status is Invoked),
            done ==> final(self)@ == old(self)@.update(
                permit.record_index(),
                RequestRecord {
                    status: RequestStatus::Unknown,
                    ..old(self)@[permit.record_index()]
                },
            ),
            !done ==> final(self)@ == old(self)@,
    {
        self.settle_permit(permit, RequestStatus::Unknown)
    }

    fn settle(&mut self, i: usize, to: RequestStatus) -> (done: bool)
        requires
            old(self).wf(),
            !(to is Invoked),
        ensures
            final(self).wf(),
            monotonic_request_history(old(self)@, final(self)@),
            final(self)@.len() == old(self)@.len(),
            done ==> i < final(self)@.len()
                && old(self)@[i as int].status is Invoked
                && final(self)@ == old(self)@.update(
                    i as int,
                    RequestRecord { status: to, ..old(self)@[i as int] },
                ),
            !done ==> final(self)@ == old(self)@
                && (i >= old(self)@.len() || !(old(self)@[i as int].status is Invoked)),
    {
        if i >= self.records.len() {
            return false;
        }
        let r = self.records[i];
        match r.status {
            RequestStatus::Invoked => {
                self.records.set(
                    i,
                    RequestRecord {
                        caller: r.caller,
                        key: r.key,
                        input: r.input,
                        status: to,
                    },
                );
                true
            }
            _ => false,
        }
    }

    /// After a restart: whatever was open may have happened. Nothing is performed again.
    pub fn recover(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_request_history(old(self)@, final(self)@),
            final(self)@.len() == old(self)@.len(),
            forall|i: int|
                0 <= i < final(self)@.len() ==> #[trigger] final(self)@[i] == (
                    if old(self)@[i].status is Invoked {
                        RequestRecord { status: RequestStatus::Unknown, ..old(self)@[i] }
                    } else {
                        old(self)@[i]
                    }
                ),
    {
        let ghost start = self@;
        let mut i = 0;
        while i < self.records.len()
            invariant
                i <= self@.len(),
                self.wf(),
                monotonic_request_history(start, self@),
                self@.len() == start.len(),
                forall|j: int|
                    0 <= j < i ==> #[trigger] self@[j] == (
                        if start[j].status is Invoked {
                            RequestRecord { status: RequestStatus::Unknown, ..start[j] }
                        } else {
                            start[j]
                        }
                    ),
                forall|j: int| i <= j < start.len() ==> #[trigger] self@[j] == start[j],
            decreases self@.len() - i,
        {
            let _ = self.settle(i, RequestStatus::Unknown);
            i += 1;
        }
    }

    /// Replaying the log: settles an open request to `Replied`.
    pub fn replay_reply(&mut self, caller: u32, key: u64) -> (done: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_request_history(old(self)@, final(self)@),
            done ==> exists|i: int|
                0 <= i < old(self)@.len()
                    && (#[trigger] old(self)@[i]).caller == caller
                    && old(self)@[i].key == key
                    && old(self)@[i].status is Invoked
                    && final(self)@ == old(self)@.update(
                        i,
                        RequestRecord { status: RequestStatus::Replied, ..old(self)@[i] },
                    ),
            !done ==> final(self)@ == old(self)@ && forall|i: int|
                0 <= i < old(self)@.len()
                    && (#[trigger] old(self)@[i]).caller == caller
                    && old(self)@[i].key == key ==> !(old(self)@[i].status is Invoked),
    {
        match self.find(caller, key) {
            Some(i) => self.settle(i, RequestStatus::Replied),
            None => false,
        }
    }
}

/// Steps compose: whatever holds between neighbours holds across any request history.
pub proof fn monotonic_request_history_transitive(
    a: Seq<RequestRecord>,
    b: Seq<RequestRecord>,
    c: Seq<RequestRecord>,
)
    requires
        monotonic_request_history(a, b),
        monotonic_request_history(b, c),
    ensures
        monotonic_request_history(a, c),
{
    assert forall|i: int| 0 <= i < a.len() implies {
        &&& same_request(#[trigger] a[i], c[i])
        &&& a[i].input == c[i].input
        &&& (!(a[i].status is Invoked) ==> c[i].status == a[i].status)
    } by {
        assert(same_request(a[i], b[i]));
        assert(same_request(b[i], c[i]));
    }
}

// ============================================================================
// PlanCore: Sans-I/O DAG admission, pool & budget conservation, fenced attempts
// ============================================================================

fn checked_add_u64(a: u64, b: u64) -> (r: Option<u64>)
    ensures
        match r {
            Some(s) => s as nat == a as nat + b as nat,
            None => a as nat + b as nat > u64::MAX as nat,
        },
{
    if a <= u64::MAX - b {
        Some(a + b)
    } else {
        None
    }
}

pub open spec fn saturating_add_u64_spec(a: u64, b: u64) -> u64 {
    if a as nat + b as nat <= u64::MAX as nat {
        (a + b) as u64
    } else {
        u64::MAX
    }
}

fn saturating_add_u64(a: u64, b: u64) -> (r: u64)
    ensures
        r == saturating_add_u64_spec(a, b),
        a as nat + b as nat <= u64::MAX as nat ==> r as nat == a as nat + b as nat,
        a as nat + b as nat > u64::MAX as nat ==> r == u64::MAX,
        r >= a && r >= b,
{
    if a <= u64::MAX - b {
        a + b
    } else {
        u64::MAX
    }
}

#[derive(Clone, Copy)]
pub enum Pool {
    VmRam,
    Claude,
    Codex,
    Agy,
    Inkling,
}

#[derive(Clone, Copy)]
pub struct PoolCounts {
    pub vm_ram: u64,
    pub claude: u64,
    pub codex: u64,
    pub agy: u64,
    pub inkling: u64,
}

impl PoolCounts {
    pub open spec fn for_pool(self, p: Pool) -> u64 {
        match p {
            Pool::VmRam => self.vm_ram,
            Pool::Claude => self.claude,
            Pool::Codex => self.codex,
            Pool::Agy => self.agy,
            Pool::Inkling => self.inkling,
        }
    }

    pub fn zero() -> (z: PoolCounts)
        ensures
            z.vm_ram == 0,
            z.claude == 0,
            z.codex == 0,
            z.agy == 0,
            z.inkling == 0,
    {
        PoolCounts { vm_ram: 0, claude: 0, codex: 0, agy: 0, inkling: 0 }
    }

    pub fn get(&self, p: Pool) -> (v: u64)
        ensures
            v == self.for_pool(p),
    {
        match p {
            Pool::VmRam => self.vm_ram,
            Pool::Claude => self.claude,
            Pool::Codex => self.codex,
            Pool::Agy => self.agy,
            Pool::Inkling => self.inkling,
        }
    }
}

#[derive(Clone, Copy)]
pub struct PoolFlags {
    pub vm_ram: bool,
    pub claude: bool,
    pub codex: bool,
    pub agy: bool,
    pub inkling: bool,
}

impl PoolFlags {
    pub open spec fn for_pool(self, p: Pool) -> bool {
        match p {
            Pool::VmRam => self.vm_ram,
            Pool::Claude => self.claude,
            Pool::Codex => self.codex,
            Pool::Agy => self.agy,
            Pool::Inkling => self.inkling,
        }
    }

    pub fn none() -> (f: PoolFlags)
        ensures
            !f.vm_ram && !f.claude && !f.codex && !f.agy && !f.inkling,
    {
        PoolFlags { vm_ram: false, claude: false, codex: false, agy: false, inkling: false }
    }

    pub fn get(&self, p: Pool) -> (v: bool)
        ensures
            v == self.for_pool(p),
    {
        match p {
            Pool::VmRam => self.vm_ram,
            Pool::Claude => self.claude,
            Pool::Codex => self.codex,
            Pool::Agy => self.agy,
            Pool::Inkling => self.inkling,
        }
    }

    pub fn set(&mut self, p: Pool, val: bool)
        ensures
            final(self).vm_ram == (if p is VmRam { val } else { old(self).vm_ram }),
            final(self).claude == (if p is Claude { val } else { old(self).claude }),
            final(self).codex == (if p is Codex { val } else { old(self).codex }),
            final(self).agy == (if p is Agy { val } else { old(self).agy }),
            final(self).inkling == (if p is Inkling { val } else { old(self).inkling }),
    {
        match p {
            Pool::VmRam => self.vm_ram = val,
            Pool::Claude => self.claude = val,
            Pool::Codex => self.codex = val,
            Pool::Agy => self.agy = val,
            Pool::Inkling => self.inkling = val,
        }
    }
}

#[derive(Clone, Copy)]
pub struct NodeSpec {
    pub parent: Option<usize>,
    pub demands: PoolCounts,
    pub max_cost_micros: u64,
}

#[derive(Clone, Copy)]
pub enum NodeState {
    Pending,
    Active { attempt: u64 },
    Published { attempt: u64 },
    Failed { last_attempt: u64 },
}

pub open spec fn is_pending(s: NodeState) -> bool {
    match s {
        NodeState::Pending => true,
        _ => false,
    }
}

pub open spec fn is_active(s: NodeState) -> bool {
    match s {
        NodeState::Active { .. } => true,
        _ => false,
    }
}

pub open spec fn is_published(s: NodeState) -> bool {
    match s {
        NodeState::Published { .. } => true,
        _ => false,
    }
}

pub open spec fn is_failed(s: NodeState) -> bool {
    match s {
        NodeState::Failed { .. } => true,
        _ => false,
    }
}

pub open spec fn attempt_of(s: NodeState) -> u64 {
    match s {
        NodeState::Pending => 0,
        NodeState::Active { attempt } => attempt,
        NodeState::Published { attempt } => attempt,
        NodeState::Failed { last_attempt } => last_attempt,
    }
}

pub open spec fn active_pool_demand(spec: NodeSpec, state: NodeState, p: Pool) -> nat {
    if is_active(state) {
        spec.demands.for_pool(p) as nat
    } else {
        0
    }
}

pub open spec fn sum_active_pool_prefix(
    specs: Seq<NodeSpec>,
    states: Seq<NodeState>,
    p: Pool,
    n: int,
) -> nat
    decreases n,
{
    if n <= 0 {
        0
    } else {
        sum_active_pool_prefix(specs, states, p, n - 1)
            + active_pool_demand(specs[n - 1], states[n - 1], p)
    }
}

pub open spec fn sum_active_pool(specs: Seq<NodeSpec>, states: Seq<NodeState>, p: Pool) -> nat {
    sum_active_pool_prefix(specs, states, p, specs.len() as int)
}

pub open spec fn active_budget_demand(spec: NodeSpec, state: NodeState) -> nat {
    if is_active(state) {
        spec.max_cost_micros as nat
    } else {
        0
    }
}

pub open spec fn sum_active_budget_prefix(
    specs: Seq<NodeSpec>,
    states: Seq<NodeState>,
    n: int,
) -> nat
    decreases n,
{
    if n <= 0 {
        0
    } else {
        sum_active_budget_prefix(specs, states, n - 1)
            + active_budget_demand(specs[n - 1], states[n - 1])
    }
}

pub open spec fn sum_active_budget(specs: Seq<NodeSpec>, states: Seq<NodeState>) -> nat {
    sum_active_budget_prefix(specs, states, specs.len() as int)
}

proof fn lemma_sum_pool_zero(specs: Seq<NodeSpec>, states: Seq<NodeState>, p: Pool, n: int)
    requires
        0 <= n <= specs.len(),
        states.len() == specs.len(),
        forall|i: int| 0 <= i < n ==> !is_active(#[trigger] states[i]),
    ensures
        sum_active_pool_prefix(specs, states, p, n) == 0,
    decreases n,
{
    if n > 0 {
        lemma_sum_pool_zero(specs, states, p, n - 1);
    }
}

proof fn lemma_sum_budget_zero(specs: Seq<NodeSpec>, states: Seq<NodeState>, n: int)
    requires
        0 <= n <= specs.len(),
        states.len() == specs.len(),
        forall|i: int| 0 <= i < n ==> !is_active(#[trigger] states[i]),
    ensures
        sum_active_budget_prefix(specs, states, n) == 0,
    decreases n,
{
    if n > 0 {
        lemma_sum_budget_zero(specs, states, n - 1);
    }
}

proof fn lemma_sum_pool_update(
    specs: Seq<NodeSpec>,
    states: Seq<NodeState>,
    p: Pool,
    idx: int,
    new_state: NodeState,
    n: int,
)
    requires
        0 <= n <= specs.len(),
        states.len() == specs.len(),
        0 <= idx < specs.len(),
    ensures
        n <= idx ==> sum_active_pool_prefix(specs, states.update(idx, new_state), p, n)
            == sum_active_pool_prefix(specs, states, p, n),
        idx < n ==> sum_active_pool_prefix(specs, states.update(idx, new_state), p, n)
            + active_pool_demand(specs[idx], states[idx], p)
            == sum_active_pool_prefix(specs, states, p, n)
            + active_pool_demand(specs[idx], new_state, p),
    decreases n,
{
    if n > 0 {
        lemma_sum_pool_update(specs, states, p, idx, new_state, n - 1);
    }
}

proof fn lemma_sum_budget_update(
    specs: Seq<NodeSpec>,
    states: Seq<NodeState>,
    idx: int,
    new_state: NodeState,
    n: int,
)
    requires
        0 <= n <= specs.len(),
        states.len() == specs.len(),
        0 <= idx < specs.len(),
    ensures
        n <= idx ==> sum_active_budget_prefix(specs, states.update(idx, new_state), n)
            == sum_active_budget_prefix(specs, states, n),
        idx < n ==> sum_active_budget_prefix(specs, states.update(idx, new_state), n)
            + active_budget_demand(specs[idx], states[idx])
            == sum_active_budget_prefix(specs, states, n)
            + active_budget_demand(specs[idx], new_state),
    decreases n,
{
    if n > 0 {
        lemma_sum_budget_update(specs, states, idx, new_state, n - 1);
    }
}

proof fn lemma_update_all_pools(
    specs: Seq<NodeSpec>,
    states: Seq<NodeState>,
    idx: int,
    new_state: NodeState,
)
    requires
        states.len() == specs.len(),
        0 <= idx < specs.len(),
    ensures
        sum_active_pool(specs, states.update(idx, new_state), Pool::VmRam)
            + active_pool_demand(specs[idx], states[idx], Pool::VmRam)
            == sum_active_pool(specs, states, Pool::VmRam)
            + active_pool_demand(specs[idx], new_state, Pool::VmRam),
        sum_active_pool(specs, states.update(idx, new_state), Pool::Claude)
            + active_pool_demand(specs[idx], states[idx], Pool::Claude)
            == sum_active_pool(specs, states, Pool::Claude)
            + active_pool_demand(specs[idx], new_state, Pool::Claude),
        sum_active_pool(specs, states.update(idx, new_state), Pool::Codex)
            + active_pool_demand(specs[idx], states[idx], Pool::Codex)
            == sum_active_pool(specs, states, Pool::Codex)
            + active_pool_demand(specs[idx], new_state, Pool::Codex),
        sum_active_pool(specs, states.update(idx, new_state), Pool::Agy)
            + active_pool_demand(specs[idx], states[idx], Pool::Agy)
            == sum_active_pool(specs, states, Pool::Agy)
            + active_pool_demand(specs[idx], new_state, Pool::Agy),
        sum_active_pool(specs, states.update(idx, new_state), Pool::Inkling)
            + active_pool_demand(specs[idx], states[idx], Pool::Inkling)
            == sum_active_pool(specs, states, Pool::Inkling)
            + active_pool_demand(specs[idx], new_state, Pool::Inkling),
{
    let n = specs.len() as int;
    lemma_sum_pool_update(specs, states, Pool::VmRam, idx, new_state, n);
    lemma_sum_pool_update(specs, states, Pool::Claude, idx, new_state, n);
    lemma_sum_pool_update(specs, states, Pool::Codex, idx, new_state, n);
    lemma_sum_pool_update(specs, states, Pool::Agy, idx, new_state, n);
    lemma_sum_pool_update(specs, states, Pool::Inkling, idx, new_state, n);
}

pub ghost struct PlanCoreView {
    pub specs: Seq<NodeSpec>,
    pub states: Seq<NodeState>,
    pub capacity: PoolCounts,
    pub allocated: PoolCounts,
    pub paused: PoolFlags,
    pub next_attempt: u64,
    pub budget_cap: u64,
    pub budget_spent: u64,
    pub budget_reserved: u64,
}

pub open spec fn valid_specs(specs: Seq<NodeSpec>) -> bool {
    forall|i: int| 0 <= i < specs.len() ==>
        match (#[trigger] specs[i]).parent {
            Some(p) => (p as int) < specs.len() && (p as int) != i,
            None => true,
        }
}

/// Published & failed terminality, fixed specs/capacity/cap, and monotone attempt / spend across any history.
pub open spec fn monotonic_plan_history(a: PlanCoreView, b: PlanCoreView) -> bool {
    &&& a.specs == b.specs
    &&& a.capacity == b.capacity
    &&& a.states.len() == b.states.len()
    &&& a.next_attempt <= b.next_attempt
    &&& a.budget_cap == b.budget_cap
    &&& a.budget_spent <= b.budget_spent
    &&& forall|i: int| 0 <= i < a.states.len() && is_published(#[trigger] a.states[i]) ==>
        b.states[i] == a.states[i]
    &&& forall|i: int| 0 <= i < a.states.len() && is_failed(#[trigger] a.states[i]) ==>
        b.states[i] == a.states[i]
}

pub proof fn monotonic_plan_history_transitive(
    a: PlanCoreView,
    b: PlanCoreView,
    c: PlanCoreView,
)
    requires
        monotonic_plan_history(a, b),
        monotonic_plan_history(b, c),
    ensures
        monotonic_plan_history(a, c),
{
    assert forall|i: int| 0 <= i < a.states.len() && is_published(#[trigger] a.states[i]) implies
        c.states[i] == a.states[i]
    by {
        assert(b.states[i] == a.states[i]);
        assert(is_published(b.states[i]));
        assert(c.states[i] == b.states[i]);
    }
    assert forall|i: int| 0 <= i < a.states.len() && is_failed(#[trigger] a.states[i]) implies
        c.states[i] == a.states[i]
    by {
        assert(b.states[i] == a.states[i]);
        assert(is_failed(b.states[i]));
        assert(c.states[i] == b.states[i]);
    }
}

/// Pure Sans-I/O DAG admission, resource-pool, budget, and attempt-fencing state machine.
pub struct PlanCore {
    specs: Vec<NodeSpec>,
    states: Vec<NodeState>,
    capacity: PoolCounts,
    allocated: PoolCounts,
    paused: PoolFlags,
    next_attempt: u64,
    budget_cap: u64,
    budget_spent: u64,
    budget_reserved: u64,
}

impl PlanCore {
    pub closed spec fn view(self) -> PlanCoreView {
        PlanCoreView {
            specs: self.specs@,
            states: self.states@,
            capacity: self.capacity,
            allocated: self.allocated,
            paused: self.paused,
            next_attempt: self.next_attempt,
            budget_cap: self.budget_cap,
            budget_spent: self.budget_spent,
            budget_reserved: self.budget_reserved,
        }
    }

    pub open spec fn pool_conserved(self, p: Pool) -> bool {
        &&& self@.allocated.for_pool(p) as nat == sum_active_pool(self@.specs, self@.states, p)
        &&& self@.allocated.for_pool(p) <= self@.capacity.for_pool(p)
    }

    pub open spec fn wf(self) -> bool {
        let v = self@;
        &&& v.states.len() == v.specs.len()
        &&& v.next_attempt >= 1
        &&& valid_specs(v.specs)
        &&& forall|i: int| 0 <= i < v.states.len() ==> {
            let s = #[trigger] v.states[i];
            match s {
                NodeState::Pending => true,
                NodeState::Active { attempt } => 1 <= attempt && attempt < v.next_attempt,
                NodeState::Published { attempt } => 1 <= attempt && attempt < v.next_attempt,
                NodeState::Failed { last_attempt } => last_attempt < v.next_attempt,
            }
        }
        &&& forall|i: int, j: int| 0 <= i < j < v.states.len() ==>
            attempt_of(#[trigger] v.states[i]) > 0 && attempt_of(#[trigger] v.states[j]) > 0
                ==> attempt_of(v.states[i]) != attempt_of(v.states[j])
        &&& forall|i: int| 0 <= i < v.specs.len() ==>
            (is_active(v.states[i]) || is_published(v.states[i])) ==>
            match (#[trigger] v.specs[i]).parent {
                Some(p) => is_published(v.states[p as int]),
                None => true,
            }
        &&& self.pool_conserved(Pool::VmRam)
        &&& self.pool_conserved(Pool::Claude)
        &&& self.pool_conserved(Pool::Codex)
        &&& self.pool_conserved(Pool::Agy)
        &&& self.pool_conserved(Pool::Inkling)
        &&& v.budget_reserved as nat == sum_active_budget(v.specs, v.states)
    }

    pub open spec fn pool_admissible(self, node: int, p: Pool) -> bool {
        let d = self@.specs[node].demands.for_pool(p);
        &&& (d == 0 || !self@.paused.for_pool(p))
        &&& (self@.allocated.for_pool(p) as nat) + (d as nat) <= (self@.capacity.for_pool(p) as nat)
    }

    pub open spec fn admissible(self, node: int) -> bool {
        &&& 0 <= node < self@.specs.len()
        &&& is_pending(self@.states[node])
        &&& match self@.specs[node].parent {
            Some(p) => is_published(self@.states[p as int]),
            None => true,
        }
        &&& self@.next_attempt < u64::MAX
        &&& self.pool_admissible(node, Pool::VmRam)
        &&& self.pool_admissible(node, Pool::Claude)
        &&& self.pool_admissible(node, Pool::Codex)
        &&& self.pool_admissible(node, Pool::Agy)
        &&& self.pool_admissible(node, Pool::Inkling)
        &&& (self@.budget_spent as nat) + (self@.budget_reserved as nat)
            + (self@.specs[node].max_cost_micros as nat) <= (self@.budget_cap as nat)
    }

    pub fn new(specs: Vec<NodeSpec>, capacity: PoolCounts, budget_cap: u64) -> (res: Option<PlanCore>)
        ensures
            (res is Some) <==> valid_specs(specs@),
            match res {
                Some(c) => {
                    &&& c.wf()
                    &&& c@.specs == specs@
                    &&& c@.capacity == capacity
                    &&& c@.budget_cap == budget_cap
                    &&& c@.budget_spent == 0
                    &&& c@.budget_reserved == 0
                    &&& c@.next_attempt == 1
                    &&& !c@.paused.vm_ram && !c@.paused.claude && !c@.paused.codex
                        && !c@.paused.agy && !c@.paused.inkling
                    &&& forall|i: int| 0 <= i < c@.states.len() ==> is_pending(#[trigger] c@.states[i])
                },
                None => !valid_specs(specs@),
            },
    {
        let n = specs.len();
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n,
                n == specs@.len(),
                forall|j: int| 0 <= j < i ==> match (#[trigger] specs@[j]).parent {
                    Some(p) => (p as int) < n && (p as int) != j,
                    None => true,
                },
            decreases n - i,
        {
            if let Some(p) = specs[i].parent {
                if p >= n || p == i {
                    proof {
                        assert(specs@[i as int].parent == Some(p));
                        assert(!valid_specs(specs@));
                    }
                    return None;
                }
            }
            i += 1;
        }
        let mut states: Vec<NodeState> = Vec::new();
        let mut k: usize = 0;
        while k < n
            invariant
                k <= n,
                states@.len() == k,
                forall|j: int| 0 <= j < k ==> #[trigger] states@[j] == NodeState::Pending,
            decreases n - k,
        {
            states.push(NodeState::Pending);
            k += 1;
        }
        proof {
            assert forall|j: int| 0 <= j < n implies !is_active(#[trigger] states@[j]) by {
                assert(states@[j] == NodeState::Pending);
            }
            lemma_sum_pool_zero(specs@, states@, Pool::VmRam, n as int);
            lemma_sum_pool_zero(specs@, states@, Pool::Claude, n as int);
            lemma_sum_pool_zero(specs@, states@, Pool::Codex, n as int);
            lemma_sum_pool_zero(specs@, states@, Pool::Agy, n as int);
            lemma_sum_pool_zero(specs@, states@, Pool::Inkling, n as int);
            lemma_sum_budget_zero(specs@, states@, n as int);
        }
        Some(PlanCore {
            specs,
            states,
            capacity,
            allocated: PoolCounts::zero(),
            paused: PoolFlags::none(),
            next_attempt: 1,
            budget_cap,
            budget_spent: 0,
            budget_reserved: 0,
        })
    }

    fn pool_fits(&self, d: u64, p: Pool) -> (ok: bool)
        ensures
            ok <==> ((d == 0 || !self@.paused.for_pool(p))
                && (self@.allocated.for_pool(p) as nat) + (d as nat) <= (self@.capacity.for_pool(p) as nat)),
    {
        if d > 0 && self.paused.get(p) {
            return false;
        }
        match checked_add_u64(self.allocated.get(p), d) {
            Some(total) => total <= self.capacity.get(p),
            None => false,
        }
    }

    fn budget_fits(&self, max_cost: u64) -> (ok: bool)
        ensures
            ok <==> (self@.budget_spent as nat) + (self@.budget_reserved as nat)
                + (max_cost as nat) <= (self@.budget_cap as nat),
    {
        match checked_add_u64(self.budget_spent, self.budget_reserved) {
            Some(used) => match checked_add_u64(used, max_cost) {
                Some(total) => total <= self.budget_cap,
                None => false,
            },
            None => false,
        }
    }

    pub fn can_admit(&self, node: usize) -> (ok: bool)
        requires
            self.wf(),
        ensures
            ok <==> self.admissible(node as int),
    {
        if node >= self.specs.len() {
            return false;
        }
        match self.states[node] {
            NodeState::Pending => {}
            _ => return false,
        }
        let spec = self.specs[node];
        proof { assert(self@.specs[node as int] == spec); }
        if let Some(p) = spec.parent {
            match self.states[p] {
                NodeState::Published { .. } => {}
                _ => return false,
            }
        }
        if self.next_attempt == u64::MAX {
            return false;
        }
        if !self.pool_fits(spec.demands.vm_ram, Pool::VmRam) { return false; }
        if !self.pool_fits(spec.demands.claude, Pool::Claude) { return false; }
        if !self.pool_fits(spec.demands.codex, Pool::Codex) { return false; }
        if !self.pool_fits(spec.demands.agy, Pool::Agy) { return false; }
        if !self.pool_fits(spec.demands.inkling, Pool::Inkling) { return false; }
        self.budget_fits(spec.max_cost_micros)
    }

    pub fn admit(&mut self, node: usize) -> (res: Option<u64>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_plan_history(old(self)@, final(self)@),
            (res is Some) <==> old(self).admissible(node as int),
            (res is None) ==> final(self)@ == old(self)@,
            final(self)@.budget_spent == old(self)@.budget_spent,
            final(self)@.paused == old(self)@.paused,
            match res {
                Some(a) => {
                    &&& a == old(self)@.next_attempt
                    &&& final(self)@.next_attempt == old(self)@.next_attempt + 1
                    &&& final(self)@.states == old(self)@.states.update(node as int, NodeState::Active { attempt: a })
                    &&& (final(self)@.budget_spent as nat) + (final(self)@.budget_reserved as nat)
                        <= (final(self)@.budget_cap as nat)
                },
                None => true,
            },
    {
        if !self.can_admit(node) {
            return None;
        }
        let spec = self.specs[node];
        let attempt = self.next_attempt;
        let new_state = NodeState::Active { attempt };
        let ghost old_view = self@;
        proof {
            lemma_update_all_pools(self.specs@, self.states@, node as int, new_state);
            lemma_sum_budget_update(self.specs@, self.states@, node as int, new_state, self.specs@.len() as int);
        }
        self.states.set(node, new_state);
        self.allocated = PoolCounts {
            vm_ram: self.allocated.vm_ram + spec.demands.vm_ram,
            claude: self.allocated.claude + spec.demands.claude,
            codex: self.allocated.codex + spec.demands.codex,
            agy: self.allocated.agy + spec.demands.agy,
            inkling: self.allocated.inkling + spec.demands.inkling,
        };
        self.budget_reserved = self.budget_reserved + spec.max_cost_micros;
        self.next_attempt = attempt + 1;
        proof {
            assert forall|i: int| 0 <= i < self@.states.len() implies {
                let s = #[trigger] self@.states[i];
                match s {
                    NodeState::Pending => true,
                    NodeState::Active { attempt: a } => 1 <= a && a < self@.next_attempt,
                    NodeState::Published { attempt: a } => 1 <= a && a < self@.next_attempt,
                    NodeState::Failed { last_attempt } => last_attempt < self@.next_attempt,
                }
            } by {
                if i != node as int {
                    assert(self@.states[i] == old_view.states[i]);
                }
            }
            assert forall|i: int| 0 <= i < self@.specs.len()
                && (is_active(self@.states[i]) || is_published(self@.states[i]))
            implies
                match (#[trigger] self@.specs[i]).parent {
                    Some(p) => is_published(self@.states[p as int]),
                    None => true,
                }
            by {
                if let Some(p) = self@.specs[i].parent {
                    assert(old_view.specs[i] == self@.specs[i]);
                    if i == node as int {
                        assert(p as int != node as int);
                        assert(is_published(old_view.states[p as int]));
                    } else {
                        assert(self@.states[i] == old_view.states[i]);
                        assert(is_published(old_view.states[p as int]));
                        assert(p as int != node as int);
                    }
                }
            }
            assert forall|i: int, j: int| 0 <= i < j < self@.states.len()
                && attempt_of(#[trigger] self@.states[i]) > 0
                && attempt_of(#[trigger] self@.states[j]) > 0
            implies
                attempt_of(self@.states[i]) != attempt_of(self@.states[j])
            by {
                if i == node as int {
                    assert(self@.states[j] == old_view.states[j]);
                    assert(attempt_of(old_view.states[j]) < old_view.next_attempt);
                } else if j == node as int {
                    assert(self@.states[i] == old_view.states[i]);
                    assert(attempt_of(old_view.states[i]) < old_view.next_attempt);
                } else {
                    assert(self@.states[i] == old_view.states[i]);
                    assert(self@.states[j] == old_view.states[j]);
                }
            }
        }
        Some(attempt)
    }

    fn release_active(
        &mut self,
        node: usize,
        attempt: u64,
        next_state: NodeState,
        spent_cost_micros: u64,
    ) -> (done: bool)
        requires
            old(self).wf(),
            !is_active(next_state),
            attempt_of(next_state) == 0 || attempt_of(next_state) == attempt,
            is_published(next_state) ==> attempt_of(next_state) == attempt,
        ensures
            final(self).wf(),
            monotonic_plan_history(old(self)@, final(self)@),
            done <==> (node < old(self)@.states.len()
                && old(self)@.states[node as int] == (NodeState::Active { attempt })),
            !done ==> final(self)@ == old(self)@,
            final(self)@.paused == old(self)@.paused,
            done ==> {
                &&& final(self)@.states == old(self)@.states.update(node as int, next_state)
                &&& final(self)@.next_attempt == old(self)@.next_attempt
                &&& final(self)@.budget_spent == saturating_add_u64_spec(old(self)@.budget_spent, spent_cost_micros)
            },
            done && spent_cost_micros <= old(self)@.specs[node as int].max_cost_micros
                && (old(self)@.budget_spent as nat) + (old(self)@.budget_reserved as nat)
                    <= (old(self)@.budget_cap as nat)
                ==> (final(self)@.budget_spent as nat) + (final(self)@.budget_reserved as nat)
                    <= (final(self)@.budget_cap as nat),
    {
        if node >= self.specs.len() {
            return false;
        }
        match self.states[node] {
            NodeState::Active { attempt: a } => {
                if a != attempt {
                    return false;
                }
            }
            _ => return false,
        }
        let spec = self.specs[node];
        let ghost old_view = self@;
        proof {
            lemma_update_all_pools(self.specs@, self.states@, node as int, next_state);
            lemma_sum_budget_update(self.specs@, self.states@, node as int, next_state, self.specs@.len() as int);
        }
        self.states.set(node, next_state);
        self.allocated = PoolCounts {
            vm_ram: self.allocated.vm_ram - spec.demands.vm_ram,
            claude: self.allocated.claude - spec.demands.claude,
            codex: self.allocated.codex - spec.demands.codex,
            agy: self.allocated.agy - spec.demands.agy,
            inkling: self.allocated.inkling - spec.demands.inkling,
        };
        self.budget_reserved = self.budget_reserved - spec.max_cost_micros;
        self.budget_spent = saturating_add_u64(self.budget_spent, spent_cost_micros);
        proof {
            assert(1 <= attempt && attempt < old_view.next_attempt) by {
                assert(old_view.states[node as int] == (NodeState::Active { attempt }));
            }
            assert forall|i: int| 0 <= i < self@.states.len() implies {
                let s = #[trigger] self@.states[i];
                match s {
                    NodeState::Pending => true,
                    NodeState::Active { attempt: a } => 1 <= a && a < self@.next_attempt,
                    NodeState::Published { attempt: a } => 1 <= a && a < self@.next_attempt,
                    NodeState::Failed { last_attempt } => last_attempt < self@.next_attempt,
                }
            } by {
                if i != node as int {
                    assert(self@.states[i] == old_view.states[i]);
                }
            }
            assert forall|i: int| 0 <= i < self@.specs.len()
                && (is_active(self@.states[i]) || is_published(self@.states[i]))
            implies
                match (#[trigger] self@.specs[i]).parent {
                    Some(p) => is_published(self@.states[p as int]),
                    None => true,
                }
            by {
                if let Some(p) = self@.specs[i].parent {
                    assert(old_view.specs[i] == self@.specs[i]);
                    if i == node as int {
                        assert(is_active(old_view.states[node as int]));
                        assert(p as int != node as int);
                        assert(is_published(old_view.states[p as int]));
                    } else {
                        assert(self@.states[i] == old_view.states[i]);
                        assert(is_published(old_view.states[p as int]));
                        assert(p as int != node as int);
                    }
                }
            }
            assert forall|i: int, j: int| 0 <= i < j < self@.states.len()
                && attempt_of(#[trigger] self@.states[i]) > 0
                && attempt_of(#[trigger] self@.states[j]) > 0
            implies
                attempt_of(self@.states[i]) != attempt_of(self@.states[j])
            by {
                if i == node as int {
                    assert(attempt_of(self@.states[i]) == attempt_of(old_view.states[node as int]));
                    assert(self@.states[j] == old_view.states[j]);
                } else if j == node as int {
                    assert(attempt_of(self@.states[j]) == attempt_of(old_view.states[node as int]));
                    assert(self@.states[i] == old_view.states[i]);
                } else {
                    assert(self@.states[i] == old_view.states[i]);
                    assert(self@.states[j] == old_view.states[j]);
                }
            }
        }
        true
    }

    pub fn publish(&mut self, node: usize, attempt: u64, actual_cost_micros: u64) -> (done: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_plan_history(old(self)@, final(self)@),
            done <==> (node < old(self)@.states.len()
                && old(self)@.states[node as int] == (NodeState::Active { attempt })),
            !done ==> final(self)@ == old(self)@,
            final(self)@.paused == old(self)@.paused,
            done ==> {
                &&& final(self)@.states == old(self)@.states.update(node as int, NodeState::Published { attempt })
                &&& final(self)@.next_attempt == old(self)@.next_attempt
                &&& final(self)@.budget_spent == saturating_add_u64_spec(old(self)@.budget_spent, actual_cost_micros)
            },
            done && actual_cost_micros <= old(self)@.specs[node as int].max_cost_micros
                && (old(self)@.budget_spent as nat) + (old(self)@.budget_reserved as nat)
                    <= (old(self)@.budget_cap as nat)
                ==> (final(self)@.budget_spent as nat) + (final(self)@.budget_reserved as nat)
                    <= (final(self)@.budget_cap as nat),
    {
        self.release_active(node, attempt, NodeState::Published { attempt }, actual_cost_micros)
    }

    pub fn reap(&mut self, node: usize, attempt: u64, spent_cost_micros: u64) -> (done: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_plan_history(old(self)@, final(self)@),
            done <==> (node < old(self)@.states.len()
                && old(self)@.states[node as int] == (NodeState::Active { attempt })),
            !done ==> final(self)@ == old(self)@,
            final(self)@.paused == old(self)@.paused,
            done ==> {
                &&& final(self)@.states == old(self)@.states.update(node as int, NodeState::Pending)
                &&& final(self)@.next_attempt == old(self)@.next_attempt
                &&& final(self)@.budget_spent == saturating_add_u64_spec(old(self)@.budget_spent, spent_cost_micros)
            },
            done && spent_cost_micros <= old(self)@.specs[node as int].max_cost_micros
                && (old(self)@.budget_spent as nat) + (old(self)@.budget_reserved as nat)
                    <= (old(self)@.budget_cap as nat)
                ==> (final(self)@.budget_spent as nat) + (final(self)@.budget_reserved as nat)
                    <= (final(self)@.budget_cap as nat),
    {
        self.release_active(node, attempt, NodeState::Pending, spent_cost_micros)
    }

    pub fn fail(&mut self, node: usize, attempt: u64, spent_cost_micros: u64) -> (done: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_plan_history(old(self)@, final(self)@),
            done <==> (node < old(self)@.states.len()
                && old(self)@.states[node as int] == (NodeState::Active { attempt })),
            !done ==> final(self)@ == old(self)@,
            final(self)@.paused == old(self)@.paused,
            done ==> {
                &&& final(self)@.states == old(self)@.states.update(node as int, NodeState::Failed { last_attempt: attempt })
                &&& final(self)@.next_attempt == old(self)@.next_attempt
                &&& final(self)@.budget_spent == saturating_add_u64_spec(old(self)@.budget_spent, spent_cost_micros)
            },
            done && spent_cost_micros <= old(self)@.specs[node as int].max_cost_micros
                && (old(self)@.budget_spent as nat) + (old(self)@.budget_reserved as nat)
                    <= (old(self)@.budget_cap as nat)
                ==> (final(self)@.budget_spent as nat) + (final(self)@.budget_reserved as nat)
                    <= (final(self)@.budget_cap as nat),
    {
        self.release_active(node, attempt, NodeState::Failed { last_attempt: attempt }, spent_cost_micros)
    }

    pub fn fail_pending(&mut self, node: usize) -> (done: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_plan_history(old(self)@, final(self)@),
            done <==> (node < old(self)@.states.len() && is_pending(old(self)@.states[node as int])),
            !done ==> final(self)@ == old(self)@,
            final(self)@.budget_spent == old(self)@.budget_spent,
            final(self)@.paused == old(self)@.paused,
            done ==> {
                &&& final(self)@.states == old(self)@.states.update(node as int, NodeState::Failed { last_attempt: 0 })
                &&& final(self)@.next_attempt == old(self)@.next_attempt
            },
    {
        if node >= self.specs.len() {
            return false;
        }
        match self.states[node] {
            NodeState::Pending => {}
            _ => return false,
        }
        let next_state = NodeState::Failed { last_attempt: 0 };
        let ghost old_view = self@;
        proof {
            lemma_update_all_pools(self.specs@, self.states@, node as int, next_state);
            lemma_sum_budget_update(self.specs@, self.states@, node as int, next_state, self.specs@.len() as int);
        }
        self.states.set(node, next_state);
        proof {
            assert forall|i: int| 0 <= i < self@.states.len() implies {
                let s = #[trigger] self@.states[i];
                match s {
                    NodeState::Pending => true,
                    NodeState::Active { attempt: a } => 1 <= a && a < self@.next_attempt,
                    NodeState::Published { attempt: a } => 1 <= a && a < self@.next_attempt,
                    NodeState::Failed { last_attempt } => last_attempt < self@.next_attempt,
                }
            } by {
                if i != node as int {
                    assert(self@.states[i] == old_view.states[i]);
                }
            }
            assert forall|i: int| 0 <= i < self@.specs.len()
                && (is_active(self@.states[i]) || is_published(self@.states[i]))
            implies
                match (#[trigger] self@.specs[i]).parent {
                    Some(p) => is_published(self@.states[p as int]),
                    None => true,
                }
            by {
                assert(i != node as int);
                assert(self@.states[i] == old_view.states[i]);
                if let Some(p) = self@.specs[i].parent {
                    assert(old_view.specs[i] == self@.specs[i]);
                    assert(is_published(old_view.states[p as int]));
                    assert(p as int != node as int);
                }
            }
            assert forall|i: int, j: int| 0 <= i < j < self@.states.len()
                && attempt_of(#[trigger] self@.states[i]) > 0
                && attempt_of(#[trigger] self@.states[j]) > 0
            implies
                attempt_of(self@.states[i]) != attempt_of(self@.states[j])
            by {
                assert(i != node as int && j != node as int);
                assert(self@.states[i] == old_view.states[i]);
                assert(self@.states[j] == old_view.states[j]);
            }
        }
        true
    }

    pub fn set_pool_paused(&mut self, pool: Pool, paused: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            monotonic_plan_history(old(self)@, final(self)@),
            final(self)@.paused.vm_ram == (if pool is VmRam { paused } else { old(self)@.paused.vm_ram }),
            final(self)@.paused.claude == (if pool is Claude { paused } else { old(self)@.paused.claude }),
            final(self)@.paused.codex == (if pool is Codex { paused } else { old(self)@.paused.codex }),
            final(self)@.paused.agy == (if pool is Agy { paused } else { old(self)@.paused.agy }),
            final(self)@.paused.inkling == (if pool is Inkling { paused } else { old(self)@.paused.inkling }),
            final(self)@.paused.for_pool(pool) == paused,
            final(self)@.states == old(self)@.states,
            final(self)@.allocated == old(self)@.allocated,
            final(self)@.next_attempt == old(self)@.next_attempt,
            final(self)@.budget_spent == old(self)@.budget_spent,
            final(self)@.budget_reserved == old(self)@.budget_reserved,
    {
        self.paused.set(pool, paused);
    }

    pub fn len(&self) -> (n: usize)
        ensures
            n == self@.specs.len(),
    {
        self.specs.len()
    }

    pub fn is_empty(&self) -> (b: bool)
        ensures
            b == (self@.specs.len() == 0),
    {
        self.specs.len() == 0
    }

    pub fn spec(&self, node: usize) -> (s: NodeSpec)
        requires
            node < self@.specs.len(),
        ensures
            s == self@.specs[node as int],
    {
        self.specs[node]
    }

    pub fn state(&self, node: usize) -> (s: NodeState)
        requires
            self.wf(),
            node < self@.specs.len(),
        ensures
            s == self@.states[node as int],
    {
        self.states[node]
    }

    pub fn allocated(&self) -> (c: PoolCounts)
        ensures
            c == self@.allocated,
    {
        self.allocated
    }

    pub fn capacity(&self) -> (c: PoolCounts)
        ensures
            c == self@.capacity,
    {
        self.capacity
    }

    pub fn paused(&self) -> (f: PoolFlags)
        ensures
            f == self@.paused,
    {
        self.paused
    }

    pub fn is_pool_paused(&self, pool: Pool) -> (b: bool)
        ensures
            b == self@.paused.for_pool(pool),
    {
        self.paused.get(pool)
    }

    pub fn next_attempt(&self) -> (a: u64)
        ensures
            a == self@.next_attempt,
    {
        self.next_attempt
    }

    pub fn budget_cap(&self) -> (c: u64)
        ensures
            c == self@.budget_cap,
    {
        self.budget_cap
    }

    pub fn budget_spent(&self) -> (c: u64)
        ensures
            c == self@.budget_spent,
    {
        self.budget_spent
    }

    pub fn budget_reserved(&self) -> (c: u64)
        ensures
            c == self@.budget_reserved,
    {
        self.budget_reserved
    }

    pub fn budget_overrun(&self) -> (c: u64)
        ensures
            c as nat == (if self@.budget_spent > self@.budget_cap {
                (self@.budget_spent - self@.budget_cap) as nat
            } else {
                0
            }),
    {
        if self.budget_spent > self.budget_cap {
            self.budget_spent - self.budget_cap
        } else {
            0
        }
    }
}

} // verus!

// Standard Rust traits implemented outside `verus!` so Verus never sees unverified trait derives.
impl PartialEq for RequestStatus {
    fn eq(&self, other: &Self) -> bool {
        matches!(
            (*self, *other),
            (RequestStatus::Invoked, RequestStatus::Invoked)
                | (RequestStatus::Replied, RequestStatus::Replied)
                | (RequestStatus::Unknown, RequestStatus::Unknown)
        )
    }
}
impl Eq for RequestStatus {}
impl std::fmt::Debug for RequestStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RequestStatus::Invoked => f.write_str("Invoked"),
            RequestStatus::Replied => f.write_str("Replied"),
            RequestStatus::Unknown => f.write_str("Unknown"),
        }
    }
}

impl PartialEq for RequestRecord {
    fn eq(&self, other: &Self) -> bool {
        self.caller == other.caller
            && self.key == other.key
            && self.input == other.input
            && self.status == other.status
    }
}
impl Eq for RequestRecord {}
impl std::fmt::Debug for RequestRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestRecord")
            .field("caller", &self.caller)
            .field("key", &self.key)
            .field("input", &self.input)
            .field("status", &self.status)
            .finish()
    }
}

impl std::fmt::Debug for Permit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Permit")
            .field("caller", &self.caller)
            .field("key", &self.key)
            .finish()
    }
}

impl Default for RequestTable {
    fn default() -> Self {
        Self::new()
    }
}

impl Pool {
    fn ordinal(self) -> u8 {
        match self {
            Pool::VmRam => 0,
            Pool::Claude => 1,
            Pool::Codex => 2,
            Pool::Agy => 3,
            Pool::Inkling => 4,
        }
    }
}

impl PartialEq for Pool {
    fn eq(&self, other: &Self) -> bool {
        self.ordinal() == other.ordinal()
    }
}
impl Eq for Pool {}
impl PartialOrd for Pool {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Pool {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.ordinal().cmp(&other.ordinal())
    }
}
impl std::hash::Hash for Pool {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.ordinal().hash(state);
    }
}
impl std::fmt::Debug for Pool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Pool::VmRam => f.write_str("VmRam"),
            Pool::Claude => f.write_str("Claude"),
            Pool::Codex => f.write_str("Codex"),
            Pool::Agy => f.write_str("Agy"),
            Pool::Inkling => f.write_str("Inkling"),
        }
    }
}

impl PartialEq for PoolCounts {
    fn eq(&self, other: &Self) -> bool {
        self.vm_ram == other.vm_ram
            && self.claude == other.claude
            && self.codex == other.codex
            && self.agy == other.agy
            && self.inkling == other.inkling
    }
}
impl Eq for PoolCounts {}
impl std::fmt::Debug for PoolCounts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolCounts")
            .field("vm_ram", &self.vm_ram)
            .field("claude", &self.claude)
            .field("codex", &self.codex)
            .field("agy", &self.agy)
            .field("inkling", &self.inkling)
            .finish()
    }
}

impl PartialEq for PoolFlags {
    fn eq(&self, other: &Self) -> bool {
        self.vm_ram == other.vm_ram
            && self.claude == other.claude
            && self.codex == other.codex
            && self.agy == other.agy
            && self.inkling == other.inkling
    }
}
impl Eq for PoolFlags {}
impl std::fmt::Debug for PoolFlags {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolFlags")
            .field("vm_ram", &self.vm_ram)
            .field("claude", &self.claude)
            .field("codex", &self.codex)
            .field("agy", &self.agy)
            .field("inkling", &self.inkling)
            .finish()
    }
}

impl PartialEq for NodeSpec {
    fn eq(&self, other: &Self) -> bool {
        self.parent == other.parent
            && self.demands == other.demands
            && self.max_cost_micros == other.max_cost_micros
    }
}
impl Eq for NodeSpec {}
impl std::fmt::Debug for NodeSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NodeSpec")
            .field("parent", &self.parent)
            .field("demands", &self.demands)
            .field("max_cost_micros", &self.max_cost_micros)
            .finish()
    }
}

impl PartialEq for NodeState {
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (NodeState::Pending, NodeState::Pending) => true,
            (NodeState::Active { attempt: a }, NodeState::Active { attempt: b }) => a == b,
            (NodeState::Published { attempt: a }, NodeState::Published { attempt: b }) => a == b,
            (NodeState::Failed { last_attempt: a }, NodeState::Failed { last_attempt: b }) => {
                a == b
            }
            _ => false,
        }
    }
}
impl Eq for NodeState {}
impl std::fmt::Debug for NodeState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NodeState::Pending => f.write_str("Pending"),
            NodeState::Active { attempt } => {
                f.debug_struct("Active").field("attempt", attempt).finish()
            }
            NodeState::Published { attempt } => {
                f.debug_struct("Published").field("attempt", attempt).finish()
            }
            NodeState::Failed { last_attempt } => f
                .debug_struct("Failed")
                .field("last_attempt", last_attempt)
                .finish(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_table_binds_permit_identity_and_verifies_input_hash() {
        let mut t = RequestTable::new();
        assert!(t.is_empty());

        let Admission::Fresh(p1) = t.invoke(7, 42, (11, 22)) else {
            panic!("expected fresh permit");
        };
        assert_eq!(p1.caller, 7);
        assert_eq!(p1.key, 42);
        assert!(t.permit_is_open(&p1));
        assert!(t.input_matches(7, 42, (11, 22)));
        assert!(!t.input_matches(7, 42, (11, 23)));
        assert!(!t.input_matches(8, 42, (11, 22)));

        // Cross-table permit with matching index but different (caller, key) is rejected!
        let mut other = RequestTable::new();
        let Admission::Fresh(foreign) = other.invoke(99, 1, (0, 0)) else {
            panic!("expected fresh permit in other table");
        };
        assert!(!t.permit_is_open(&foreign));
        assert!(!t.mark_replied(foreign));
        assert_eq!(t.get(0).status, RequestStatus::Invoked);

        // Legitimate permit settles exact bound record.
        assert!(t.mark_replied(p1));
        assert_eq!(t.get(0).status, RequestStatus::Replied);
        assert!(t.input_matches(7, 42, (11, 22)));
        assert!(!t.input_matches(7, 42, (99, 22)));

        // Second request settled via mark_unknown, third via recover.
        let Admission::Fresh(p2) = t.invoke(7, 43, (33, 44)) else {
            panic!("expected fresh permit");
        };
        assert!(t.mark_unknown(p2));
        assert_eq!(t.get(1).status, RequestStatus::Unknown);

        let Admission::Fresh(_p3) = t.invoke(7, 44, (55, 66)) else {
            panic!("expected fresh permit");
        };
        t.recover();
        assert_eq!(t.get(0).status, RequestStatus::Replied);
        assert_eq!(t.get(1).status, RequestStatus::Unknown);
        assert_eq!(t.get(2).status, RequestStatus::Unknown);
    }

    #[test]
    fn plan_core_enforces_dag_pools_and_budget() {
        let demands = PoolCounts {
            vm_ram: 2048,
            claude: 1,
            codex: 0,
            agy: 0,
            inkling: 0,
        };
        let specs = vec![
            NodeSpec { parent: None, demands, max_cost_micros: 1_000 },
            NodeSpec { parent: Some(0), demands, max_cost_micros: 1_000 },
        ];
        let cap = PoolCounts {
            vm_ram: 4096,
            claude: 1,
            codex: 1,
            agy: 1,
            inkling: 1,
        };
        let mut core = PlanCore::new(specs, cap, 2_000).unwrap();
        assert!(!core.can_admit(1));
        assert_eq!(core.admit(0), Some(1));
        assert!(!core.publish(0, 99, 500));
        assert!(core.publish(0, 1, 500));
        assert!(core.can_admit(1));
        assert_eq!(core.admit(1), Some(2));
        assert!(core.publish(1, 2, 1_500));
        assert_eq!(core.allocated(), PoolCounts::zero());
        assert_eq!(core.budget_spent(), 2_000);
        assert_eq!(core.budget_overrun(), 0);
    }

    #[test]
    fn start_rule_protects_computers_on_for_another_plan() {
        assert_eq!(start(true, true, false), Start::Ours);
        assert_eq!(start(true, false, true), Start::Busy, "computer on for another plan must be Busy");
        assert_eq!(start(false, false, true), Start::Go);
        assert_eq!(start(false, true, false), Start::NoRoom);
    }
}
