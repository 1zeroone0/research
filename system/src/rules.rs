//! At-most-once requests across a boundary (Birrell & Nelson's RPC semantics, OSTEP's write-ahead log).
//! A caller invokes; the effect happens at most once; the reply goes only to that caller. If the process stops
//! between the two, the outcome is Unknown and is never retried.
//!
//! Proved here: each (caller, key) is admitted at most once, ever; a record's identity never changes; its status
//! only moves from Invoked to Replied or Unknown; a reply is found only by the caller that asked.
//! Trusted: main.rs syncs the log before it spends a Permit, and the disk keeps what was synced.
use vstd::prelude::*;

verus! {

#[derive(Clone, Copy)]
pub enum Status { Invoked, Replied, Unknown }

#[derive(Clone, Copy)]
pub struct Record { pub caller: u32, pub key: u64, pub input: (u128, u128), pub status: Status }

pub open spec fn same_request(a: Record, b: Record) -> bool { a.caller == b.caller && a.key == b.key }

/// Every request appears once.
pub open spec fn unique(s: Seq<Record>) -> bool {
    forall|i: int, j: int| 0 <= i < j < s.len() ==> !same_request(#[trigger] s[i], #[trigger] s[j])
}

/// What any number of steps may do to the table: add records, and settle open ones. Nothing else.
pub open spec fn later(a: Seq<Record>, b: Seq<Record>) -> bool {
    &&& a.len() <= b.len()
    &&& forall|i: int| 0 <= i < a.len() ==> {
        &&& same_request(#[trigger] a[i], b[i])
        &&& a[i].input == b[i].input
        &&& (!(a[i].status is Invoked) ==> b[i].status == a[i].status)
    }
}

/// The right to perform one effect, once. It can't be copied, and only a fresh request creates one.
pub struct Permit { index: usize }

impl Permit {
    pub closed spec fn at(self) -> int { self.index as int }
}

pub enum Admission { Fresh(Permit), Already(usize) }

pub struct Table { records: Vec<Record> }

impl Table {
    pub closed spec fn view(self) -> Seq<Record> { self.records@ }

    pub open spec fn wf(self) -> bool { unique(self@) }

    pub fn new() -> (t: Table)
        ensures t.wf(), t@.len() == 0,
    { Table { records: Vec::new() } }

    pub fn len(&self) -> (n: usize) ensures n == self@.len() { self.records.len() }

    pub fn get(&self, i: usize) -> (r: Record)
        requires i < self@.len(),
        ensures r == self@[i as int],
    { self.records[i] }

    fn position(&self, caller: u32, key: u64) -> (r: Option<usize>)
        ensures match r {
            Some(i) => i < self@.len() && self@[i as int].caller == caller && self@[i as int].key == key,
            None => forall|j: int| 0 <= j < self@.len() ==> !((#[trigger] self@[j]).caller == caller && self@[j].key == key),
        },
    {
        let mut i = 0;
        while i < self.records.len()
            invariant i <= self@.len(),
                forall|j: int| 0 <= j < i ==> !((#[trigger] self@[j]).caller == caller && self@[j].key == key),
            decreases self@.len() - i,
        {
            if self.records[i].caller == caller && self.records[i].key == key { return Some(i); }
            i += 1;
        }
        None
    }

    /// A request seen before is never admitted again, whatever became of it.
    pub fn invoke(&mut self, caller: u32, key: u64, input: (u128, u128)) -> (r: Admission)
        requires old(self).wf(),
        ensures final(self).wf(), later(old(self)@, final(self)@),
            match r {
                Admission::Fresh(p) => {
                    &&& forall|j: int| 0 <= j < old(self)@.len() ==>
                        !((#[trigger] old(self)@[j]).caller == caller && old(self)@[j].key == key)
                    &&& p.at() == old(self)@.len()
                    &&& final(self)@ == old(self)@.push(Record { caller, key, input, status: Status::Invoked })
                },
                Admission::Already(i) => {
                    &&& final(self)@ == old(self)@
                    &&& i < final(self)@.len()
                    &&& final(self)@[i as int].caller == caller && final(self)@[i as int].key == key
                },
            },
    {
        if let Some(i) = self.position(caller, key) { return Admission::Already(i); }
        let index = self.records.len();
        self.records.push(Record { caller, key, input, status: Status::Invoked });
        Admission::Fresh(Permit { index })
    }

    /// Spends the permit. False if the request was already settled, for example by a recovery.
    pub fn reply(&mut self, permit: Permit) -> (done: bool)
        requires old(self).wf(),
        ensures final(self).wf(), later(old(self)@, final(self)@), final(self)@.len() == old(self)@.len(),
            done <==> 0 <= permit.at() < old(self)@.len() && old(self)@[permit.at()].status is Invoked,
            done ==> final(self)@ == old(self)@.update(permit.at(), Record { status: Status::Replied, ..old(self)@[permit.at()] }),
            !done ==> final(self)@ == old(self)@,
    { self.settle(permit.index, Status::Replied) }

    /// The effect was started and its outcome can't be learned.
    pub fn lost(&mut self, permit: Permit) -> (done: bool)
        requires old(self).wf(),
        ensures final(self).wf(), later(old(self)@, final(self)@), final(self)@.len() == old(self)@.len(),
            done <==> 0 <= permit.at() < old(self)@.len() && old(self)@[permit.at()].status is Invoked,
            done ==> final(self)@ == old(self)@.update(permit.at(), Record { status: Status::Unknown, ..old(self)@[permit.at()] }),
            !done ==> final(self)@ == old(self)@,
    { self.settle(permit.index, Status::Unknown) }

    fn settle(&mut self, i: usize, to: Status) -> (done: bool)
        requires old(self).wf(), !(to is Invoked),
        ensures final(self).wf(), later(old(self)@, final(self)@), final(self)@.len() == old(self)@.len(),
            done ==> i < final(self)@.len() && old(self)@[i as int].status is Invoked
                && final(self)@ == old(self)@.update(i as int, Record { status: to, ..old(self)@[i as int] }),
            !done ==> final(self)@ == old(self)@
                && (i >= old(self)@.len() || !(old(self)@[i as int].status is Invoked)),
    {
        if i >= self.records.len() { return false; }
        let r = self.records[i];
        match r.status {
            Status::Invoked => { self.records.set(i, Record { caller: r.caller, key: r.key, input: r.input, status: to }); true },
            _ => false,
        }
    }

    /// After a restart: whatever was open may have happened. Nothing is performed again.
    pub fn recover(&mut self)
        requires old(self).wf(),
        ensures final(self).wf(), later(old(self)@, final(self)@), final(self)@.len() == old(self)@.len(),
            forall|i: int| 0 <= i < final(self)@.len() ==> #[trigger] final(self)@[i] ==
                (if old(self)@[i].status is Invoked { Record { status: Status::Unknown, ..old(self)@[i] } } else { old(self)@[i] }),
    {
        let ghost start = self@;
        let mut i = 0;
        while i < self.records.len()
            invariant i <= self@.len(), self.wf(), later(start, self@), self@.len() == start.len(),
                forall|j: int| 0 <= j < i ==> #[trigger] self@[j] ==
                    (if start[j].status is Invoked { Record { status: Status::Unknown, ..start[j] } } else { start[j] }),
                forall|j: int| i <= j < start.len() ==> #[trigger] self@[j] == start[j],
            decreases self@.len() - i,
        {
            let _ = self.settle(i, Status::Unknown);
            i += 1;
        }
    }

    /// Replaying the log: the reply for a request that is still open.
    pub fn replay_reply(&mut self, caller: u32, key: u64) -> (done: bool)
        requires old(self).wf(),
        ensures final(self).wf(), later(old(self)@, final(self)@),
            done ==> exists|i: int| 0 <= i < old(self)@.len() && (#[trigger] old(self)@[i]).caller == caller && old(self)@[i].key == key
                && old(self)@[i].status is Invoked && final(self)@ == old(self)@.update(i, Record { status: Status::Replied, ..old(self)@[i] }),
            !done ==> final(self)@ == old(self)@ && forall|i: int| 0 <= i < old(self)@.len()
                && (#[trigger] old(self)@[i]).caller == caller && old(self)@[i].key == key ==> !(old(self)@[i].status is Invoked),
    {
        match self.position(caller, key) { Some(i) => self.settle(i, Status::Replied), None => false }
    }

    /// The record of a request, for the caller that made it and nobody else.
    pub fn find(&self, caller: u32, key: u64) -> (r: Option<usize>)
        ensures match r {
            Some(i) => i < self@.len() && self@[i as int].caller == caller && self@[i as int].key == key,
            None => forall|j: int| 0 <= j < self@.len() ==> !((#[trigger] self@[j]).caller == caller && self@[j].key == key),
        },
    { self.position(caller, key) }
}

/// Steps compose: whatever holds between neighbours holds across any history.
pub proof fn later_is_transitive(a: Seq<Record>, b: Seq<Record>, c: Seq<Record>)
    requires later(a, b), later(b, c),
    ensures later(a, c),
{
    assert forall|i: int| 0 <= i < a.len() implies {
        &&& same_request(#[trigger] a[i], c[i])
        &&& a[i].input == c[i].input
        &&& (!(a[i].status is Invoked) ==> c[i].status == a[i].status)
    } by { assert(same_request(a[i], b[i])); assert(same_request(b[i], c[i])); }
}

} // verus!
