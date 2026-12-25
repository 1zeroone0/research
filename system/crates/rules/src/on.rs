//! Who may start a computer, and when an attempt may end, if several plans share computers and any of them
//! may crash at any time.
//!
//! What is on is read from the machine: `/run/lab/{run}` is there from before a computer's first unit starts
//! until after its last one has stopped. One that ended by itself leaves it there, and whoever wants to start
//! it next clears it first, under the lab lock. Whose it is, is in `plan.owner`, written under the lab lock
//! with each start. Which attempts are active is in the plan's WAL. So nothing else has to remember what is to
//! be stopped.
//!
//! Proved, for one computer and any number of plans:
//!   - What is on belongs to a plan whose WAL calls its node active, which is where a restart looks.
//!   - A plan that has ended left nothing on.
//!   - While a computer is on, only its owner stops it, and nobody else takes it over.
//!   - One that is off is never refused because of who had it before.
//! Assumed: the lab lock excludes other starts; each plan has one process (the lock on its WAL). A person
//! counts as a plan that ends once they turn the computer off.

use vstd::prelude::*;

verus! {

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Start { Go, Ours, Busy, NoRoom }

pub open spec fn start_rule(on: bool, mine: bool, room: bool) -> Start {
    if on { if mine { Start::Ours } else { Start::Busy } } else if room { Start::Go } else { Start::NoRoom }
}

/// What to do when a plan wants a computer started. Ask it under the lab lock.
pub fn start(on: bool, mine: bool, room: bool) -> (r: Start)
    ensures r == start_rule(on, mine, room),
{
    if on { if mine { Start::Ours } else { Start::Busy } } else if room { Start::Go } else { Start::NoRoom }
}

/// One computer and the plans that want it. All of it outlives a plan's process, so a crash is no step.
pub ghost struct Lab {
    pub on: bool,
    pub owner: int,
    pub active: Set<int>,
    pub ended: Set<int>,
}

pub ghost enum Step {
    Admit { p: int }, Start { p: int, room: bool }, Stop { p: int }, Record { p: int }, Dies, End { p: int },
}

pub open spec fn is_on_for(s: Lab, p: int) -> bool { s.on && s.owner == p }

pub open spec fn enabled(s: Lab, k: Step) -> bool {
    match k {
        Step::Admit { p } => !s.ended.contains(p),
        Step::Start { p, .. } => s.active.contains(p),
        Step::Stop { p } => is_on_for(s, p),
        Step::Record { p } => s.active.contains(p) && !is_on_for(s, p), // `Engine::is_off`
        Step::Dies => s.on,
        Step::End { p } => !s.active.contains(p),
    }
}

pub open spec fn next(s: Lab, k: Step) -> Lab {
    match k {
        Step::Admit { p } => Lab { active: s.active.insert(p), ..s },
        Step::Start { p, room } => if start_rule(s.on, s.owner == p, room) is Go { Lab { on: true, owner: p, ..s } } else { s },
        Step::Stop { .. } | Step::Dies => Lab { on: false, ..s },
        Step::Record { p } => Lab { active: s.active.remove(p), ..s },
        Step::End { p } => Lab { ended: s.ended.insert(p), ..s },
    }
}

pub open spec fn inv(s: Lab) -> bool {
    &&& s.on ==> s.active.contains(s.owner)
    &&& forall|p: int| #[trigger] s.active.contains(p) ==> !s.ended.contains(p)
}

proof fn inv_is_kept(s: Lab, k: Step)
    requires inv(s), enabled(s, k),
    ensures inv(next(s, k)),
{}

proof fn an_ended_plan_has_nothing_on(s: Lab, p: int)
    requires inv(s), s.ended.contains(p),
    ensures !is_on_for(s, p),
{}

proof fn only_its_owner_changes_a_computer_that_is_on(s: Lab, k: Step)
    requires inv(s), enabled(s, k), s.on, !(k is Dies), next(s, k).on != s.on || next(s, k).owner != s.owner,
    ensures k == (Step::Stop { p: s.owner }),
{}

proof fn a_computer_that_is_off_is_never_busy(s: Lab, p: int, room: bool)
    requires !s.on,
    ensures !(start_rule(s.on, s.owner == p, room) is Busy),
{}

/// Had the log been written first, the invariant would not survive any end of a computer that is on.
proof fn the_other_order_loses_it(s: Lab)
    requires inv(s), s.on,
    ensures !inv(next(s, Step::Record { p: s.owner })), !enabled(s, Step::Record { p: s.owner }),
{}

/// The rules allow what should happen: a plan uses a computer, a second one waits for it, and then uses it.
proof fn two_plans_take_turns() {
    let s0 = Lab { on: false, owner: 0, active: Set::empty(), ended: Set::empty() };
    let s1 = next(s0, Step::Admit { p: 1 });
    let s2 = next(s1, Step::Start { p: 1, room: true });
    let s3 = next(s2, Step::Admit { p: 2 });
    let s4 = next(s3, Step::Start { p: 2, room: true });
    let s5 = next(s4, Step::Stop { p: 1 });
    let s6 = next(s5, Step::Record { p: 1 });
    let s7 = next(s6, Step::End { p: 1 });
    let s8 = next(s7, Step::Start { p: 2, room: true });
    assert(inv(s0));
    assert(enabled(s0, Step::Admit { p: 1 }) && enabled(s1, Step::Start { p: 1, room: true }) && is_on_for(s2, 1));
    assert(enabled(s2, Step::Admit { p: 2 }) && enabled(s3, Step::Start { p: 2, room: true }));
    assert(s4 == s3 && !enabled(s4, Step::Record { p: 1 }) && enabled(s4, Step::Stop { p: 1 }));
    assert(enabled(s5, Step::Record { p: 1 }) && enabled(s6, Step::End { p: 1 }) && enabled(s7, Step::Start { p: 2, room: true }));
    assert(is_on_for(s8, 2));
}

} // verus!
