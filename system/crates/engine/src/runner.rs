//! Stateless plan-step decision model and exhaustive state-space test.
//!
//! Each step is decided purely from the plan and the observed state of every computer,
//! so the stepper can stop anywhere and resume without hidden state.

use lab_primitives::{
    io::io_error,
    schema::{computer_id, validate_definition},
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    io,
};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RequestState {
    Running,
    Finished,
    Failed(i64),
    Unknown,
}

pub struct Planned {
    pub id: String,
    pub parent: Option<String>,
    pub agents: BTreeMap<String, usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Seen {
    pub run: String,
    pub active: bool,
    pub agents: BTreeMap<String, Vec<RequestState>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Next {
    Create(String),
    Start(String),
    Ask(String, String, usize),
    Stop(String),
    Wait,
    Done,
}

/// `full`: the machine had no room for another. `given_up`: computers that could not be made, started or asked.
pub fn next(
    plan: &[Planned],
    seen: &BTreeMap<String, Seen>,
    full: bool,
    given_up: &BTreeSet<String>,
) -> Next {
    let (mut ended, mut failed, mut waiting, mut start) =
        (BTreeSet::new(), given_up.clone(), false, None);
    for p in plan {
        let Some(s) = seen.get(&p.id) else { continue };
        let asked = |a: &String| s.agents.get(a).map_or(&[][..], |r| &r[..]);
        let running = p
            .agents
            .keys()
            .any(|a| asked(a).contains(&RequestState::Running));
        if s.active {
            for (a, n) in p.agents.iter().filter(|_| !failed.contains(&p.id)) {
                // an agent that failed is asked nothing more; the others in its computer carry on
                if asked(a).len() < *n && asked(a).iter().all(|r| *r == RequestState::Finished) {
                    return Next::Ask(s.run.clone(), a.clone(), asked(a).len() + 1);
                }
            }
            if !running {
                return Next::Stop(s.run.clone());
            }
            waiting = true;
        } else if running {
            waiting = true;
        }
        // its computer is gone, so this ends by itself
        else if p.agents.iter().all(|(a, n)| {
            asked(a).len() == *n && asked(a).iter().all(|r| *r == RequestState::Finished)
        }) {
            ended.insert(&p.id);
        } else if failed.contains(&p.id) {
        } else if p.agents.keys().all(|a| asked(a).is_empty()) {
            start = start.or(Some(Next::Start(s.run.clone())));
        } else {
            failed.insert(p.id.clone());
        }
    }
    loop {
        // whatever would inherit from a failed one can't be made
        let more: Vec<_> = plan
            .iter()
            .filter(|p| {
                !failed.contains(&p.id) && p.parent.as_ref().is_some_and(|q| failed.contains(q))
            })
            .map(|p| p.id.clone())
            .collect();
        if more.is_empty() {
            break;
        }
        failed.extend(more);
    }
    let ready = |p: &&Planned| {
        !seen.contains_key(&p.id)
            && !failed.contains(&p.id)
            && p.parent.as_ref().is_none_or(|q| ended.contains(q))
    };
    match start.or_else(|| plan.iter().find(ready).map(|p| Next::Create(p.id.clone()))) {
        Some(step) if !full => step,
        None if !waiting => Next::Done,
        _ => Next::Wait,
    }
}

pub fn parse_plan(plan: &Value) -> io::Result<Vec<Planned>> {
    let computers = plan["computers"]
        .as_object()
        .ok_or_else(|| io_error("the plan has no computers"))?;
    computers
        .iter()
        .map(|(name, d)| {
            validate_definition(d)?;
            if computer_id(d) != *name {
                return Err(io_error(format!("{name} is not the id of its definition")));
            }
            let parent = d["inherits"]["computer"].as_str().map(str::to_owned);
            if parent.as_ref().is_some_and(|p| !computers.contains_key(p)) {
                return Err(io_error(format!(
                    "{name} inherits from a computer that isn't in the plan"
                )));
            }
            Ok(Planned {
                id: name.clone(),
                parent,
                agents: d["agents"]
                    .as_object()
                    .into_iter()
                    .flatten()
                    .map(|(a, v)| (a.clone(), v["requests"].as_array().map_or(0, Vec::len)))
                    .collect(),
            })
        })
        .collect()
}

pub fn parse_status(bytes: &[u8]) -> io::Result<BTreeMap<String, Seen>> {
    let v: Vec<Value> = serde_json::from_slice(bytes)?;
    Ok(v.iter()
        .map(|c| {
            (
                c["id"].as_str().unwrap_or("").to_owned(),
                Seen {
                    run: c["run"].as_str().unwrap_or("").to_owned(),
                    active: c["active"] == true,
                    agents: c["agents"]
                        .as_object()
                        .into_iter()
                        .flatten()
                        .map(|(a, v)| {
                            (
                                a.clone(),
                                v["requests"]
                                    .as_array()
                                    .into_iter()
                                    .flatten()
                                    .map(|r| match r.as_str() {
                                        Some("running") => RequestState::Running,
                                        Some("finished") => RequestState::Finished,
                                        Some(_) => RequestState::Unknown,
                                        None => RequestState::Failed(r.as_i64().unwrap_or(-1)),
                                    })
                                    .collect(),
                            )
                        })
                        .collect(),
                },
            )
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    type World = BTreeMap<String, Seen>;

    /// Search every history of a small plan: each request may finish, fail or lose its agent, a
    /// computer may die or fail to start at any moment, and there is room for two.
    #[test]
    fn every_history_of_a_small_plan() {
        let planned = |id: &str, parent: Option<&str>, agents: &[(&str, usize)]| Planned {
            id: id.into(),
            parent: parent.map(Into::into),
            agents: agents.iter().map(|(a, n)| ((*a).into(), *n)).collect(),
        };
        let plan = [
            planned("a", Some("d"), &[("x", 1)]),
            planned("b", None, &[("x", 2), ("y", 1)]),
            planned("c", None, &[]),
            planned("d", None, &[("x", 2)]),
            planned("e", Some("a"), &[("x", 1)]),
        ];
        let whole = |p: &Planned, s: &Seen| {
            p.agents
                .iter()
                .all(|(a, n)| s.agents.get(a).cloned().unwrap_or_default() == vec![RequestState::Finished; *n])
        };
        let of = |id: &str| plan.iter().find(|p| p.id == id).unwrap();
        let (mut open, mut known, mut done, mut most) =
            (vec![(World::new(), BTreeSet::<String>::new(), 0)], HashSet::new(), 0, 0);
        while let Some((world, given_up, steps)) = open.pop() {
            assert!(steps < 80, "it doesn't end: {world:?}");
            let active = world.values().filter(|s| s.active).count();
            most = most.max(active);
            assert!(active <= 2, "more than there is room for: {world:?}");
            if !known.insert((world.clone(), given_up.clone())) {
                continue;
            }
            let mut reach = |w: World, g: &BTreeSet<String>| open.push((w, g.clone(), steps + 1));
            for (id, s) in &world {
                for (a, r) in &s.agents {
                    if r.last() == Some(&RequestState::Running) {
                        for r in [
                            RequestState::Finished,
                            RequestState::Failed(1),
                            RequestState::Unknown,
                        ] {
                            let mut w = world.clone();
                            *w.get_mut(id)
                                .unwrap()
                                .agents
                                .get_mut(a)
                                .unwrap()
                                .last_mut()
                                .unwrap() = r;
                            reach(w, &given_up);
                        }
                    }
                }
                if s.active {
                    let mut w = world.clone();
                    w.get_mut(id).unwrap().active = false;
                    reach(w, &given_up);
                }
            }
            let mut step = next(&plan, &world, false, &given_up);
            if matches!(step, Next::Start(_)) && active == 2 {
                step = next(&plan, &world, true, &given_up);
            }
            let mut w = world.clone();
            match step {
                Next::Create(id) => {
                    if let Some(q) = &of(&id).parent {
                        assert!(
                            world
                                .get(q)
                                .is_some_and(|s| !s.active && whole(of(q), s)),
                            "it inherits from one that hasn't ended: {world:?}"
                        );
                    }
                    assert!(
                        w.insert(
                            id.clone(),
                            Seen {
                                run: id.clone(),
                                active: false,
                                agents: BTreeMap::new()
                            }
                        )
                        .is_none(),
                        "created twice"
                    );
                    reach(w, &given_up);
                }
                Next::Start(run) => {
                    let s = w.get_mut(&run).unwrap();
                    assert!(
                        !s.active && s.agents.is_empty() && !given_up.contains(&run),
                        "started again: {world:?}"
                    );
                    s.active = true;
                    reach(w, &given_up);
                    if run == "d" || run == "b" {
                        let mut g = given_up.clone();
                        g.insert(run);
                        reach(world.clone(), &g);
                    }
                }
                Next::Ask(run, agent, n) => {
                    let s = w.get_mut(&run).unwrap();
                    let r = s.agents.entry(agent.clone()).or_default();
                    assert!(
                        s.active
                            && n == r.len() + 1
                            && n <= of(&run).agents[&agent]
                            && r.iter().all(|r| *r == RequestState::Finished),
                        "asked out of order: {world:?}"
                    );
                    if run == "b" {
                        let mut g = given_up.clone();
                        g.insert(run.clone());
                        reach(world.clone(), &g);
                    }
                    for r in [RequestState::Running, RequestState::Unknown] {
                        let mut w = w.clone();
                        w.get_mut(&run)
                            .unwrap()
                            .agents
                            .get_mut(&agent)
                            .unwrap()
                            .push(r);
                        reach(w, &given_up);
                    }
                }
                Next::Stop(run) => {
                    assert!(
                        !world[&run]
                            .agents
                            .values()
                            .flatten()
                            .any(|r| *r == RequestState::Running),
                        "stopped while an agent works: {world:?}"
                    );
                    w.get_mut(&run).unwrap().active = false;
                    reach(w, &given_up);
                }
                Next::Wait => assert!(
                    active == 2
                        || world.values().any(|s| s
                            .agents
                            .values()
                            .flatten()
                            .any(|r| *r == RequestState::Running)),
                    "waits for nothing: {world:?}"
                ),
                Next::Done => {
                    done += 1;
                    assert!(active == 0, "done with one still on: {world:?}");
                    let fine = |id: &str| world.get(id).is_some_and(|s| whole(of(id), s));
                    let broke = |id: &str| {
                        given_up.contains(id)
                            || world
                                .get(id)
                                .is_some_and(|s| !whole(of(id), s) && !s.agents.is_empty())
                    };
                    for p in &plan {
                        let mut q = Some(p.id.clone());
                        let mut excused = false;
                        while let Some(id) = q {
                            excused |= broke(&id);
                            q = of(&id).parent.clone();
                        }
                        assert!(
                            fine(&p.id) || excused,
                            "it says it is done without {}: {world:?}",
                            p.id
                        );
                    }
                }
            }
        }
        println!("{} states, done in {done}", known.len());
        assert!(done > 1 && most == 2, "never two at once");
    }
}
