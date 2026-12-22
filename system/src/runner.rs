//! Carries out a plan. It keeps nothing: each step is decided from the plan and what the machine reports, so it can
//! stop anywhere and start again. Computers run side by side, as many as the machine has room for. When one fails, it
//! and whatever would have inherited from it end there. The rest carry on.
use crate::{computer::{check, id, Request}, journal::bad};
use serde_json::{json, Value};
use std::{collections::{BTreeMap, BTreeSet}, fs, io::{self, Read, Write}, path::Path, process::{Command, Stdio}, thread, time::Duration};

const LAB: &str = "/run/current-system/sw/bin/lab";
const PLANS: &str = "/srv/lab/plans";

pub struct Planned { pub id: String, pub parent: Option<String>, pub agents: BTreeMap<String, usize> }
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Seen { pub run: String, pub active: bool, pub agents: BTreeMap<String, Vec<Request>> }
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Next { Create(String), Start(String), Ask(String, String, usize), Stop(String), Wait, Done }

/// `full`: the machine had no room for another. `given_up`: computers that could not be made, started or asked.
pub fn next(plan: &[Planned], seen: &BTreeMap<String, Seen>, full: bool, given_up: &BTreeSet<String>) -> Next {
    let (mut ended, mut failed, mut waiting, mut start) = (BTreeSet::new(), given_up.clone(), false, None);
    for p in plan {
        let Some(s) = seen.get(&p.id) else { continue };
        let asked = |a: &String| s.agents.get(a).map_or(&[][..], |r| &r[..]);
        let running = p.agents.keys().any(|a| asked(a).contains(&Request::Running));
        if s.active {
            for (a, n) in p.agents.iter().filter(|_| !failed.contains(&p.id)) { // an agent that failed is asked nothing more; the others in its computer carry on
                if asked(a).len() < *n && asked(a).iter().all(|r| *r == Request::Finished) { return Next::Ask(s.run.clone(), a.clone(), asked(a).len() + 1); }
            }
            if !running { return Next::Stop(s.run.clone()); }
            waiting = true;
        } else if running { waiting = true; } // its computer is gone, so this ends by itself
        else if p.agents.iter().all(|(a, n)| asked(a).len() == *n && asked(a).iter().all(|r| *r == Request::Finished)) { ended.insert(&p.id); }
        else if failed.contains(&p.id) {}
        else if p.agents.keys().all(|a| asked(a).is_empty()) { start = start.or(Some(Next::Start(s.run.clone()))); }
        else { failed.insert(p.id.clone()); }
    }
    loop { // whatever would inherit from a failed one can't be made
        let more: Vec<_> = plan.iter().filter(|p| !failed.contains(&p.id) && p.parent.as_ref().is_some_and(|q| failed.contains(q))).map(|p| p.id.clone()).collect();
        if more.is_empty() { break; }
        failed.extend(more);
    }
    let ready = |p: &&Planned| !seen.contains_key(&p.id) && !failed.contains(&p.id) && p.parent.as_ref().is_none_or(|q| ended.contains(q));
    match start.or_else(|| plan.iter().find(ready).map(|p| Next::Create(p.id.clone()))) {
        Some(step) if !full => step,
        None if !waiting => Next::Done,
        _ => Next::Wait,
    }
}

fn read_plan(plan: &Value) -> io::Result<Vec<Planned>> {
    let computers = plan["computers"].as_object().ok_or_else(|| bad("the plan has no computers"))?;
    computers.iter().map(|(name, d)| {
        check(d)?;
        if id(d) != *name { return Err(bad(format!("{name} is not the id of its definition"))); }
        let parent = d["inherits"]["computer"].as_str().map(str::to_owned);
        if parent.as_ref().is_some_and(|p| !computers.contains_key(p)) { return Err(bad(format!("{name} inherits from a computer that isn't in the plan"))); }
        Ok(Planned { id: name.clone(), parent, agents: d["agents"].as_object().into_iter().flatten().map(|(a, v)| (a.clone(), v["requests"].as_array().map_or(0, Vec::len))).collect() })
    }).collect() // sorted by id, which is as good as shuffled and the same every time
}
fn read_status(bytes: &[u8]) -> io::Result<BTreeMap<String, Seen>> {
    let v: Vec<Value> = serde_json::from_slice(bytes)?;
    Ok(v.iter().map(|c| (c["id"].as_str().unwrap_or("").to_owned(), Seen {
        run: c["run"].as_str().unwrap_or("").to_owned(), active: c["active"] == true,
        agents: c["agents"].as_object().into_iter().flatten().map(|(a, v)| (a.clone(), v["requests"].as_array().into_iter().flatten().map(|r| match r.as_str() {
            Some("running") => Request::Running, Some("finished") => Request::Finished, Some(_) => Request::Unknown,
            None => Request::Failed(r.as_i64().unwrap_or(-1)),
        }).collect())).collect() })).collect())
}
/// Checked whole before it is kept. Prints the name its unit runs under.
pub fn keep(input: impl Read) -> io::Result<String> {
    let mut given = String::new();
    input.take(256 << 20).read_to_string(&mut given)?;
    let plan: Value = serde_json::from_str(&given)?;
    read_plan(&plan)?;
    let name = plan["id"].as_str().filter(|n| n.len() == 16 && n.bytes().all(|b| b.is_ascii_hexdigit())).ok_or_else(|| bad("the plan has no id"))?;
    let path = Path::new(PLANS).join(format!("{name}.json"));
    if !path.exists() { crate::publish(&path, |f| f.write_all(given.as_bytes()))?; }
    Ok(name.to_owned())
}
fn lab(args: &[&str], input: Option<&[u8]>) -> io::Result<Vec<u8>> {
    let mut child = Command::new(LAB).args(args).stdout(Stdio::piped()).stderr(Stdio::inherit()).stdin(if input.is_some() { Stdio::piped() } else { Stdio::null() }).spawn()?;
    if let Some(b) = input { child.stdin.take().unwrap().write_all(b)?; }
    let out = child.wait_with_output()?;
    if out.status.success() { Ok(out.stdout) } else { Err(bad(format!("lab {} failed", args.join(" ")))) }
}
pub fn run(path: &str) -> io::Result<()> {
    let path = Path::new(path);
    let whole: Value = serde_json::from_slice(&fs::read(path)?)?;
    let plan = read_plan(&whole)?;
    let (mut full, mut given_up, mut said) = (false, BTreeSet::new(), None);
    loop {
        let seen = read_status(&lab(&["status"], None)?)?;
        let step = next(&plan, &seen, full, &given_up);
        if step != Next::Wait && said.as_ref() != Some(&step) { println!("{step:?}"); said = Some(step.clone()); } // once, not each second it waits for room
        let of = |run: &str| seen.iter().find(|(_, s)| s.run == run).map(|(id, _)| id.clone()).unwrap_or_default();
        let (who, result) = match &step {
            Next::Create(id) => (id.clone(), lab(&["create"], Some(whole["computers"][id].to_string().as_bytes()))),
            Next::Start(run) => (of(run), lab(&["start", run], None).inspect(|said| full |= said.starts_with(b"no room"))),
            Next::Ask(run, agent, n) => (of(run), lab(&["ask", run, agent, &n.to_string()], None)),
            Next::Stop(run) => { lab(&["stop", run], None)?; continue; }
            Next::Wait => { thread::sleep(Duration::from_secs(1)); full = false; continue; }
            Next::Done => {
                let fine = plan.iter().filter(|p| seen.get(&p.id).is_some_and(|s| p.agents.iter().all(|(a, n)| s.agents.get(a).map_or(0, |r| r.iter().filter(|r| **r == Request::Finished).count()) == *n))).count();
                println!("{}", json!({"computers": plan.len(), "finished": fine}));
                return match fs::remove_file(path.with_extension("on")) { Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e), _ => Ok(()) }; // nothing left to resume
            }
        };
        if let Err(e) = result { eprintln!("{who}: {e}"); given_up.insert(who); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    type World = BTreeMap<String, Seen>;

    /// Search every history of a small plan: each request may finish, fail or lose its agent, a computer may die or fail
    /// to start at any moment, and there is room for two. The runner may stop anywhere too: it keeps nothing it needs.
    #[test]
    fn every_history_of_a_small_plan() {
        let planned = |id: &str, parent: Option<&str>, agents: &[(&str, usize)]| Planned { id: id.into(), parent: parent.map(Into::into), agents: agents.iter().map(|(a, n)| ((*a).into(), *n)).collect() };
        // The parent sorts last, one computer holds two agents, one has nothing to do, and one inherits from an heir.
        let plan = [planned("a", Some("d"), &[("x", 1)]), planned("b", None, &[("x", 2), ("y", 1)]), planned("c", None, &[]), planned("d", None, &[("x", 2)]), planned("e", Some("a"), &[("x", 1)])];
        let whole = |p: &Planned, s: &Seen| p.agents.iter().all(|(a, n)| s.agents.get(a).cloned().unwrap_or_default() == vec![Request::Finished; *n]);
        let of = |id: &str| plan.iter().find(|p| p.id == id).unwrap();
        let (mut open, mut known, mut done, mut most) = (vec![(World::new(), BTreeSet::<String>::new(), 0)], HashSet::new(), 0, 0);
        while let Some((world, given_up, steps)) = open.pop() {
            assert!(steps < 80, "it doesn't end: {world:?}");
            let active = world.values().filter(|s| s.active).count(); most = most.max(active);
            assert!(active <= 2, "more than there is room for: {world:?}");
            if !known.insert((world.clone(), given_up.clone())) { continue; }
            let mut reach = |w: World, g: &BTreeSet<String>| open.push((w, g.clone(), steps + 1));
            for (id, s) in &world { // what can happen without the runner
                for (a, r) in &s.agents {
                    if r.last() == Some(&Request::Running) { for r in [Request::Finished, Request::Failed(1), Request::Unknown] {
                        let mut w = world.clone(); *w.get_mut(id).unwrap().agents.get_mut(a).unwrap().last_mut().unwrap() = r; reach(w, &given_up);
                    } }
                }
                if s.active { let mut w = world.clone(); w.get_mut(id).unwrap().active = false; reach(w, &given_up); }
            }
            let mut step = next(&plan, &world, false, &given_up);
            if matches!(step, Next::Start(_)) && active == 2 { step = next(&plan, &world, true, &given_up); } // no room
            let mut w = world.clone(); // in this world a run is named by its id
            match step {
                Next::Create(id) => {
                    if let Some(q) = &of(&id).parent { assert!(world.get(q).is_some_and(|s| !s.active && whole(of(q), s)), "it inherits from one that hasn't ended: {world:?}"); }
                    assert!(w.insert(id.clone(), Seen { run: id.clone(), active: false, agents: BTreeMap::new() }).is_none(), "created twice"); reach(w, &given_up);
                }
                Next::Start(run) => {
                    let s = w.get_mut(&run).unwrap(); assert!(!s.active && s.agents.is_empty() && !given_up.contains(&run), "started again: {world:?}"); s.active = true; reach(w, &given_up);
                    if run == "d" || run == "b" { let mut g = given_up.clone(); g.insert(run); reach(world.clone(), &g); } // or it doesn't start
                }
                Next::Ask(run, agent, n) => {
                    let s = w.get_mut(&run).unwrap(); let r = s.agents.entry(agent.clone()).or_default();
                    assert!(s.active && n == r.len() + 1 && n <= of(&run).agents[&agent] && r.iter().all(|r| *r == Request::Finished), "asked out of order: {world:?}");
                    if run == "b" { let mut g = given_up.clone(); g.insert(run.clone()); reach(world.clone(), &g); } // or it can't be asked
                    for r in [Request::Running, Request::Unknown] { let mut w = w.clone(); w.get_mut(&run).unwrap().agents.get_mut(&agent).unwrap().push(r); reach(w, &given_up); }
                }
                Next::Stop(run) => {
                    assert!(!world[&run].agents.values().flatten().any(|r| *r == Request::Running), "stopped while an agent works: {world:?}");
                    w.get_mut(&run).unwrap().active = false; reach(w, &given_up);
                }
                Next::Wait => assert!(active == 2 || world.values().any(|s| s.agents.values().flatten().any(|r| *r == Request::Running)), "waits for nothing: {world:?}"),
                Next::Done => {
                    done += 1; assert!(active == 0, "done with one still on: {world:?}");
                    let fine = |id: &str| world.get(id).is_some_and(|s| whole(of(id), s));
                    let broke = |id: &str| given_up.contains(id) || world.get(id).is_some_and(|s| !whole(of(id), s) && !s.agents.is_empty());
                    for p in &plan { // each one finished, broke by itself, or would have inherited from one that did
                        let mut q = Some(p.id.clone()); let mut excused = false;
                        while let Some(id) = q { excused |= broke(&id); q = of(&id).parent.clone(); }
                        assert!(fine(&p.id) || excused, "it says it is done without {}: {world:?}", p.id);
                    }
                }
            }
        }
        println!("{} states, done in {done}", known.len());
        assert!(done > 1 && most == 2, "never two at once");
    }
}
