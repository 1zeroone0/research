//! Carries out a plan. It keeps nothing: each step is decided from the plan and what the machine reports, so it can
//! stop anywhere and start again. One computer runs at a time, so none can observe another through a wait.
use crate::{computer::{check, id, Request}, journal::bad, remote, take_slot};
use serde_json::Value;
use std::{collections::BTreeMap, fs, io, path::Path, thread, time::Duration};

pub struct Planned { pub id: String, pub parent: Option<String>, pub requests: usize }
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Seen { pub run: String, pub active: bool, pub requests: Vec<Request> }
#[derive(Debug, PartialEq, Eq)]
pub enum Next { Create(String), Start(String), Ask(String, usize), Stop(String), Wait, Done, Stuck(String) }

pub fn next(plan: &[Planned], seen: &BTreeMap<String, Seen>) -> Next {
    let mut ended = Vec::new();
    for p in plan {
        let Some(s) = seen.get(&p.id) else { continue };
        for (i, r) in s.requests.iter().enumerate() {
            match r {
                Request::Finished => {}
                Request::Running => return Next::Wait,
                Request::Failed(code) => return Next::Stuck(format!("request {} of {} failed with {code}", i + 1, s.run)),
                Request::Unknown => return Next::Stuck(format!("the outcome of request {} of {} is unknown", i + 1, s.run)),
            }
        }
        match (s.active, s.requests.len() < p.requests) {
            (true, true) => return Next::Ask(s.run.clone(), s.requests.len() + 1),
            (true, false) => return Next::Stop(s.run.clone()),
            (false, true) if s.requests.is_empty() => return Next::Start(s.run.clone()),
            (false, true) => return Next::Stuck(format!("{} stopped before it had every request", s.run)),
            (false, false) => ended.push(&p.id),
        }
    }
    if ended.len() == plan.len() { return Next::Done; }
    match plan.iter().find(|p| !seen.contains_key(&p.id) && p.parent.as_ref().is_none_or(|q| ended.contains(&q))) {
        Some(p) => Next::Create(p.id.clone()),
        None => Next::Stuck("a computer inherits from one that isn't in the plan".into()),
    }
}

fn read_plan(plan: &Value) -> io::Result<Vec<Planned>> {
    plan["computers"].as_object().ok_or_else(|| bad("the plan has no computers"))?.iter().map(|(name, d)| {
        check(d)?;
        if id(d) != *name { return Err(bad(format!("{name} is not the id of its definition"))); }
        Ok(Planned { id: name.clone(), parent: d["inherits"]["computer"].as_str().map(str::to_owned), requests: d["requests"].as_array().map_or(0, Vec::len) })
    }).collect() // sorted by id, which is as good as shuffled and the same every time
}
fn read_status(bytes: &[u8]) -> io::Result<BTreeMap<String, Seen>> {
    let v: Vec<Value> = serde_json::from_slice(bytes)?;
    Ok(v.iter().map(|c| (c["id"].as_str().unwrap_or("").to_owned(), Seen {
        run: c["run"].as_str().unwrap_or("").to_owned(), active: c["active"] == true,
        requests: c["requests"].as_array().into_iter().flatten().map(|r| match r.as_str() {
            Some("running") => Request::Running, Some("finished") => Request::Finished, Some(_) => Request::Unknown,
            None => Request::Failed(r.as_i64().unwrap_or(-1)),
        }).collect() })).collect())
}
pub fn run(config: &str, plan: &str) -> io::Result<()> {
    let config: Value = serde_json::from_slice(&fs::read(config)?)?;
    let lab: Vec<String> = config["remote"].as_array().into_iter().flatten().filter_map(|x| x.as_str().map(str::to_owned)).collect();
    let state = Path::new(config["state"].as_str().ok_or_else(|| bad("state is missing"))?);
    fs::create_dir_all(state)?;
    let _one = take_slot(&state.join("runner"))?;
    let whole: Value = serde_json::from_slice(&fs::read(plan)?)?;
    let plan = read_plan(&whole)?;
    loop {
        let Ok(status) = remote(&lab, &["status"], None) else { thread::sleep(Duration::from_secs(5)); continue };
        let step = next(&plan, &read_status(&status)?);
        if step != Next::Wait { println!("{step:?}"); }
        match step {
            Next::Create(id) => { remote(&lab, &["create"], Some(whole["computers"][&id].to_string().as_bytes()))?; }
            Next::Start(run) => { remote(&lab, &["start", &run], None)?; }
            Next::Ask(run, n) => { remote(&lab, &["ask", &run, &n.to_string()], None)?; }
            Next::Stop(run) => { remote(&lab, &["stop", &run], None)?; }
            Next::Wait => thread::sleep(Duration::from_secs(1)),
            Next::Done => return Ok(()),
            Next::Stuck(why) => return Err(bad(why)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    type World = BTreeMap<String, Seen>;

    /// Search every history of a small plan: each request may finish, fail or lose its agent, and the computer may
    /// die at any moment. The runner may stop anywhere too: it keeps nothing, so that adds no histories.
    #[test]
    fn every_history_of_a_small_plan() {
        let planned = |id: &str, parent: Option<&str>, requests| Planned { id: id.into(), parent: parent.map(Into::into), requests };
        // The parent sorts last, one computer has nothing to do, and two inherit from the same one.
        let plan = [planned("a", Some("d"), 2), planned("b", Some("d"), 1), planned("c", None, 0), planned("d", None, 2)];
        let (mut open, mut known, mut done, mut stuck) = (vec![(World::new(), 0)], HashSet::new(), 0, 0);
        while let Some((world, steps)) = open.pop() {
            assert!(steps < 60, "it doesn't end: {world:?}");
            assert!(world.values().filter(|s| s.active).count() <= 1, "two at once: {world:?}");
            if !known.insert(format!("{world:?}")) { continue; }
            let mut reach = |w: World| open.push((w, steps + 1));
            for (id, s) in &world { // what can happen without the runner
                if s.requests.last() == Some(&Request::Running) {
                    for r in [Request::Finished, Request::Failed(1), Request::Unknown] {
                        let mut w = world.clone(); *w.get_mut(id).unwrap().requests.last_mut().unwrap() = r; reach(w);
                    }
                }
                if s.active { let mut w = world.clone(); w.get_mut(id).unwrap().active = false; reach(w); }
            }
            let mut w = world.clone();
            let of = |run: &str| run.to_owned(); // in this world a run is named by its id
            match next(&plan, &world) {
                Next::Create(id) => {
                    let p = plan.iter().find(|p| p.id == id).unwrap();
                    if let Some(q) = &p.parent {
                        let n = plan.iter().find(|x| x.id == *q).unwrap().requests;
                        assert!(world.get(q).is_some_and(|q| !q.active && q.requests == vec![Request::Finished; n]), "it inherits from one that hasn't ended: {world:?}");
                    }
                    assert!(w.insert(id.clone(), Seen { run: id, active: false, requests: vec![] }).is_none(), "created twice"); reach(w);
                }
                Next::Start(run) => { let s = w.get_mut(&of(&run)).unwrap(); assert!(!s.active && s.requests.is_empty(), "started again"); s.active = true; reach(w); }
                Next::Ask(run, n) => {
                    let s = w.get_mut(&of(&run)).unwrap();
                    assert!(s.active && n == s.requests.len() + 1 && s.requests.iter().all(|r| *r == Request::Finished), "asked out of order: {world:?}");
                    for r in [Request::Running, Request::Unknown] { let mut w = world.clone(); w.get_mut(&run).unwrap().requests.push(r); reach(w); }
                }
                Next::Stop(run) => { w.get_mut(&of(&run)).unwrap().active = false; reach(w); }
                Next::Wait => assert!(world.values().any(|s| s.requests.contains(&Request::Running)), "waits for nothing: {world:?}"),
                Next::Done => { done += 1; assert!(plan.iter().all(|p| world.get(&p.id).is_some_and(|s| !s.active && s.requests == vec![Request::Finished; p.requests])), "not done: {world:?}"); }
                Next::Stuck(_) => { stuck += 1; assert!(world.values().any(|s| s.requests.iter().any(|r| matches!(r, Request::Failed(_) | Request::Unknown)) || !s.active && !s.requests.is_empty()), "stuck for no reason: {world:?}"); }
            }
        }
        println!("{} states, done in {done}, stuck in {stuck}", known.len());
        assert!(done == 1 && stuck > 0);
    }
}
