//! Which plan turned a computer on last.
//!
//! `runs/{run}/plan.owner` says who may stop and ask a computer while `/run/lab/{run}` exists.
//! Once the computer is off, anyone may turn it on and replace this file under the lab lock.

use lab_primitives::io::{fsync_dir, invalid_data_error, open_regular_nofollow, write_file_atomic};
use serde_json::{json, Value};
use std::{
    fs,
    io::{self, Read},
    path::Path,
};

pub const PLAN_OWNER_FILE: &str = "plan.owner";

/// The plan, and its node and attempt, that turned a computer on last. A computer without one was
/// turned on by a person, or never. It says who may stop and ask the computer while it is on; once it
/// is off, anyone may turn it on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanOwner {
    pub plan_id: String,
    pub node: usize,
    pub attempt: u64,
}

impl PlanOwner {
    pub fn read(run_dir: &Path) -> io::Result<Option<Self>> {
        let path = run_dir.join(PLAN_OWNER_FILE);
        let mut raw = Vec::new();
        match open_regular_nofollow(&path) {
            Ok(mut f) => f.read_to_end(&mut raw)?,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let corrupt = || invalid_data_error(format!("corrupt {}", path.display()));
        let v: Value = serde_json::from_slice(&raw).map_err(|_| corrupt())?;
        Ok(Some(Self {
            plan_id: v["plan_id"].as_str().ok_or_else(corrupt)?.to_owned(),
            node: v["node"].as_u64().ok_or_else(corrupt)? as usize,
            attempt: v["attempt"].as_u64().ok_or_else(corrupt)?,
        }))
    }

    /// Caller holds the lab lock, and the computer is off.
    pub fn replace(run_dir: &Path, by: Option<&Self>) -> io::Result<()> {
        let path = run_dir.join(PLAN_OWNER_FILE);
        let Some(Self { plan_id, node, attempt }) = by else {
            return match fs::remove_file(&path) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
                _ => fsync_dir(run_dir),
            };
        };
        let v = json!({"plan_id": plan_id, "node": node, "attempt": attempt});
        write_file_atomic(&path, format!("{v}\n").as_bytes())
    }
}
