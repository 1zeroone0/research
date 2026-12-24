//! Pure sans-I/O plan orchestration engine, hash-chained WAL, and deterministic simulation suite.

pub mod engine;
pub mod runner;
#[cfg(test)]
mod sim;
