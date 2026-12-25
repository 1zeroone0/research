//! Pure sans-I/O plan orchestration engine, hash-chained WAL, and deterministic simulation suite.

pub mod board;
pub mod engine;
#[cfg(test)]
mod lockstep;
#[cfg(test)]
mod runner;
#[cfg(test)]
mod sim;
