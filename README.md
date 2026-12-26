# Research

Studies of how learned systems accumulate the benefits of prior computation without irreversible dependence on assumed correctness.

Prior computation persists in weights, conversations, files, code, and environments.

What makes it cheap to reuse often leaves it harder to inspect or revise.

Thinking Machines Lab’s [Inkling 2 Mini](lib/inkling/inkrun.py) is a language model that runs its middle layers three times.

We [change what one pass sends to the next](experiments/invalidation/probe.py) to see how Inkling computes an answer.

We [train Inkling](experiments/invalidation/e2_v4_sites.py) to see how learning changes that computation.

A [swarm of coding agents](experiments/together-or-apart/default.nix) searches for explanations by running experiments, testing predictions, and looking for counterexamples.

**We study both what the agents discover about Inkling and the distributed search that led them there.**

We [branch from the same point in a search](experiments/invalidation/exp1_blind_revision.nix) and vary what later agents inherit, not their models’ weights.

How much work can they reuse, and what does it cost to correct an earlier mistake?

Our goal is to use both lines of research to train Inkling to operate in its own environment.

## Experiments

[When Inkling has learned a fact, how does repeating it in the prompt affect the model’s response to a correction?](experiments/invalidation/e2_board.nix)

[What should one agent hand to the next: its conclusion, its data, or everything it did?](experiments/inheritance/default.nix)

## System

A [computer](lib/default.nix) is a Nix value: its resources, the state it inherits, and the agents that act in it.

A new computer can inherit all or part of a saved `/work` directory, with or without the agents’ conversations.

A [board](system/crates/rules/src/board.rs) lets agents in separate computers exchange messages directly.

The [plan](experiments/invalidation/e2_board.nix) determines who can post, who can read each message, and whose next turn it triggers.

[The Mac](system/hosts/mac) runs Inkling and directs [`minis`](system/hosts/minis), the Linux host that runs the isolated virtual machines.

The [launcher](system/hosts/mac/run.py) runs the exact plan you reviewed and lets you join the board directly.

## Measurement and verification

[Benchmarks](system/hosts/mac/bench.py) measure startup time, memory use, and the cost of copying saved state.

[Proofs](system/crates/rules) cover the rules for executing plans and exchanging messages, not disk writes or machine isolation.

[Simulations](system/crates/engine) test recovery and replay under faults; [system tests](system/tests) check isolation.

<details>
<summary>Run the checks</summary>

```sh
cd system
cargo test --release --workspace
LAB_MUTANTS_VERUS=1 cargo test --release -p lab-engine --test mutants
cargo clean -p rules && cargo verus verify -p rules
tests/run.sh && python3 tests/inkling.py
python3 -I tests/board-chat.py
python3 -I hosts/mac/hydrate.py --selftest
python3 -I hosts/mac/bench.py --selftest
```

</details>
