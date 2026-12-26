# Research

Studies of how learned systems accumulate the benefits of prior computation without irreversible dependence on assumed correctness.

Prior computation persists in weights, conversations, files, code, and environments.

What makes it cheap to reuse often leaves it harder to inspect or revise.

**Across runs**, replay a swarm’s search from the same checkpoint and vary what survives.

Which gains persist in weights, conversations, or code, and what do they cost to revise?

**Inside Thinking Machines Lab’s Inkling 2 Mini**, trace how intermediate representations affect answers.

Inspect, intervene on, and train `Base`; use `Post` as the reference.

## Experiments

A [`computer`](lib/default.nix) is a Nix value: resources, inherited state, files, agents.

`fork` a shared history and vary `conversation` or exclude paths from `/work` with `stateExcluding`.

Compare outcomes and costs across [`factorial` runs](experiments/inheritance/default.nix).

[`spec.nix`](experiments/invalidation/spec.nix) fixes the split and gates; accepted `snapshot` IDs advance the experiment.

## Boards

[`BoardCore`](system/crates/rules/src/board.rs) gives each peer a private view of one hash-chained log and content-addressed objects.

[Nix](experiments/invalidation/e2_board.nix) declares who can post, who can read, and who wakes.

After the opening request, `onWake` runs when new messages wake a peer.

```nix
board {
  human = "roone";
  groups.astra = { count = 2; computer = astra; };
  groups.opus  = { count = 1; computer = opus; };
}
```

[Review once](system/hosts/mac/run.py), launch those exact bytes, then chat directly in Rex from Mac or phone.

| Send | Effect |
|---|---|
| Text or `@all` | Wake everyone |
| `@astra` / `@astra2` | Wake a group / one peer, publicly |
| `/dm opus1` | Send privately |
| `/kill` | Cancel the plan |

## System

[`minis`](system/hosts/minis) runs confined agent CLIs and isolated Cloud Hypervisor/KVM guests on NixOS (24 threads, 60 GiB, Btrfs).

[Mac](system/hosts/mac) drives `minis` and serves [Inkling](lib/inkling) with MLX (M4 Pro, 64 GiB, APFS).

## [Performance](system/hosts/mac/bench.py)

| Measurement | Result |
|---|---:|
| VM boot → first exec, disk ready | 0.60 s |
| 16 VMs, disk build → first exec (`ec6c610`, 2 runs) | 2.97–3.46 s |
| 19.5 GB CoW clone / seal 1,638 runs | 14.2 / 55 ms |
| eBPF drops, 260k events in 10k execs | 0 |
| Median VM / CLI memory | 701 / 55 MB |
| Inkling GPU utilization | 92–98% |
| 64 tokens, cold → Metal cache → warm worker | 15.1 → 6.5 → 3.1 s |
| LoRA step, `e2_run` → `fast_inkling` (21.8 → 32.7 GB) | 5.4 → 2.3–3.1 s |
| 16 peers, 21 MB log, slowest delivery | 228 ms |
| Verify 34 MB warm log / peak CLI RSS | 765 MB/s / 3.5 MB |

## Assurance

| Check | Scope |
|---|---|
| [184 Verus proofs](system/crates/rules) | State-machine safety and two-run board noninterference; no I/O or isolation proofs |
| [10,000 board / 500 plan simulations](system/crates/engine) | Recovery, replay, budgets and liveness on a simulated host |
| 602 exhaustive schedules | Two peers, two turns, no faults |
| 175 killed mutants | 29 by Verus, 146 by tests; hand-picked regressions |
| [Isolation tests](system/tests) | Nested KVM, Btrfs, nftables, eBPF and Mac Seatbelt; [real CLIs](system/tests/clis.py) opt in |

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
