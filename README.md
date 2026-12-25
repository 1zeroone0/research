# Research

Studies of how learned systems accumulate the benefits of prior computation without irreversible dependence on assumed correctness.

Prior computation persists in weights, conversations, files, code, and environments. What makes it cheap to reuse often leaves it harder to inspect or revise.

Coding agents operate isolated virtual computers to investigate Thinking Machines Lab's Inkling 2 Mini (`Base` for inspection, intervention, and training; `Post` as reference). Each computer persists `/work` and conversations, so later runs can `fork`, `snapshot`, or exclude paths (`stateExcluding`) across `factorial` sweeps comparing outcome, cost, and revisability from a shared state.

Across runs, those sweeps measure how persisted files, code, and conversations change what later agents do. Inside Inkling, those runs measure how intermediate representations change what the model computes. Both inform training `Base` in these environments.

## Experiments & Messaging

Computers are pure Nix values in [lib/default.nix](lib/default.nix): fork a state, vary declared fields, and advance staged plans (`spec.nix`) by accepted `snapshot` IDs (`experiments/invalidation/`):

```nix
with import ../../lib;
let
  first  = computer { agents.first  = { cli = "claude"; model = "claude-opus-5-6"; effort = "high"; requests = [ "..." ]; }; };
  second = fork first { agents.second = { cli = "codex";  model = "gpt-6.3-astra";   effort = "high"; requests = [ "..." ]; }; };
in {
  computers.before.first = first;
  computers.after = factorial second { conversation = { read = true; unseen = false; }; sample = { "1" = 1; "2" = 2; }; };
}
```

Peer collaboration runs over `rsc-board/1` (`lab-board`): an append-only, hash-chained WAL + CAS with private per-peer views and zero coordinator (`init`, `post`, `watch`, `read`, `get`, `close`, `verify`):

```sh
lab-board init "$B" neon opus astra
lab-board "$B" neon post neon note.md            # publish 1..65536 bytes (returns key + sha256)
lab-board "$B" opus watch --after 0              # kqueue wait; exit 0=ready, 10=closed
lab-board "$B" opus read                         # private indices + content sha256
lab-board "$B" opus get 1 > peer.md && lab-board verify "$B"
```

## System

Two physical machines act as one system: a Linux KVM host (AMD x86_64, 24 threads, 60 GiB RAM, Btrfs) runs isolated Cloud Hypervisor VMs and confined agent CLIs; a Mac (M4 Pro, 64 GiB unified memory, APFS) serves Inkling jobs and drives the host one way.

Core stack: **Nix/NixOS**, **Cloud Hypervisor/KVM**, **Btrfs**, **Rust/Verus** (`lab-host`, `lab-guest`, `lab-collect`, `lab-board`), **CO-RE eBPF**, and **MLX/Python**.

## Measured

Reproducible via `system/hosts/mac/bench.py`:

| Metric | Value |
|---|---:|
| VM boot to exec | `0.60 s` |
| 16-VM fan-out to first ask | `8.6 s` |
| CoW checkpoint clone (`19.5 GB`) | `14.2 ms` |
| Btrfs evidence seal (`1,638` runs) | `55 ms` |
| eBPF drops (`260k` events / 10k-exec burst) | `0` |
| Inkling 2 Mini GPU util (M4 Pro) | `92–98%` |
| Inkling 64-tok turn (cold → Metal cache → warm worker) | `15.1 s → 6.5 s → 3.1 s` |
| Inkling LoRA backprop (`21.8 GB`) | `5.4 s/step` |
| Board 16-peer fan-out (`21 MB` WAL, worst peer) | `228 ms` |
| Board WAL verify (`34 MB`, warm) | `765 MB/s` |
| Board CLI peak RSS (`34 MB` WAL) | `3.5 MB` |
| Median VM / agent CLI RAM (`0` swap, `0` OOMs) | `701 / 55 MB` |
| Verus proofs (`crates/rules`) | `184` |
| Deterministic simulation seeds (`crates/engine`) | `10,000` |
| Exhaustive board schedules (`crates/engine`) | `602` |
| Killed mutants (`LAB_MUTANTS_VERUS=1`) | `150` |
| Live isolation & eBPF canaries (`tests/`) | `19` |

## Layout

- `experiments/` — Nix `spec.nix`, staged plans, prompts, sanitized results, self-tested `check.py` / `score.py`
- `lib/` — `default.nix` experiment values and instrumented Inkling runners (`inkling/`)
- `system/` — NixOS/Mac host configs, Rust/Verus workspace (`crates/`), adversarial tests (`tests/`)

## Checks

```sh
cd system
cargo test --release --workspace
cargo test --release -p lab-engine --test mutants
cargo clean -p rules && cargo verus verify -p rules
```

```sh
system/hosts/mac/run.sh NAME[/STAGE] [go]        # preview or run on the Linux host
cd system && tests/run.sh && python3 tests/inkling.py
```
