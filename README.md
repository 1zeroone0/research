# Research

Studies of how learned systems accumulate the benefits of prior computation without irreversible dependence on assumed correctness.

Prior computation persists in weights, conversations, files, code, and environments. What makes it cheap to reuse often leaves it harder to inspect or revise.

Coding agents operate isolated virtual computers to investigate Thinking Machines Lab's Inkling 2 Mini (`Base` for inspection, intervention, and training; `Post` as reference). Each computer persists `/work` and conversations, so later runs can `fork`, `snapshot`, or exclude paths (`stateExcluding`) across `factorial` sweeps comparing outcome, cost, and revisability from a shared state.

Across runs, those sweeps measure how persisted files, code, and conversations change what later agents do. Inside Inkling, those runs measure how intermediate representations change what the model computes. Both inform training `Base` in these environments.

## Reading an Experiment

Computers are Nix values defined in [lib/default.nix](lib/default.nix). Fork a state, vary declared fields, and compare across samples:

```nix
with import ../../lib;
let
  first = computer { agents.first = { cli = "claude"; model = "claude-opus-5-6"; effort = "high"; requests = [ "..." ]; }; };
  second = fork first { agents.second = { cli = "codex"; model = "gpt-6.3-astra"; effort = "high"; requests = [ "..." ]; }; };
in {
  computers.before.first = first;
  computers.after = factorial second {
    conversation = { read = true; unseen = false; };
    sample = { "1" = 1; "2" = 2; };
  };
}
```

Multi-stage experiments put shared splits and gate thresholds in `spec.nix` (injected into `/work/spec.json` for `check.py` and `score.py`), and each later stage names the accepted `snapshot` from the previous one (see `experiments/invalidation/`).

## Stack

Two physical machines act as one system: a Linux host runs confined coding agents and isolated virtual computers, while a Mac serves Inkling jobs and controls the Linux host one way.

- **Nix and NixOS:** pure experiment values, causal dependencies, and reproducible builds
- **KVM and Cloud Hypervisor:** one VM and kernel per computer
- **Btrfs:** copy-on-write forks and snapshots
- **Rust and Verus:** `lab-host`, `lab-guest`, and `lab-collect` binaries, formal proofs in `crates/rules/`, and deterministic simulation in `crates/engine/`
- **eBPF:** compiled CO-RE kernel tracing (`trace.bpf.c` and `libbpf`)
- **MLX and Python:** Apple Silicon Inkling runs

## Measured

Host telemetry on an AMD x86_64 KVM machine (24 threads, 60 GiB RAM, Btrfs) and an Apple M4 Pro (64 GiB unified memory, APFS), reproducible via `system/hosts/mac/bench.py`:

| Subsystem | Measured | Scope |
|---|---|---|
| **VM boot & fan-out** | `0.60 s` boot-to-exec; `4.7 s` (8 VMs) / `8.6 s` (16 VMs) to first ask | Cloud Hypervisor + `lab-guest` PID 1 |
| **State branching** | `14.2 ms` CoW clone (`19.5 GB` checkpoint); `55 ms` Btrfs evidence seal | APFS `cp -c` / Btrfs `reflink` (`1,638` runs, med `37 KB`) |
| **Kernel tracing** | `0` drops / `0` read errors on 10k-exec bursts (`260k` events, `0.22–0.36 s` drain) | Compiled CO-RE eBPF (`trace.bpf.c`) |
| **Inkling 2 Mini (26B MoE)** | `92–96%` GPU util at `11.6–13.7 GB` RAM; `62 ms` collector overhead; `5.4 s/step` LoRA backprop (`21.8 GB`) | MLX on M4 Pro (`0.0` bit-exact patch parity) |
| **Memory confinement** | `701 MB` med VM RAM (`303 MB` shell VMs); `55 MB` med agent CLI RAM; `0` swap / `0` OOMs | `36 GiB` VM / `12 GiB` agent cgroups (`MemorySwapMax=0`) |
| **Verification** | `73` Verus proofs; `10k`-seed DST (`1.9 s`); `96` killed mutants; `19` live breakout/eBPF canaries | `crates/rules`, `crates/engine`, `tests/` |

## Where to Look

| Path | What to inspect |
|---|---|
| `experiments/` | Pure Nix `spec.nix` and staged plans (`pilot.nix`, `bank.nix`, ...), prompts, sanitized results, and self-tested `check.py` / `score.py`. |
| `lib/` | Pure-value experiment definitions in `default.nix` and instrumented Inkling runners in `inkling/`. |
| `system/` | Host configs, Cargo workspace in `crates/` (`rules`, `primitives`, `engine`, `host`, `guest`, `collector`), Verus proofs in `crates/rules/`, and adversarial tests in `tests/`. |

## Running Checks

Runs on any machine with Rust and Verus:

```sh
cd system
cargo test --release --workspace
cargo test --release -p lab-engine --test mutants
cargo clean -p rules && cargo verus verify -p rules
```

Crash-recovery tests for `lab-host` and `lab-collect`, along with the mutants they catch, run on macOS only.

Requires the Mac and Linux KVM lab:

```sh
system/hosts/mac/run.sh NAME[/STAGE]    # print plan fingerprint and max cost
system/hosts/mac/run.sh NAME[/STAGE] go # run on the Linux host
cd system && tests/run.sh           # VM breakout and equal-computer checks
cd system && python3 tests/inkling.py
```
