# Research

I study how learned computation organizes computation itself.

A judgment from one computation can persist as context, data, code, an environment, or weights. The question is when prior judgment becomes a reusable primitive for later work, and how to keep it observable and revisable when its assumptions change.

This repository spans two settings:

- Frontier models acting over persisted state and tools inside virtual computers, alone or in parallel.
- Inkling 2 Mini from Thinking Machines Lab. Base is the open pretrained checkpoint used for inspection, intervention, and training in these environments. Post is the released post-trained checkpoint used as a reference.

Experiments fork from a common state, vary declared fields, and compare outcome, cost, and revisability.

## Where to Look

| Path | What to inspect |
|---|---|
| `experiments/` | Nix plans, predictions, sanitized results, and `check.py` / `score.py` per experiment. |
| `lib/` | Pure-value experiment definitions in `default.nix` and instrumented Inkling runners in `inkling/`. |
| `system/` | Host configs, split Cargo workspace in `crates/` (`rules`, `primitives`, `engine`, `host`, `guest`, `collector`), Verus proofs in `crates/rules/`, and adversarial tests in `tests/`. |

## Stack

Two physical machines act as one. A Linux host runs disposable virtual computers; a Mac runs Inkling jobs and controls the Linux host one way.

- **Nix and NixOS:** pure experiment values, causal dependencies, and reproducible builds
- **KVM and Cloud Hypervisor:** one VM and kernel per computer
- **Btrfs:** copy-on-write forks and snapshots
- **Rust and Verus:** `lab-host`, `lab-guest`, and `lab-collect` binaries, formal proofs in `crates/rules/`, and deterministic simulation in `crates/engine/`
- **eBPF:** compiled CO-RE kernel tracing (`trace.bpf.c` and `libbpf`)
- **MLX and Python:** Apple Silicon Inkling runs

## Reading an Experiment

Computers are Nix values defined in [lib/default.nix](lib/default.nix). Fork a state, vary one field, and compare across samples:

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

## Running Checks

Runs on any machine with Rust and Verus:

```sh
cd system
cargo test --release --workspace
cargo test --release -p lab-engine --test mutants
cargo clean -p rules && cargo verus verify -p rules
```

The tests that kill `lab-host` or the collector in the middle of their work, and the mutants these catch, run on a Mac only.

Requires the Mac and Linux KVM lab:

```sh
system/hosts/mac/run.sh NAME        # print plan fingerprint and max cost
system/hosts/mac/run.sh NAME go     # run on the Linux host
cd system && tests/run.sh           # VM breakout and equal-computer checks
cd system && python3 tests/inkling.py
```
