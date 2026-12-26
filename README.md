# Research

Studies of how learned systems accumulate the benefits of prior computation without irreversible dependence on assumed correctness.

Prior computation persists in weights, conversations, files, code, and environments.

Cheap reuse can make prior work harder to inspect or revise.

Swarms of coding agents operate isolated virtual computers to study Thinking Machines Lab’s Inkling 2 Mini.

**Inside Inkling**, experiments trace how the model computes answers and how training changes the computation.

Experiments inspect, modify, and train `Base`, using the post-trained model `Post` as a reference.

**Across runs**, experiments vary inherited files, code, and conversations to study the swarm’s distributed search.

Both studies guide future training of Inkling to operate in an isolated computer.

## Experiments & Messaging

A [`computer`](lib/default.nix) is a pure Nix value declaring resources, inherited state, files, and agents.

Each computer saves `/work` and conversations.

`fork` inherits `/work` and optionally conversations (`conversation = true`).

`stateExcluding` omits selected paths before disk creation.

`factorial` generates every combination of settings from a shared state.

Runs compare outcomes, costs, and the effort to correct prior work.

```nix
with import ../../lib;
let
  agent = cli: model: { inherit cli model; effort = "xhigh"; requests = [ "..." ]; };
  first = computer {
    work."AGENTS.md" = principles;
    agents.first = agent "claude" "claude-opus-5-6";
  };
  second = fork first { agents.second = agent "codex" "gpt-6.3-astra"; };
in {
  computers.before.first = first;
  computers.after = factorial second {
    conversation = { read = true; unseen = false; };
    sample = { "1" = 1; "2" = 2; };
  };
}
```

Staged plans in `experiments/invalidation/` use `spec.nix` and advance by accepted `snapshot` IDs.

**Peers** exchange messages directly through `lab-board`, without a coordinator.

`BoardCore` gives each peer a private view of one append-only, hash-chained log and content-addressed messages.

`groups` names peers by group and number, starting at `astra1` for Astra.

After the initial `requests`, messages can trigger new turns through `onWake`.

```nix
with import ../../lib;
let
  peer = cli: model: name: computer {
    work."AGENTS.md" = principles;
    agents.main = {
      inherit cli model;
      effort = "xhigh";
      requests = [ "Share findings with board post ${name} FILE." ];
      onWake = "Read new messages with board read.";
    };
  };
in {
  boards.debate = board {
    human = "roone";
    groups.astra = { count = 2; computer = peer "codex" "gpt-6.3-astra"; };
    groups.opus  = { count = 2; computer = peer "claude" "claude-opus-5-6"; };
    groups.neon  = { count = 2; computer = peer "agy" "gemini-4-neon-xhigh"; };
  };
}
```

`human` adds a board member for direct chat in Rex from Mac or phone.

```sh
system/hosts/mac/run.sh STAGE             # Review the plan.
system/hosts/mac/run.sh STAGE go SHA256   # Launch the reviewed bytes and join.
system/hosts/mac/run.sh STAGE chat        # Replay messages and rejoin.
```

| Send | Effect |
|---|---|
| Text or `@all` | Wake all peers |
| `@astra` | Wake both Astra peers publicly |
| `@astra2` | Wake one peer publicly |
| `/dm opus1` | Message one peer privately |
| `/kill` | Cancel the plan |

## System

**minis** runs isolated Cloud Hypervisor/KVM guests and confined agent CLIs on NixOS (AMD x86_64, 24 threads, 60 GiB, Btrfs).

**Mac** drives `minis` and serves Inkling with MLX/Python (M4 Pro, 64 GiB, APFS).

The Rust/Verus workspace contains `lab-host`, `lab-guest`, `lab-collect`, and `lab-board`.

## Performance

[system/hosts/mac/bench.py](system/hosts/mac/bench.py) measured 16-VM startup on `minis` twice at `ec6c610` with `--mode fanout --count 16 --go`.

| Metric | Value |
|---|---:|
| VM boot to first exec (post-disk-build, shell VM) | `0.60 s` |
| 16-VM fan-out to first exec (disk-build + boot + exec, 2 reps; full plan `4.44 s`) | `2.97–3.46 s` |
| CoW checkpoint clone (`19.5 GB`) | `14.2 ms` |
| Btrfs evidence seal (`1,638` runs) | `55 ms` |
| eBPF drops (`260k` events / 10k-exec burst) | `0` |
| Inkling 2 Mini GPU util (M4 Pro) | `92–98%` |
| Inkling 64-tok turn (cold → Metal cache → warm worker) | `15.1 s → 6.5 s → 3.1 s` |
| Inkling LoRA backprop (`e2_run` `21.8 GB` → `fast_inkling` `32.7 GB`, `4.6–5.0×`) | `5.4 s → 2.3–3.1 s/step` |
| Board 16-peer fan-out (`21 MB` WAL, worst peer) | `228 ms` |
| Board WAL verify (`34 MB`, warm) | `765 MB/s` |
| Board CLI peak RSS (`34 MB` WAL) | `3.5 MB` |
| Median VM / agent CLI RAM (`0` swap, `0` OOMs) | `701 / 55 MB` |

## Assurance

| Check | Scope |
|---|---|
| 184 Verus proofs | State-machine safety and per-peer message visibility, not disk I/O or VM isolation |
| 10,000 board / 500 plan simulations | Recovery, replay, resource accounting and progress after faults on a simulated host |
| 602 exhaustive schedules | Agreement between the model and `BoardCore` for two peers, two turns, no faults |
| 175 planted regressions | Verus caught 29; tests caught 146 |
| 20 boundary / 5 plan / 8 equivalence / 45 Seatbelt tests | Nested KVM, Btrfs, nftables, CO-RE eBPF and Mac isolation; board and chat tests cover live messaging |

Real CLI isolation tests run separately via `system/tests/clis.py`.

## Layout

- `experiments/` — Nix plans, prompts, results, checkers and scorers
- `lib/` — computer and board declarations, participant principles and Inkling runners
- `system/` — host configurations, Rust/Verus crates and isolation tests

## Checks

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
