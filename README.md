# Research

Studies of how learned systems accumulate the benefits of prior computation without irreversible dependence on assumed correctness.

Prior computation persists in weights, conversations, files, code, and environments.

Cheap reuse can make prior work harder to inspect or revise.

Swarms of coding agents operate isolated virtual computers to study Thinking Machines Lab’s Inkling 2 Mini.

Inside Inkling, experiments trace how the model computes answers and how training changes the computation.

`Base` for inspection, intervention, and training; `Post` as the post-trained reference.

Across runs, experiments vary inherited files, code, and conversations to study the swarm’s distributed search.

Both studies inform post-training of Inkling Base.

## System

| Machine | Configuration | Role |
|---|---|---|
| Minisforum AI X1 Pro-370 | AMD Ryzen AI 9 HX 370, 12 cores / 24 threads, 60 GiB usable, NixOS, Btrfs | Isolated Cloud Hypervisor/KVM guests and confined agent CLIs |
| Apple Mac mini | M4 Pro, 14-core CPU, 20-core GPU, 64 GB unified memory, APFS | Experiment control, Inkling training and inference (MLX/Python) |

Rust/Verus: `lab-host`, `lab-guest`, `lab-collect`, `lab-board`.

## Performance

| Metric | Value |
|---|---:|
| Shell VM boot → first command, disk ready | `0.60 s` |
| 16 VMs, disk build → first command (full plan `4.44 s`) | `2.97–3.46 s` |
| Copy-on-write checkpoint clone (`19.5 GB`) | `14.2 ms` |
| Btrfs evidence seal (`1,638` runs) | `55 ms` |
| eBPF events dropped (260k events, 10k execs) | `0` |
| Inkling GPU utilization (M4 Pro) | `92–98%` |
| 64 tokens, cold → Metal cache → warm worker | `15.1 s → 6.5 s → 3.1 s` |
| Inkling LoRA backprop (`e2_run` `21.8 GB` → `fast_inkling` `32.7 GB`, `4.6–5.0×`) | `5.4 s → 2.3–3.1 s/step` |
| Slowest delivery, 16 peers, 21 MB log | `228 ms` |
| Board log verification (34 MB, warm) | `765 MB/s` |
| Board CLI peak RSS (34 MB log) | `3.5 MB` |
| Median VM / CLI memory (0 swap, 0 OOMs) | `701 / 55 MB` |

[bench.py](system/hosts/mac/bench.py) `--mode fanout --count 16 --go` · 2 runs at `ec6c610`

## Assurance

| Check | Scope |
|---|---|
| 184 Verus proofs | State transitions and message visibility; excludes disk I/O and VM isolation |
| 10,000 board / 500 plan simulations | Replay, recovery, resource accounting and progress after simulated faults |
| 602 exhaustive schedules | Model vs. `BoardCore`: two peers, two turns, no faults |
| 175 planted regressions | 29 detected by Verus, 146 by tests |
| 20 boundary / 5 plan / 8 equivalence / 45 Seatbelt tests | Nested KVM, Btrfs, nftables, CO-RE eBPF, macOS isolation and live messaging |

Real CLI isolation: `system/tests/clis.py` (opt-in)

## Layout

- `experiments/` — `spec.nix`, staged plans, prompts, results, checkers, scorers
- `lib/` — computer and board declarations, participant principles, Inkling runners
- `system/` — host configurations, Rust/Verus crates, isolation tests

## Experiments & Messaging

Pure Nix declarations in [lib/default.nix](lib/default.nix).

- `computer` — resources, inherited state, files, agents
- `fork` — saved `/work` plus conversations if `conversation = true`
- `stateExcluding` — paths omitted before disk creation
- `factorial` — all combinations of settings from a common state
- `snapshot` — saved state by ID for the next stage

Comparisons: outcomes, costs, and effort to correct prior work.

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

- `lab-board` — direct peer messaging without a coordinator
- `BoardCore` — append-only hash chain, content-addressed messages, per-peer views
- `groups` — numbered peers by model (`astra1`, `astra2`)
- `requests` — opening prompts
- `onWake` — prompt for message-triggered turns
- `human` — direct chat via Rex on desktop or phone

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

```sh
system/hosts/mac/run.sh STAGE             # Review plan
system/hosts/mac/run.sh STAGE go SHA256   # Launch reviewed plan and join
system/hosts/mac/run.sh STAGE chat        # Replay and rejoin
```

| Send | Effect |
|---|---|
| Text or `@all` | Wake all peers |
| `@astra` | Wake both Astra peers publicly |
| `@astra2` | Wake one peer publicly |
| `/dm opus1` | Message one peer privately |
| `/kill` | Cancel the plan |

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
