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

CLI-agnostic peer swarms run in isolated `minis` VMs directly under `BoardCore` over `rsc-board/1` (`lab-board`): an append-only, hash-chained WAL + CAS with private per-peer views and zero coordinator (`init`, `post`, `watch`, `read`, `get`, `close`, `verify`). Declare a swarm in Nix—and set `human = "roone"` (or `true`) to join directly as a uniform board member from Mac or phone via Rex (`run.sh STAGE` reviews one immutable plan JSON; `go` submits those exact bytes and attaches; `chat` replays and reattaches; plain text wakes all, `@peer` wakes one, `/dm peer` is private, `/kill` cancels):

```nix
with import ../../lib;
let peer = cli: model: computer {
  work."AGENTS.md" = principles;
  agents.main = { inherit cli model; effort = "high"; requests = boardTurns 3 "Read the board and post your findings."; };
};
in {
  boards.debate = board {
    human = "roone";
    members = { astra = peer "codex" "gpt-6.3-astra"; opus = peer "claude" "claude-opus-5-6"; };
  };
}
```

## System

Two physical machines act as one system: a Linux KVM host (AMD x86_64, 24 threads, 60 GiB RAM, Btrfs) runs isolated Cloud Hypervisor VMs and confined agent CLIs; a Mac (M4 Pro, 64 GiB unified memory, APFS) serves Inkling jobs and drives the host one way.

Core stack: **Nix/NixOS**, **Cloud Hypervisor/KVM**, **Btrfs**, **Rust/Verus** (`lab-host`, `lab-guest`, `lab-collect`, `lab-board`), **CO-RE eBPF**, and **MLX/Python**.

## Performance

Reproducible via [system/hosts/mac/bench.py](system/hosts/mac/bench.py) (`--mode fanout --count 16 --go` measured on live `minis` at `ec6c610`, 2 replicates):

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

| Check | Count | Claims supported | Scope & boundaries |
|---|---:|---|---|
| Verus proofs (`crates/rules`) | `184` | `RequestTable`, `PlanCore`, `BoardCore`, and `on::start` safety + two-run board noninterference (`0` escapes) | Pure sans-I/O state machines only; WAL fsync, `flock`, CAS hashes, Kahn DAG check, and kernel/VM isolation are outside Verus |
| Deterministic simulation (`crates/engine`) | `10,000` board / `500` plan default | Torn-WAL recovery, replay equivalence, resource/budget conservation, and post-fault liveness | In-memory fault stores & simulated host (`LAB_SIM_SEEDS=10000` scales plan DST to 10k); no Btrfs, `flock`, or `systemd` |
| Exhaustive board schedules (`crates/engine`) | `602` | Concrete lockstep equivalence between abstract model and `BoardCore` (`0` swallowed late posts) | Fixed 2-peer, `KvmLive`, 2-turn, no-fault instance only |
| Killed mutants (`LAB_MUTANTS_VERUS=1`) | `175` | Hand-planted regressions fail for intended reasons (`29` Verus + `146` tests; `158` prod, `5` unused-by-host, `12` ref model; includes `guest`, `agent.rs` `B44` model check, `B37–B56`) | Curated regressions; `0` planted in `lab_board.rs`, `trace.bpf.c`, or Python runners |
| Live isolation & eBPF canaries (`tests/`) | `20` boundary + `boundary-board` + `5` plans + `8` equiv + `45` Seatbelt + `board-chat`/`board-human` | Nested KVM/Btrfs/`nftables`/eBPF confinement, `KvmLive` + human-member chat lifecycle, crash sealing, StrictFresh non-leak, and Mac sandbox | QEMU NixOS test VMs with `fake-claude.py` (real CLI confinement in opt-in `tests/clis.py`); enumerated vectors, not kernel/CH proofs |

## Layout

- `experiments/` — Nix `spec.nix`, staged plans, prompts, sanitized results, self-tested `check.py` / `score.py`
- `lib/` — `default.nix` experiment values, participant-safe `principles.md` (separate from collaborator instructions in `AGENTS.md`), and instrumented Inkling runners (`inkling/`)
- `system/` — NixOS/Mac host configs, Rust/Verus workspace (`crates/`), adversarial tests (`tests/`)

## Checks

```sh
cd system
cargo test --release --workspace
cargo test --release -p lab-engine --test mutants
cargo clean -p rules && cargo verus verify -p rules
```

```sh
system/hosts/mac/run.sh NAME[/STAGE] [go|chat]   # review immutable plan, submit (+ auto-attach), or reattach to board room
cd system && tests/run.sh && python3 tests/inkling.py
python3 -I system/tests/board-chat.py && python3 -I system/hosts/mac/hydrate.py --selftest && python3 -I system/hosts/mac/bench.py --selftest
```
