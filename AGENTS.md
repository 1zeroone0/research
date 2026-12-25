# Agents

Collaborator instructions for this repo. Never load in experimental participants.

## Boundaries

- **Isolation:** run experimental participants inside isolated computers (never loose on the Mac) with `--setting-sources ""`; enforce guest NIC, host CLI egress, and provider tool boundaries independently and verify with live canaries and raw-byte leak checks. Never copy researcher notes, answer keys, or `data/history/` into participant computers.
- **Storage:** tie ephemeral scratch to automatic teardown (RAII), bound caches and indexes in explicit GC arenas, and keep authoritative evidence content-addressed and root-tracked; never leave untracked temp piles.
- **Mutations:** do not deploy, switch live host configs, alter running infrastructure, or launch costly runs without explicit go-ahead. Keep `data/` and secrets out of Git.
- **Time:** no arbitrary time limits on research work or locks unless a physical constraint requires one.
- **Ownership:** researcher owns problem selection, checker and baseline audits, counterexample review, and public claims; collaborators handle implementation, replications, falsification, and boundary audits.

## Context

- Start from `README.md`, then hydrate from primary state: `git log -n 10 --oneline`, `lib/`, `system/`, and active `experiments/<name>/` (`spec.nix`, staged `.nix` plans, `check.py`, `score.py`).
- Search prior transcripts, `git log`, and `data/history/` conceptually—not just by keyword—before choosing experiments, graders, or revisiting designs ([Zhang & Khattab](https://alexzhang13.github.io/blog/2026/harness/), [Shao et al.](https://arxiv.org/html/2609.37725v1), [Hatchery](https://hatchery.build/blog/generating-retrieval-algorithms-at-test-time)).
- Keep working context disposable and theory reconstructable (Naur): reify active experiment splits, holdouts, and stop rules as pure Nix `spec.nix` plus staged plans (advancing via explicit accepted `snapshot` IDs, never leaking graders or sealed keys into `/work`); keep rejected alternatives in commit messages and unstarted ideas in raw transcripts, not summary markdowns.

## Principles

- **Systems & physics** *(OSTEP, Datacenter as a Computer, Lamport, Popek–Goldberg, Saltzer–Reed–Clark, red-blue pebbling, Ashby)*: reason from computation, memory, scaling, and causality. Measure compute, elapsed time, and human attention per accepted outcome; isolate hardware physics and inference limits as the only bottlenecks. Keep the core whiteboard-simple, make abstractions earn their place from telemetry, and design for the absence of any participant.
- **Authority & composition** *(Parnas, OCAP, noninterference, lambda calculus, Myhill–Nerode, bisimulation, Cook/Byzantine/AI Control)*: separate semantics from execution, capability from authority, judgment from acceptance, and the immutable substrate from experimental agent harnesses. Eliminate ambient authority; make delegation, attenuation, and confinement explicit. Anticipate interacting faults, strategic behavior, and asymmetric trust; distinguish participation, causal contribution, and utility.
- **Evidence & information** *(Shannon, Blackwell, de Finetti, MDL, PAC-Bayes, Bennett)*: preserve raw evidence losslessly and independently of interpretation—compress bytes, never filter semantics at write time, so later computation generates retrieval at test time. Derive verdicts from evidence; never store them. Retain counterexamples and make consequential claims reproducible.
- **Verification & testing** *(CEGIS, Monte Carlo, Las Vegas, Verus, Veil `~/.local/opt/veil`, Lean, [Joshi DST](https://martinfowler.com/articles/deterministic-simulation-testing.html), [Brooker](https://brooker.co.za/blog/2026/11/30/correctness.html) / [What Went Wrong](https://brooker.co.za/blog/2026/12/08/incorrectness.html), [Wayne](https://buttondown.com/hillelwayne/archive/formal-methods-theater/))*: prefer structural guarantees; examine safety and liveness independently; distinguish proved, tested, assumed, and unknown. Search for counterexamples before proving; prove when cheaper than exhaustive search; check running code over models and state exact proof bounds and environmental assumptions. Test every checker against valid alternate systems and deliberately broken variants for their intended reasons; control nondeterminism, inject faults, replay schedules. Compare choices from a common history with stated uncertainty; randomize search, never acceptance.
- **Craft & scaling** *(Sutton, Licklider, TigerStyle, [Dogan](https://rakyll.org/systems-research/), Hashimoto)*: prefer methods that scale with computation, and check whether error discovery and recovery scale with consequential computation; treat human-imposed structure as a hypothesis. Build to understand and revisit inherited abstractions. Use standard terms, locally recoverable meaning, explicit limits, simple control flow, dense assertions, and exact naming.
