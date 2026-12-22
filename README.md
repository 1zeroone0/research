# Research

What a computation leaves behind can be kept as data, a summary, code, a changed environment or changed weights. **How interchangeable are those places, and when is each worth its cost?**

Two levels, studied side by side:

- **Many computations.** Agents built on frontier models, each disposable, building on what earlier ones left behind.
- **One computation.** Inkling 2 Mini Base, a learned model small enough to open up. Can it learn to compose the environment it computes in, including where to keep what it works out?

Both come down to one comparison: the same computation in a plain environment and in one shaped by earlier work, before and after training on it.

The computer the work runs on is part of the question, so it lives here too, as code. **A computer is the boundary,** a virtual machine with its own kernel: agents in one computer share all of its state, and two computers being compared share nothing observable.

| Folder | Holds |
|---|---|
| `system/` | The computer: each host's setup, the programs, and their proofs and tests. It decides what is allowed and records what happened. |
| `lib/` | Code that more than one experiment uses. It is how an experiment asks the system for something, and it grants no authority of its own. |
| `experiments/` | One folder per question: the plan, the code and the result. |

`data/` is on disk but never in Git: weights, runs and history.

## How an experiment works

1. Write the plan as code, and record its fingerprint before anything runs.
2. Vary declared fields of one computer. Nothing else may differ between the computers being compared.
3. Compare what followed, counting the cost of producing, storing and using whatever was inherited. Sample each computer more than once, to know how much it varies by itself.
4. Publish the plan and the result together, after every run that depends on them has ended.

Every run records what was specified, what was permitted, what occurred and what survived. What made the difference comes only from comparing.

```sh
system/hosts/mac/run.sh inheritance      # print the plan and what it could cost at most
system/hosts/mac/run.sh inheritance go   # carry it out; it can stop anywhere and be run again
```

## Check the system

A check is an experiment on the checker: it has to accept the real system, accept one built differently, and reject each broken one for its own reason. Every bug found becomes a broken one.

```sh
cd system
cargo test --release    # the request log, cut at every byte; the runner, through every history of a small plan
python3 tests/runner.py # breaks the runner in seven ways; the test above must reject each for its own reason
cargo clean -p lab-core && cargo verus verify   # the proofs, always from scratch: a cached run prints nothing
tests/run.sh            # in throwaway virtual machines on the Minisforum: breaking out, and telling two equal computers apart
```
