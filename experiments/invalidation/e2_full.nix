# E2 (v2) Full 3-Seed Crossed Weight-vs-Context Fact Revocation Experiment (s0, s1, s2; inkling = 7, 0 paid agents):
# 1. Evaluates unmodified Base on s0 (5,376 prompts + equalized 1x/2x/3x rep + 18 prose docs, ~2.2 min).
# 2. Runs s0 (S1_s0 + S2_s0 with stored-half [24, 48, 72, 96] checkpoints + placebo-half uniform-length 1x/2x/3x rep)
#    and IMMEDIATELY enforces `--check-pilot-gate` (exiting non-zero and HALTING before s1/s2 on ANY of
#    PILOT_EARLY_STOP_NOT_STICKY, PROSE_DEGRADED, DEPTH0_GATE_FAIL, or KEEP_CONTROL_FAIL!).
# 3. Runs fresh prospective seeds s1 (S1_s1, S2_s1) and s2 (S1_s2, S2_s2) sequentially in one `inkling = 7`
#    computer (~10.6-13.5 min/job, ~1.2-1.7 MB/job, zero concurrent GPU wait, zero paid LLM spend).
# 4. Enforces fail-closed `--verify --require-prose --require-iso --check-gates --require-complete`
#    across all 3 seeds x (S1, S2) + base and emits causal verdict + paired 95% CIs + exact two-sided McNemar p.
with import ../../lib;
let
  e2Spec = import ./e2_spec.nix;
  e2SpecJson = builtins.toJSON e2Spec;
  src = {
    inkling = ../../lib/inkling;
    "passages.py" = ../base-or-post/passages.py;
    "wordings.json" = ../base-or-post/wordings.json;
    "tasks.json" = ../skipped-visits/tasks.json;
    "pairs.py" = ./pairs.py;
    "probe.py" = ./probe.py;
    "probe_reread.py" = ./probe_reread.py;
    "train_lora_probe.py" = ./train_lora_probe.py;
    "e1_spec.nix" = ./e1_spec.nix;
    "e2_facts.py" = ./e2_facts.py;
    "e2_check.py" = ./e2_check.py;
    "e2_run.py" = ./e2_run.py;
    "e2_spec.json" = e2SpecJson;
  };
in {
  computers.e2.full = computer {
    inkling = 7;
    minutes = null;
    processors = 2;
    memory = 2;
    work = {
      inherit src;
      "e2_spec.json" = e2SpecJson;
      "e1_spec.nix" = ./e1_spec.nix;
      "passages.py" = ../base-or-post/passages.py;
      "wordings.json" = ../base-or-post/wordings.json;
      "pairs.py" = ./pairs.py;
      "e2_facts.py" = ./e2_facts.py;
      "e2_check.py" = ./e2_check.py;
    };
    agents.main.requests = [
      "model /work/src /work/out/base base e2_run.py base s0"
      "model /work/src /work/out/S1_s0 base e2_run.py train S1 s0 --with-iso"
      "model /work/src /work/out/S2_s0 base e2_run.py train S2 s0 --with-iso"
      "python3 /work/e2_check.py --verify --require-prose --require-iso --check-pilot-gate /work/out"
      "model /work/src /work/out/S1_s1 base e2_run.py train S1 s1 --no-iso"
      "model /work/src /work/out/S2_s1 base e2_run.py train S2 s1 --no-iso"
      "model /work/src /work/out/S1_s2 base e2_run.py train S1 s2 --no-iso"
      "model /work/src /work/out/S2_s2 base e2_run.py train S2 s2 --no-iso"
      "python3 /work/e2_check.py --verify --require-prose --require-iso --check-gates --require-complete /work/out"
    ];
  };
}
