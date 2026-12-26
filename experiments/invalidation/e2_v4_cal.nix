# E2 v4 calibration (inkling = 1, 0 paid agents). One Base job, planned to end by 1,590 s of the collector's 1,800 s:
# 1. Checks `fast_inkling.py` against `e2_run.py` on the GPU and times it. Slower than 2.3x r1663, or any parity failure,
#    skips training and still returns the template screen.
# 2. Screens 4 seven-token update templates on Base with 64 development facts at two lead lengths.
# 3. Trains one KL-anchored `attn_middle` adapter on the 112 S1_s0 facts (32 epochs, 1,000 s cap).
# 4. Evaluates the depth-0 grid, the epoch 8/16/24/32 checkpoints and the 18 prose documents.
# The second request re-derives the report from the raw arrays and fails if it differs from the one the job stored.
# All constants, gates and stop rules are in `Cal` in `e2_v4_cal.py`; the fact table is still `e2_spec.nix`'s.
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
    "fast_inkling.py" = ./fast_inkling.py;
    "e2_v4_cal.py" = ./e2_v4_cal.py;
    "e2_spec.json" = e2SpecJson;
  };
in {
  computers.e2.v4_cal = computer {
    inkling = 1;
    minutes = null;
    processors = 2;
    memory = 2;
    work = { inherit src; };
    agents.main.requests = [
      "model /work/src /work/out/cal base e2_v4_cal.py run"
      "python3 /work/src/e2_v4_cal.py --verify /work/out/cal"
    ];
  };
}
