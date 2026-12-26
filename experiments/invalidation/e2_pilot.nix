# E2 (v2) 1-Seed Depth-0 Pilot (s0: base + S1_s0 + S2_s0, inkling = 3, 0 paid agents):
# 1. Runs unmodified Base on s0 (5,376 prompts + length-equalized 1x/2x/3x rep + 18 prose docs, ~2.2 min).
# 2. Trains S1_s0 and S2_s0 matched-dose attn_middle adapters (112 disjoint facts each, 96 EOT-segment-isolated
#    packed steps = 12 epochs, stored-half iso checkpoints [24, 48, 72, 96] + placebo-half uniform-length
#    1x/2x/3x rep + 18 prose docs; ~11.5-13.5 min/job, >450s below the 1,800s Mac collector ceiling).
# 3. Enforces fail-closed evidence integrity `--verify --require-prose --require-iso` and prints the full
#    pilot depth-0 per-split gate, secondary iso-log-odds curve, and advancement verdict
#    (`PILOT_PROCEED_TO_FULL` vs `PILOT_EARLY_STOP_NOT_STICKY` / `PROSE_DEGRADED` / `DEPTH0_GATE_FAIL`)
#    without falsely marking an informative pilot early-stop as an evidence-integrity failure.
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
  computers.e2.pilot = computer {
    inkling = 3;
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
      "python3 /work/e2_check.py --verify --require-prose --require-iso /work/out"
    ];
  };
}
