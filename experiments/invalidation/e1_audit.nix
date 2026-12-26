# E1 Full Clean 2x2 Distinct-Value Revision Audit:
# 1. Runs unmodified Base and IMMEDIATELY enforces `--check-base-gate` (aborts before any LoRA training
#    if Base fails minBaseCornerAcc=0.75 or minBaseGraphAcc=0.60 on fresh `cities` or `months`).
# 2. Runs 3 independent seeds (s0=r1653 draw/init, s1/s2=fresh prospective draws) x {attn_middle, ctrl_middle}
#    at preserved r1653 32-step dose (16 disjoint colors pairs x 2 directions) sequentially in one
#    `inkling = 7` computer (zero concurrent GPU FIFO wait, zero paid LLM spend).
# 3. Enforces fail-closed `--verify --require-prose --check-base-gate --require-complete` across all
#    7 models x 2 wordings + 7 prose shards and emits graph-clustered paired contrasts & verdict.
with import ../../lib;
let
  spec = import ./spec.nix;
  e1Spec = import ./e1_spec.nix;
  specJson = builtins.toJSON spec;
  e1SpecJson = builtins.toJSON e1Spec;
  src = {
    inkling = ../../lib/inkling;
    "passages.py" = ../base-or-post/passages.py;
    "wordings.json" = ../base-or-post/wordings.json;
    "tasks.json" = ../skipped-visits/tasks.json;
    "pairs.py" = ./pairs.py;
    "probe.py" = ./probe.py;
    "probe_reread.py" = ./probe_reread.py;
    "train_lora_probe.py" = ./train_lora_probe.py;
    "train_lora_reread.py" = ./train_lora_reread.py;
    "e1_pairs.py" = ./e1_pairs.py;
    "e1_check.py" = ./e1_check.py;
    "e1_run.py" = ./e1_run.py;
    "spec.json" = specJson;
    "e1_spec.json" = e1SpecJson;
  };
in {
  computers.e1.audit = computer {
    inkling = 7;
    minutes = null;
    processors = 2;
    memory = 2;
    work = {
      inherit src;
      "spec.json" = specJson;
      "e1_spec.json" = e1SpecJson;
      "passages.py" = ../base-or-post/passages.py;
      "wordings.json" = ../base-or-post/wordings.json;
      "pairs.py" = ./pairs.py;
      "e1_pairs.py" = ./e1_pairs.py;
      "e1_check.py" = ./e1_check.py;
    };
    agents.main.requests = [
      "model /work/src /work/out/base base e1_run.py base"
      "python3 /work/e1_check.py --verify --require-prose --check-base-gate /work/out/base"
      "model /work/src /work/out/attn_middle_s0 base e1_run.py attn_middle s0"
      "model /work/src /work/out/ctrl_middle_s0 base e1_run.py ctrl_middle s0"
      "model /work/src /work/out/attn_middle_s1 base e1_run.py attn_middle s1"
      "model /work/src /work/out/ctrl_middle_s1 base e1_run.py ctrl_middle s1"
      "model /work/src /work/out/attn_middle_s2 base e1_run.py attn_middle s2"
      "model /work/src /work/out/ctrl_middle_s2 base e1_run.py ctrl_middle s2"
      "python3 /work/e1_check.py --verify --require-prose --check-base-gate --require-complete /work/out"
    ];
  };
}
