# E1 Base Gate Stage: evaluates unmodified pinned Inkling-2-Mini-Base on
# 128 fresh `cities` 2x2 graphs + 128 disjoint `months` 2x2 graphs + 18 off-task prose docs,
# then enforces `--check-base-gate` (fail-closed exit 1 if corner_acc < 0.75 or graph_acc < 0.60).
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
  computers.e1.base = computer {
    inkling = 1;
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
    ];
  };
}
