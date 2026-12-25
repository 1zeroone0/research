# Standalone `ctrl_middle` (32 steps) Base LoRA Mechanistic Shift run.
# Complements completed `r1598` `attn_middle` (`r1598-04c416cb485b7a9a`) without re-running it,
# with per-matrix `weight_delta_stats` enabled in `train_log.json`.
with import ../../lib;
let
  spec = import ./spec.nix;
  specJson = builtins.toJSON spec;
  src = {
    inkling = ../../lib/inkling;
    "passages.py" = ../base-or-post/passages.py;
    "wordings.json" = ../base-or-post/wordings.json;
    "pairs.py" = ./pairs.py;
    "probe.py" = ./probe.py;
    "train_lora_probe.py" = ./train_lora_probe.py;
    "spec.json" = specJson;
  };
in {
  computers.lora.ctrl_middle = computer {
    inkling = 1;
    minutes = null;
    processors = 2;
    memory = 2;
    work = {
      inherit src;
      "spec.json" = specJson;
      "pairs.py" = ./pairs.py;
      "probe.py" = ./probe.py;
      "train_lora_probe.py" = ./train_lora_probe.py;
    };
    agents.main.requests = [
      "model /work/src /work/out/ctrl_middle base train_lora_probe.py ctrl_middle 32"
      "python3 /work/probe.py --verify /work/out/ctrl_middle"
    ];
  };
}
