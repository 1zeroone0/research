# Coda-only (`L18..23` `attn.wq_du` + `attn.wo_ud`, 12 matrices = 1.03M params) Base LoRA
# + 30-Arm `probe_reread` Circuit Ablation.
# Direct counterfactual to `r1653` (`attn_middle` & `ctrl_middle` in `L6..17`): tests whether
# training the frozen dereference Coda instead of the middle pointer loop transfers to unseen
# `bosses` and whether it shifts foil leakage (`|f1|/|f0|`) or live `emb@fact_pos` revisability.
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
    "probe_reread.py" = ./probe_reread.py;
    "train_lora_probe.py" = ./train_lora_probe.py;
    "train_lora_reread.py" = ./train_lora_reread.py;
    "spec.json" = specJson;
  };
in {
  computers.lora.coda_reread = computer {
    inkling = 1;
    minutes = null;
    processors = 2;
    memory = 2;
    work = {
      inherit src;
      "spec.json" = specJson;
      "pairs.py" = ./pairs.py;
      "probe_reread.py" = ./probe_reread.py;
      "train_lora_reread.py" = ./train_lora_reread.py;
    };
    agents.main.requests = [
      "model /work/src /work/out/coda_attn base train_lora_reread.py coda_attn 32"
      "python3 /work/probe_reread.py --verify /work/out/coda_attn"
    ];
  };
}
