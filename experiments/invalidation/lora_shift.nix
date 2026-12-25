# Base LoRA Mechanistic Shift Experiment:
# Trains read-only-weights Base in-memory LoRA adapters on strictly disjoint `colors` multi-hop
# training passages (`invalidation-lora-train-v1`, 48 pairs = 96 seqs, 32 steps), folds BF16-rounded
# deltas into `binkle.Batched` in RAM (zero disk writes), and runs the exact 34-arm `probe.py`
# Pass-3 Conservation Probe on unseen `pilot` `colors` (in-domain) and `pilot` `bosses`
# (cross-wording transfer) for two mechanistic adapter placements:
#   1. attn_middle: layers 6..17 attention projections (`attn.wq_du.weight`, `attn.wo_ud.weight`)
#   2. ctrl_middle: layers 6..17 loop controllers (`controllers.{attn,k,v,mlp}.{down,forget,gain}_weight`)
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
  computers.lora.shift = computer {
    inkling = 2;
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
      "model /work/src /work/out/attn_middle base train_lora_probe.py attn_middle 32"
      "model /work/src /work/out/ctrl_middle base train_lora_probe.py ctrl_middle 32"
      "python3 /work/probe.py --verify /work/out/attn_middle /work/out/ctrl_middle"
    ];
  };
}
