# Base LoRA Surgical Re-Read Circuit Probe Experiment:
# Trains read-only-weights Base in-memory LoRA adapters on strictly disjoint `colors` multi-hop
# training passages (`invalidation-lora-train-v1`, 48 pairs = 96 seqs, 32 steps), folds BF16-rounded
# deltas into `binkle.Batched` in RAM (zero disk writes), and runs the exact 30-arm `probe_reread.py`
# surgical circuit probe (`emb` vs `h5`, Visit-30 vs AttnRes bank, `3A/3B/Coda`, `f0`/`f1`,
# `h35` `3B x Coda` cancellation, and 5-state `out_query` `fw` weights) on unseen `pilot` `colors`
# and `pilot` `bosses` for both mechanistic adapter placements sequentially in one `inkling = 2`
# computer (~11 min + ~10 min = ~21 min total, zero concurrent FIFO wait):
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
    "probe_reread.py" = ./probe_reread.py;
    "train_lora_probe.py" = ./train_lora_probe.py;
    "train_lora_reread.py" = ./train_lora_reread.py;
    "spec.json" = specJson;
  };
in {
  computers.lora.reread = computer {
    inkling = 2;
    minutes = null;
    processors = 2;
    memory = 2;
    work = {
      inherit src;
      "spec.json" = specJson;
      "pairs.py" = ./pairs.py;
      "probe.py" = ./probe.py;
      "probe_reread.py" = ./probe_reread.py;
      "train_lora_probe.py" = ./train_lora_probe.py;
      "train_lora_reread.py" = ./train_lora_reread.py;
    };
    agents.main.requests = [
      "model /work/src /work/out/attn_middle base train_lora_reread.py attn_middle 32"
      "model /work/src /work/out/ctrl_middle base train_lora_reread.py ctrl_middle 32"
      "python3 /work/probe_reread.py --verify /work/out/attn_middle /work/out/ctrl_middle"
    ];
  };
}
