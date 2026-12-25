# Surgical 30-arm Pass-3 fact re-reading & h35 conflict-recovery circuit probe:
# Exact same 32 pilot counterfactual pairs per dev wording (colors, bosses), Base & Post.
# Splits (emb vs h5), (Visit-30 entry vs AttnRes bank), (3A / 3B / Coda stage lattice),
# (f0 target vs f1 alternate fact slot), (h35 into 3B vs Coda AttnRes), and records
# exact 5-state out_query AttnRes weights [emb, h5, h35, h41, h47] at q2_pred_pos.
with import ../../lib;
let
  spec = import ./spec.nix;
  specJson = builtins.toJSON spec;
  src = {
    inkling = ../../lib/inkling;
    "passages.py" = ../base-or-post/passages.py;
    "wordings.json" = ../base-or-post/wordings.json;
    "pairs.py" = ./pairs.py;
    "probe_reread.py" = ./probe_reread.py;
    "spec.json" = specJson;
  };
in {
  computers.probe.reread = computer {
    inkling = 2;
    minutes = null;
    processors = 2;
    memory = 2;
    work = {
      inherit src;
      "spec.json" = specJson;
      "pairs.py" = ./pairs.py;
      "probe_reread.py" = ./probe_reread.py;
    };
    agents.main.requests = [
      "model /work/src /work/out/base base probe_reread.py pilot"
      "model /work/src /work/out/post post probe_reread.py pilot"
      "python3 /work/probe_reread.py --verify /work/out"
    ];
  };
}
