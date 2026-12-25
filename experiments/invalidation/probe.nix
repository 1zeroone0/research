# Pass-3 conservation & temporal-staleness follow-up probe:
# Exact same 32 pilot counterfactual pairs per dev wording (colors, bosses), Base & Post,
# measuring all 34 conservation, iteration-age (m2 vs m3), message-source (h11/h23 vs h17/h29),
# joint counterfactual, pre-loop (h5, emb) split, and midpoint h35 position-decomposition arms.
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
    "spec.json" = specJson;
  };
in {
  computers.probe.pass3 = computer {
    inkling = 2;
    minutes = null;
    processors = 2;
    memory = 2;
    work = {
      inherit src;
      "spec.json" = specJson;
      "pairs.py" = ./pairs.py;
      "probe.py" = ./probe.py;
    };
    agents.main.requests = [
      "model /work/src /work/out/base base probe.py pilot"
      "model /work/src /work/out/post post probe.py pilot"
      "python3 /work/probe.py --verify /work/out"
    ];
  };
}
