# Gate 0 pilot: 32 matched counterfactual pairs per dev wording (colors, bosses),
# visits 30..35 (3A) & 36..41 (3B), all 16 {q, k, v, mlp} message masks, Base & Post.
# Runs one checkpoint per Inkling job into separate subdirs (/work/out/base, /work/out/post)
# so every job stays comfortably below the 1,800s collector timeout.
with import ../../lib;
let
  spec = import ./spec.nix;
  specJson = builtins.toJSON spec;
  src = {
    inkling = ../../lib/inkling;
    "passages.py" = ../base-or-post/passages.py;
    "wordings.json" = ../base-or-post/wordings.json;
    "pairs.py" = ./pairs.py;
    "measure.py" = ./measure.py;
    "spec.json" = specJson;
  };
in {
  computers.pilot.gate0 = computer {
    inkling = 2;
    minutes = null;
    processors = 2;
    memory = 2;
    work = {
      inherit src;
      "spec.json" = specJson;
      "pairs.py" = ./pairs.py;
      "check.py" = ./check.py;
    };
    agents.main.requests = [
      "model /work/src /work/out/base base measure.py pilot"
      "model /work/src /work/out/post post measure.py pilot"
      "python3 /work/check.py --spec /work/spec.json --gate0 /work/out"
    ];
  };
}
