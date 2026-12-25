# Mining Stage 1: frozen 128-pair counterfactual bank (Base & Post, 3A & 3B, 16 channel masks).
# Split into per-wording Inkling jobs so every job output stays well below 4 MiB, with dev wordings
# (colors, bosses) and sealed holdout (cities) placed in separate isolated computers.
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
  sharedWork = {
    inherit src;
    "spec.json" = specJson;
    "pairs.py" = ./pairs.py;
    "check.py" = ./check.py;
    "score.py" = ./score.py;
  };
  jobFor = w: "model /work/src /work/out/${w} pair:base:post measure.py bank ${w}";
in {
  computers = {
    # Dev bank computer: snapshot its `/work/out` via `lab snapshot <run>` to feed histories.nix.
    # Contains ONLY spec.wordings.dev (colors, bosses) — never holdout cities.
    dev.bank = computer {
      inkling = builtins.length spec.wordings.dev + 2;
      minutes = null;
      processors = 2;
      memory = 2;
      work = sharedWork;
      agents.main.requests =
        (map jobFor spec.wordings.dev)
        ++ [ "python3 /work/check.py --spec /work/spec.json /work/out" ];
    };

    # Sealed holdout computers: physically isolated from dev bank snapshots.
    holdout = builtins.listToAttrs (map (w: {
      name = w;
      value = computer {
        inkling = 2;
        minutes = null;
        processors = 2;
        memory = 2;
        work = sharedWork;
        agents.main.requests = [
          (jobFor w)
          "python3 /work/check.py --spec /work/spec.json /work/out"
        ];
      };
    }) spec.wordings.holdout);
  };
}
