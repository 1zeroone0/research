# Mining Stage 1: frozen 128-pair counterfactual bank (Base & Post, 3A & 3B, 16 channel masks).
# Split into per-(wording, checkpoint) Inkling jobs into separate subdirs (/work/out/<w>-base,
# /work/out/<w>-post) so every job stays well below the 1,800s collector timeout and 4 MiB output limit,
# with dev wordings (colors, bosses) and sealed holdout (cities) in separate isolated computers.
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
  };
  jobsFor = w: [
    "model /work/src /work/out/${w}-base base measure.py bank ${w}"
    "model /work/src /work/out/${w}-post post measure.py bank ${w}"
  ];
in {
  computers = {
    # Dev bank computer: snapshot its `/work/out` via `lab snapshot <run>` to feed histories.nix.
    # Contains ONLY spec.wordings.dev (colors, bosses) — never holdout cities.
    dev.bank = computer {
      inkling = 2 * builtins.length spec.wordings.dev;
      minutes = null;
      processors = 2;
      memory = 2;
      work = sharedWork;
      agents.main.requests =
        (builtins.concatMap jobsFor spec.wordings.dev)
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
        agents.main.requests =
          (jobsFor w)
          ++ [ "python3 /work/check.py --spec /work/spec.json /work/out" ];
      };
    }) spec.wordings.holdout);
  };
}
