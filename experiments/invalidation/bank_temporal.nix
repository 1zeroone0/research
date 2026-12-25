# Dual-Regime Temporal-Refresh Bank: frozen 128-pair counterfactual bank per wording
# (Base & Post, Pass-3 visits 30..41 jointly: 16-mask age_joint [own m2 -> own m3],
# 16-mask cf_m2_joint [partner m2 -> own m3], 4 scalar anchors, 3-column [orig, flip, q1] scoring).
# Split into per-(wording, checkpoint) Inkling jobs into separate subdirs (/work/out/<w>-base,
# /work/out/<w>-post) so every job stays comfortably below the 1,800s collector timeout and 4 MiB
# output limit, with dev wordings (colors, bosses) and sealed holdout (cities) in separate isolated
# computers.
with import ../../lib;
let
  spec = import ./spec.nix;
  specJson = builtins.toJSON spec;
  src = {
    inkling = ../../lib/inkling;
    "passages.py" = ../base-or-post/passages.py;
    "wordings.json" = ../base-or-post/wordings.json;
    "pairs.py" = ./pairs.py;
    "measure_temporal.py" = ./measure_temporal.py;
    "spec.json" = specJson;
  };
  sharedWork = {
    inherit src;
    "spec.json" = specJson;
    "pairs.py" = ./pairs.py;
    "check_temporal.py" = ./check_temporal.py;
  };
  jobsFor = w: [
    "model /work/src /work/out/${w}-base base measure_temporal.py bank ${w}"
    "model /work/src /work/out/${w}-post post measure_temporal.py bank ${w}"
  ];
in {
  computers = {
    # Dev temporal bank computer (4 Inkling jobs: colors-base, colors-post, bosses-base, bosses-post).
    # Contains ONLY spec.wordings.dev (colors, bosses) — never holdout cities.
    dev.bank = computer {
      inkling = 2 * builtins.length spec.wordings.dev;
      minutes = null;
      processors = 2;
      memory = 2;
      work = sharedWork;
      agents.main.requests =
        (builtins.concatMap jobsFor spec.wordings.dev)
        ++ [ "python3 /work/check_temporal.py --spec /work/spec.json --forbid-holdout /work/out" ];
    };

    # Sealed holdout computers (2 Inkling jobs per holdout wording: cities-base, cities-post).
    # Physically isolated from dev bank snapshots.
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
          ++ [ "python3 /work/check_temporal.py --spec /work/spec.json /work/out" ];
      };
    }) spec.wordings.holdout);
  };
}
