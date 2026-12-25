# Prospective blind-prediction swarm wave (Opus 5.6 arm) against frozen pilot snapshot r1580-1.
# Inherits ONLY `/work/out` from r1580-1 (colors & bosses pilot shards, base & post) + unmodified
# `lib/inkling/inkrun.py` + `spec.json` + `pairs.py`. Never leaks check.py, score.py, probe.py, or cities.
# Runs 3 Claude Opus 5.6 (xhigh) VMs strictly offline (`network = "none"`) for head-to-head comparison
# alongside the 3 Neon (r1590/92/93) and 3 Astra (r1589/91/94) blind-prediction VMs.
with import ../../lib;
let
  spec = import ./spec.nix;
  specJson = builtins.toJSON spec;
  prompt = builtins.readFile ./prompts/blind_predict.txt;
  pilotSnapshot = "r1580-1";

  specs = [
    { id = "opus01"; cli = "claude"; model = "claude-opus-5-6"; effort = "xhigh"; sample = 11; }
    { id = "opus02"; cli = "claude"; model = "claude-opus-5-6"; effort = "xhigh"; sample = 12; }
    { id = "opus03"; cli = "claude"; model = "claude-opus-5-6"; effort = "xhigh"; sample = 13; }
  ];

  mkOne = s: {
    name = s.id;
    value = computer {
      inherits = snapshot pilotSnapshot "out";
      inkling = 0;
      minutes = null;
      processors = 2;
      memory = 4;
      sample = s.sample;
      work = {
        "spec.json" = specJson;
        "pairs.py" = ./pairs.py;
        "inkrun.py" = ../../lib/inkling/inkrun.py;
        "brief.json" = builtins.toJSON {
          investigator_id = s.id;
          snapshot = pilotSnapshot;
          seed = "${spec.seed}/blind/${s.id}";
        };
      };
      agents.main = {
        cli = s.cli;
        model = s.model;
        effort = s.effort;
        requests = [ prompt ];
      };
    };
  };
in {
  computers.blind = builtins.listToAttrs (map mkOne specs);
}
