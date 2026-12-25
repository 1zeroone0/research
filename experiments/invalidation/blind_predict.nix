# Prospective blind-prediction swarm wave against frozen pilot snapshot r1580-1.
# Inherits ONLY `/work/out` from r1580-1 (colors & bosses pilot shards, base & post) + unmodified
# `lib/inkling/inkrun.py` + `spec.json` + `pairs.py`. Never leaks check.py, score.py, probe.py, or cities.
# Runs 3 Neon (agy xhigh) + 3 Astra (codex xhigh) completely blind to the concurrent 34-arm probe.
with import ../../lib;
let
  spec = import ./spec.nix;
  specJson = builtins.toJSON spec;
  prompt = builtins.readFile ./prompts/blind_predict.txt;
  pilotSnapshot = "r1580-1";

  specs = [
    { id = "neon01"; cli = "agy";   model = "gemini-4-neon-xhigh"; effort = "xhigh"; sample = 11; }
    { id = "neon02"; cli = "agy";   model = "gemini-4-neon-xhigh"; effort = "xhigh"; sample = 12; }
    { id = "neon03"; cli = "agy";   model = "gemini-4-neon-xhigh"; effort = "xhigh"; sample = 13; }
    { id = "astra01"; cli = "codex"; model = "gpt-6.3-astra";      effort = "xhigh"; sample = 11; }
    { id = "astra02"; cli = "codex"; model = "gpt-6.3-astra";      effort = "xhigh"; sample = 12; }
    { id = "astra03"; cli = "codex"; model = "gpt-6.3-astra";      effort = "xhigh"; sample = 13; }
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
