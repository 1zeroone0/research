# Mining Stage 2: 16 independent 5-step Inkling investigations inheriting strictly from the dev bank
# (`snapshot bankSnapshot "out"` -> colors & bosses only, never holdout cities).
with import ../../lib;
let
  spec = import ./spec.nix;
  specJson = builtins.toJSON spec;
  investigatePrompt = builtins.readFile ./prompts/investigate.txt;
  halfNames = builtins.attrNames spec.halves;
  devWordings = spec.wordings.dev;
  pad2 = n: if n < 10 then "0${toString n}" else toString n;

  families = [
    { cli = "claude"; model = "claude-opus-5-6"; effort = "high"; }
    { cli = "codex"; model = "gpt-6.3-astra"; effort = "high"; }
    { cli = "agy"; model = "gemini-4-neon-high"; effort = "high"; }
  ];

  # Set to the accepted dev bank snapshot ID (from `lab snapshot ...`) before running directly.
  bankSnapshot = null;

  makeHistories = snapId:
    let
      nHist = spec.splits.histories;
      mkOne = idx:
        let
          num = idx + 1;
          hid = "h${pad2 num}";
          fam = builtins.elemAt families (idx - (idx / builtins.length families) * builtins.length families);
          wording = builtins.elemAt devWordings (idx - (idx / builtins.length devWordings) * builtins.length devWordings);
          half = builtins.elemAt halfNames ((idx / builtins.length devWordings) - ((idx / builtins.length devWordings) / builtins.length halfNames) * builtins.length halfNames);
          brief = {
            history_id = hid;
            inherit wording half;
            seed = "${spec.seed}/${hid}";
          };
        in {
          name = hid;
          value = computer {
            inherits = snapshot snapId "out";
            inkling = 0;
            minutes = null;
            processors = 2;
            memory = 4;
            sample = num;
            work = {
              "spec.json" = specJson;
              "brief.json" = builtins.toJSON brief;
              "pairs.py" = ./pairs.py;
              "check.py" = ./check.py;
              "score.py" = ./score.py;
            };
            agents.main = fam // {
              requests = [ investigatePrompt ];
            };
          };
        };
    in {
      computers.histories = builtins.listToAttrs (builtins.genList mkOne nHist);
    };
in {
  inherit makeHistories;
  computers =
    if bankSnapshot == null then
      throw "Set bankSnapshot to the accepted bank snapshot ID (from lab snapshot ...) before running histories"
    else
      (makeHistories bankSnapshot).computers;
}
