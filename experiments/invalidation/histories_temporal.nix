# Multi-Model 128-Pair Temporal Bank Investigation Stage:
# Runs 12 independent 5-step isolated-VM investigators across all three frontier model families at
# `xhigh` (4 Neon + 4 Astra + 4 Opus 5.6), each cycling `(colors, bosses) x (age_joint, cf_m2_joint)`.
# Inherits strictly `/work/out` from `bank_temporal.nix`'s `dev.bank` (dev wordings only; never
# holdout shards and never check_temporal.py, score.py, or score_blind.py). Includes
# `computers.dev.bank = devBank` unchanged so `lab` recognizes the already-completed dev bank
# computer ID without re-running it and schedules all 12 child VMs immediately.
with import ../../lib;
let
  spec = import ./spec.nix;
  specJson = builtins.toJSON spec;
  investigatePrompt = builtins.readFile ./prompts/investigate_temporal.txt;
  devBank = (import ./bank_temporal.nix).computers.dev.bank;
  devWordings = spec.wordings.dev;
  regimes = [ "age_joint" "cf_m2_joint" ];
  pad2 = n: if n < 10 then "0${toString n}" else toString n;

  families = [
    { cli = "agy";    model = "gemini-4-neon-xhigh"; effort = "xhigh"; }
    { cli = "codex";  model = "gpt-6.3-astra";       effort = "xhigh"; }
    { cli = "claude"; model = "claude-opus-5-6";     effort = "xhigh"; }
  ];

  slices = builtins.concatMap (w:
    map (r: { primary_wording = w; primary_regime = r; }) regimes
  ) devWordings;
  nSlices = builtins.length slices;

  mkOne = idx:
    let
      num = idx + 1;
      hid = "t${pad2 num}";
      famIdx = idx / nSlices;
      sliceIdx = idx - famIdx * nSlices;
      fam = builtins.elemAt families famIdx;
      slice = builtins.elemAt slices sliceIdx;
      brief = {
        history_id = hid;
        inherit (slice) primary_wording primary_regime;
        seed = "${spec.seed}/temporal/${hid}";
      };
    in {
      name = hid;
      value = computer {
        inherits = state devBank "out";
        inkling = 0;
        minutes = null;
        processors = 2;
        memory = 4;
        sample = num;
        work = {
          "spec.json" = specJson;
          "pairs.py" = ./pairs.py;
          "inkrun.py" = ../../lib/inkling/inkrun.py;
          "brief.json" = builtins.toJSON brief;
        };
        agents.main = fam // {
          requests = [ investigatePrompt ];
        };
      };
    };
in {
  computers = {
    dev.bank = devBank;
    histories = builtins.listToAttrs (builtins.genList mkOne (builtins.length families * nSlices));
  };
}
