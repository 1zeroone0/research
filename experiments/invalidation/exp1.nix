# Experiment 1: factorial successor sweep over frozen 5-step investigation histories.
# Crosses agent families (claude, codex, agy, Post), StrictFresh file arms (`snapshotExcluding`),
# and cross-agent/cross-CLI conversation visibility (`conversation = { read = true; unseen = false; }`).
with import ../../lib;
let
  spec = import ./spec.nix;
  specJson = builtins.toJSON spec;
  triagePrompt = builtins.readFile ./prompts/triage.txt;
  pad2 = n: if n < 10 then "0${toString n}" else toString n;

  successorAgents = {
    claude.successor = {
      cli = "claude";
      model = "claude-opus-5-6";
      effort = "high";
      requests = [ triagePrompt ];
    };
    codex.successor = {
      cli = "codex";
      model = "gpt-6.3-astra";
      effort = "high";
      requests = [ triagePrompt ];
    };
    agy.successor = {
      cli = "agy";
      model = "gemini-4-neon-high";
      effort = "high";
      requests = [ triagePrompt ];
    };
    Post.successor = {
      cli = "inkling";
      model = "post";
      effort = "none";
      requests = [ triagePrompt ];
    };
  };

  # Set to accepted history snapshot IDs (list or attrset from `lab snapshot ...`) before running directly.
  historySnapshots = null;

  normalizeHistoryMap = raw:
    if builtins.isList raw then
      builtins.listToAttrs (builtins.genList (i: {
        name = "h${pad2 (i + 1)}";
        value = builtins.elemAt raw i;
      }) (builtins.length raw))
    else if builtins.isAttrs raw then
      raw
    else
      throw "historySnapshots must be a list or attrset of snapshot IDs";

  makeExp1 = rawSnapshots:
    let
      histMap = normalizeHistoryMap rawSnapshots;
      histNames = builtins.attrNames histMap;
      _check =
        if histNames == [ ] then
          throw "historySnapshots must contain at least one snapshot ID"
        else
          true;
      mkSweep = histName: entry:
        let
          snapId = if builtins.isAttrs entry then entry.snapshot else entry;
          followup =
            if builtins.isAttrs entry && entry ? followup then
              entry.followup
            else
              {
                history_id = histName;
                spec_version = spec.version;
              };
          base = {
            inkling = 0;
            minutes = null;
            processors = 2;
            memory = 4;
            work = {
              "spec.json" = specJson;
              "followup.json" = builtins.toJSON followup;
            };
          };
          fileArms = {
            all_files = snapshotExcluding snapId "." [ "spec.json" "followup.json" ];
            no_notes = snapshotExcluding snapId "." [ "spec.json" "followup.json" "notes.md" "report.md" "assumptions.md" ];
            code_only = snapshotExcluding snapId "." [ "spec.json" "followup.json" "results" "notes.md" "report.md" "assumptions.md" ];
          };
        in factorial base {
          inherits = fileArms;
          conversation = {
            read = true;
            unseen = false;
          };
          agents = successorAgents;
        };
    in builtins.seq _check {
      computers = builtins.mapAttrs mkSweep histMap;
    };
in {
  inherit makeExp1;
  computers =
    if historySnapshots == null then
      throw "Set historySnapshots to the accepted history snapshot IDs (from lab snapshot ...) before running exp1"
    else
      (makeExp1 historySnapshots).computers;
}
