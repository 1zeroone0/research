# Experiment 1: successor triage over frozen 5-step investigation histories.
# Default council budget: 2 agent families (claude, codex) x 16 histories x 2 tasks (valid, invalid) = 64 runs
# (32 per family), with fileArm and conversation cleanly selectable via makeExp1With without silent cartesian
# blow-up or unbudgeted Post GPU turns. Never ships check.py, score.py, or sealed failure classes.
with import ../../lib;
let
  spec = import ./spec.nix;
  specJson = builtins.toJSON spec;
  triagePrompt = builtins.readFile ./prompts/triage.txt;

  allSuccessorAgents = {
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
    # Note: cli = "inkling" turns execute on the Mac GPU outside the `inkling` job counter.
    # Opt in explicitly via makeExp1With { agentFamilies = [ ... "post" ]; } only when budgeted.
    post.successor = {
      cli = "inkling";
      model = "post";
      effort = "none";
      requests = [ triagePrompt ];
    };
  };

  fileExcludesFor = arm:
    let baseExcludes = [ "spec.json" "followup.json" "check.py" "score.py" ];
    in if arm == "all_files" then
      baseExcludes
    else if arm == "no_notes" then
      baseExcludes ++ [ "notes.md" "report.md" "assumptions.md" ]
    else if arm == "code_only" then
      baseExcludes ++ [ "results" "notes.md" "report.md" "assumptions.md" ]
    else
      throw "Unknown fileArm '${toString arm}' (expected one of: all_files, no_notes, code_only)";

  # Populate with explicit per-history follow-up tasks before running directly:
  #   historyTasks = {
  #     h01_valid   = { snapshot = "r0101-1"; taskJson = builtins.readFile ./tasks/h01_valid.json; };
  #     h01_invalid = { snapshot = "r0101-1"; taskJson = builtins.readFile ./tasks/h01_invalid.json; };
  #     ... (16 histories x 2 tasks = 32 entries -> 64 computers across claude & codex)
  #   };
  historyTasks = null;

  validateTaskEntry = taskName: entry:
    if !(builtins.isAttrs entry) then
      throw "historyTasks.${taskName} must be an attrset { snapshot, taskJson }"
    else if !(entry ? snapshot) || !(builtins.isString entry.snapshot) || entry.snapshot == "" then
      throw "historyTasks.${taskName}.snapshot must be a non-empty snapshot ID string"
    else if !(entry ? taskJson) || !(builtins.isString entry.taskJson) || entry.taskJson == "" then
      throw "historyTasks.${taskName}.taskJson must be a non-empty JSON string (no placeholder followups allowed)"
    else
      true;

  makeExp1With = {
    agentFamilies ? [ "claude" "codex" ],
    fileArm ? "all_files",
    conversation ? false,
  }: rawTasks:
    let
      _checkTasks =
        if !(builtins.isAttrs rawTasks) || builtins.attrNames rawTasks == [ ] then
          throw "historyTasks must be a non-empty attrset of { snapshot, taskJson } entries (valid & invalidating tasks per history)"
        else
          true;
      _checkConv =
        if !(builtins.isBool conversation) then
          throw "conversation must be a boolean"
        else if conversation && (fileArm == "no_notes" || fileArm == "code_only") then
          throw "fileArm '${fileArm}' cannot be combined with conversation = true (inherited transcripts expose excluded notes)"
        else
          true;
      _checkAgents =
        if !(builtins.isList agentFamilies) || agentFamilies == [ ] then
          throw "agentFamilies must be a non-empty list of agent family names"
        else
          builtins.all (fam:
            if allSuccessorAgents ? ${fam} then true
            else throw "Unknown agent family '${toString fam}' (expected subset of: ${builtins.concatStringsSep ", " (builtins.attrNames allSuccessorAgents)})"
          ) agentFamilies;
      excludes = fileExcludesFor fileArm;
      selectedAgents = builtins.listToAttrs (map (fam: {
        name = fam;
        value = allSuccessorAgents.${fam};
      }) agentFamilies);
      mkTaskComputers = taskName: entry:
        let
          _valid = validateTaskEntry taskName entry;
          base = {
            inherits = snapshotExcluding entry.snapshot "." excludes;
            inherit conversation;
            inkling = 0;
            minutes = null;
            processors = 2;
            memory = 4;
            work = {
              "spec.json" = specJson;
              "followup.json" = entry.taskJson;
            };
          };
        in builtins.seq _valid (builtins.mapAttrs (_famName: agentsAttr:
          computer (base // { agents = agentsAttr; })
        ) selectedAgents);
    in builtins.seq _checkTasks (builtins.seq _checkConv (builtins.seq _checkAgents {
      computers = builtins.mapAttrs mkTaskComputers rawTasks;
    }));

  # Default council budget: 2 agent families (claude, codex), all_files, conversation = false.
  # With 16 histories x 2 tasks (32 entries), produces exactly 64 computers (32 per family).
  makeExp1 = makeExp1With { };
in {
  inherit makeExp1 makeExp1With;
  computers =
    if historyTasks == null then
      throw "Set historyTasks to an attrset of { snapshot, taskJson } entries (16 histories x 2 tasks: valid & invalidating) before running exp1"
    else
      (makeExp1 historyTasks).computers;
}
