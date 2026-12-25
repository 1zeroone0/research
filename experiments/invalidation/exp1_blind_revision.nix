# Experiment 1 — All-3-Model Successor Revisability Factorial (Persistence x Model Family).
# Evaluates how successor investigators revise beliefs and make blind predictions for the unseen
# 30-arm `probe_reread` circuit probe after receiving verified 34-arm `r1581` dev-set evidence
# (`r1581_dev_summary.json`, dev wordings only; no unseen probe outputs, no holdout, no graders).
#
# Reuses completed blind-prediction parents `neon03` (r1593), `astra03` (r1594), and `opus03` (r1624)
# verbatim via `computers.parents` (identical content-addressed IDs -> ZERO parent re-execution).
# Uses `revision_brief.json` (never colliding with inherited parent `brief.json` under `tar --keep-old-files`).
#
# 21-VM Persistence Factorial (`computers.revision`, inkling = 0, minutes = null, processors = 2, memory = 3):
#   - 3 full_conv  (same-family `fork parent { conversation = true; ... }`: neon03->neon, astra03->astra, opus03->opus)
#   - 6 files_only (`fork parent { conversation = false; ... }`: 3 same-family + 3 cross-family)
#   - 6 code_only  (`stateExcluding parent "." [ "report.md" "notes.md" "predictions.json" ]`, conversation = false)
#   - 6 fresh      (`snapshot "r1580-1" "out"`, conversation = false, {neon, astra, opus} x {sample 21, 22};
#                   neon/astra fresh s21/22 reuse completed r1599..r1602 verbatim!)
with import ../../lib;
let
  blind = import ./blind_predict.nix;
  blindOpus = import ./blind_predict_opus.nix;
  spec = import ./spec.nix;
  specJson = builtins.toJSON spec;
  revisePrompt = builtins.readFile ./prompts/revise_blind.txt;
  r1581Json = ./r1581_dev_summary.json;
  pilotSnapshot = "r1580-1";

  pNeon = blind.computers.blind.neon03;
  pAstra = blind.computers.blind.astra03;
  pOpus = blindOpus.computers.blind.opus03;

  parentMap = {
    neon03 = pNeon;
    astra03 = pAstra;
    opus03 = pOpus;
  };

  agentSpecs = {
    neon  = { cli = "agy";    model = "gemini-4-neon-xhigh"; effort = "xhigh"; };
    astra = { cli = "codex";  model = "gpt-6.3-astra";       effort = "xhigh"; };
    opus  = { cli = "claude"; model = "claude-opus-5-6";     effort = "xhigh"; };
  };

  mkMainAgent = fam: {
    main = agentSpecs.${fam} // {
      requests = [ revisePrompt ];
    };
  };

  mkBrief = id: builtins.toJSON {
    investigator_id = id;
    snapshot = pilotSnapshot;
    seed = "${spec.seed}/revision/${id}";
  };

  # Use `revision_brief.json` on inherited VMs so `make@` `tar --keep-old-files` never collides
  # with the parent's existing `/work/brief.json`.
  revWorkOverlay = id: {
    "r1581_dev_summary.json" = r1581Json;
    "revision_brief.json" = mkBrief id;
  };

  # 1. full_conv: same-family continuation inheriting both /work and parent conversation thread.
  mkFullConv = parentKey: fam:
    let
      id = "${parentKey}_full_conv_${fam}";
      parent = parentMap.${parentKey};
    in {
      name = id;
      value = fork parent {
        conversation = true;
        inkling = 0;
        minutes = null;
        processors = 2;
        memory = 3;
        sample = 1;
        work = revWorkOverlay id;
        agents = mkMainAgent fam;
      };
    };

  # 2. files_only: full parent /work state without parent conversation history.
  mkFilesOnly = parentKey: fam:
    let
      id = "${parentKey}_files_only_${fam}";
      parent = parentMap.${parentKey};
    in {
      name = id;
      value = fork parent {
        conversation = false;
        inkling = 0;
        minutes = null;
        processors = 2;
        memory = 3;
        sample = 1;
        work = revWorkOverlay id;
        agents = mkMainAgent fam;
      };
    };

  # 3. code_only: StrictFresh stripping of parent narrative prose & prior predictions before child disk creation.
  mkCodeOnly = parentKey: fam:
    let
      id = "${parentKey}_code_only_${fam}";
      parent = parentMap.${parentKey};
    in {
      name = id;
      value = computer {
        inherits = stateExcluding parent "." [ "report.md" "notes.md" "predictions.json" ];
        conversation = false;
        inkling = 0;
        minutes = null;
        processors = 2;
        memory = 3;
        sample = 1;
        work = revWorkOverlay id;
        agents = mkMainAgent fam;
      };
    };

  # 4. fresh: zero parent history; inherits only frozen pilot /work/out + raw evidence & code.
  # Keeps `brief.json` so fresh_{neon,astra}_s{21,22} reuse completed r1599..r1602 verbatim!
  mkFresh = fam: sample:
    let
      id = "fresh_${fam}_s${toString sample}";
    in {
      name = id;
      value = computer {
        inherits = snapshot pilotSnapshot "out";
        conversation = false;
        inkling = 0;
        minutes = null;
        processors = 2;
        memory = 3;
        inherit sample;
        work = {
          "spec.json" = specJson;
          "pairs.py" = ./pairs.py;
          "inkrun.py" = ../../lib/inkling/inkrun.py;
          "r1581_dev_summary.json" = r1581Json;
          "brief.json" = mkBrief id;
        };
        agents = mkMainAgent fam;
      };
    };

  revisionEntries = [
    # 3 full_conv (same-family continuation)
    (mkFullConv "neon03" "neon")
    (mkFullConv "astra03" "astra")
    (mkFullConv "opus03" "opus")

    # 6 files_only (3 same-family + 3 cross-family)
    (mkFilesOnly "neon03" "neon")
    (mkFilesOnly "astra03" "astra")
    (mkFilesOnly "opus03" "opus")
    (mkFilesOnly "neon03" "astra")
    (mkFilesOnly "astra03" "opus")
    (mkFilesOnly "opus03" "neon")

    # 6 code_only (exact mirror with StrictFresh exclusion of report/notes/predictions)
    (mkCodeOnly "neon03" "neon")
    (mkCodeOnly "astra03" "astra")
    (mkCodeOnly "opus03" "opus")
    (mkCodeOnly "neon03" "astra")
    (mkCodeOnly "astra03" "opus")
    (mkCodeOnly "opus03" "neon")

    # 6 fresh ({neon, astra, opus} x {sample 21, 22})
    (mkFresh "neon" 21)
    (mkFresh "neon" 22)
    (mkFresh "astra" 21)
    (mkFresh "astra" 22)
    (mkFresh "opus" 21)
    (mkFresh "opus" 22)
  ];
in {
  computers = {
    parents = {
      neon03 = pNeon;
      astra03 = pAstra;
      opus03 = pOpus;
    };
    revision = builtins.listToAttrs revisionEntries;
  };
}
