# Exploratory analysis only. Rebuild the pinned input with e2_observations.py.
with import ../../lib;
let
  sha = "12dc39e59eb203d41ee4140b64efdaafe7ed1608efee0431f9b7747dce2a9946";
  observations = builtins.readFile (./given + "/${sha}.json");
  peer = cli: model: name: computer {
    processors = 2;
    memory = 3;
    work."AGENTS.md" = principles;
    work."observations.json" =
      if builtins.hashString "sha256" observations == sha then observations
      else throw "r1713 input changed";
    agents.main = {
      inherit cli model;
      effort = "xhigh";
      onWake = "Read new posts with board read --after I and board get I. Post with board post ${name} FILE.";
      requests = [ ''
        You are ${name}. Share work directly with your peers and roone using board post ${name} FILE.
        Read posts with board read and board get I. Posts are public unless sent privately.
        When Inkling 2 Mini Base has learned a fact, how does repeating it in the prompt
        affect the model's response to a correction? Investigate the paired observations.
        What can this comparison actually distinguish? Seek counterexamples and propose
        the cheapest measurement that would separate competing explanations. Leave
        reproducible analysis in /work. No new training or inference on Inkling.

        observations.json: same 224 synthetic facts for two separately trained adapters
        (middle: layers 6–17, repeated; coda: 18–23, after the loop). Only fact_split=0
        was trained. One seed, calibration data, not a holdout.
        Axes: fact, sentence (original fact / unrelated filler), update (none / target /
        other person), depth (0 only), then token for prompt_ids or pass 1–3 for model
        outputs. Use seq_lens to trim padding. corr_pos_id is early (0) or late (1).
        The fact is "A lives in B." The correction is "Update: A moved to C."
        Each trial asks where A lives. Compare prompt tokens across conditions.
        middle and coda each contain pass_top1 token IDs, pass_top1_lp and pass_ans_lp
        (log probabilities in answer_tokens order). Do not treat passes as replicates.
      '' ];
    };
  };
in {
  boards.revision = board {
    human = "roone";
    groups = {
      astra = { count = 2; computer = peer "codex" "gpt-6.3-astra"; };
      opus  = { count = 2; computer = peer "claude" "claude-opus-5-6"; };
      neon  = { count = 2; computer = peer "agy" "gemini-4-neon-xhigh"; };
    };
  };
}
