# Single source of truth for E1: Clean 2x2 Distinct-Value Revision Audit.
# Pure Nix data only: staged into `/work/e1_spec.json` and `/work/src/e1_spec.json`
# so Python generators, runners, and versioned checkers read exact constants with zero drift.
# Keeps legacy `spec.nix` untouched so archived shards' `spec_sha256` never changes.
{
  version = 3;
  schema = "invalidation-e1-audit/1";
  evalSeed = "invalidation-e1-eval-v1";
  legacySpecSeed = "invalidation-v1";
  eotTokenId = 199999;

  # Graph structure calibrated to invalidation/spec.nix and base-or-post/final.json:
  # 3 mixed 4-sentence chains; Q1 on c_q1 (fixed 5th value C), Q2 on c_q2 (A vs A'),
  # unasked alt chain c_alt (B vs B') where A, A', B, B', C are 5 pairwise-distinct 1-token answers.
  chains = 3;
  order = "mixed";
  depths = [ 2 3 ];
  evalCount = 128;

  # Two zero-overlap transfer wordings relative to `colors` training:
  # 1. `cities` (from wordings.json; 0 shared names/answers with `colors`; fresh evalSeed != bank)
  # 2. `months` (defined below; 0 shared names/answers with colors, bosses, cities, AND things)
  evalWordings = [ "cities" "months" ];
  trainWording = "colors";

  # Preserved r1653 training dose: 32 single-sequence updates = 16 graph pairs x 2 directions.
  # Three independent training draws & LoRA initializations:
  #   s0 reuses r1653's colors draw (pairs 0..15) & initSeed (not independent of motivating run;
  #      MLX GPU float non-associativity can still vary weights slightly across runs);
  #   s1, s2 are strictly fresh prospective replication draws.
  # Note: attn_middle (2.06M params, lr=3e-4) vs ctrl_middle (7.23M params, lr=5e-4) replicates
  # the r1653 recipes as a timing/disagreement control, not an isolated capacity-matched placement sweep.
  trainPairs = 16;
  trainSteps = 32;
  modes = [ "attn_middle" "ctrl_middle" ];
  trainSeeds = [
    {
      id = "s0";
      dataSeed = "invalidation-lora-train-v1";
      initSeed = 20260417;
    }
    {
      id = "s1";
      dataSeed = "invalidation-e1-train-s1";
      initSeed = 20260418;
    }
    {
      id = "s2";
      dataSeed = "invalidation-e1-train-s2";
      initSeed = 20260419;
    }
  ];

  # Canonical 2x2 corner order (c = 2 * a_bit + b_bit) and Klein-four-group partner XOR masks:
  #   0: AB   (a=0, b=0) -> Q2=A
  #   1: AB'  (a=0, b=1) -> Q2=A
  #   2: A'B  (a=1, b=0) -> Q2=A'
  #   3: A'B' (a=1, b=1) -> Q2=A'
  #   target     (xor 2, patch {f0}): AB<->A'B, AB'<->A'B' (exact-corner donor; Q2 must flip A<->A')
  #   distractor (xor 1, patch {f1}): AB<->AB', A'B<->A'B' (exact-corner donor; Q2 must stay A/A')
  #   joint      (xor 3, patch {f0,f1}): AB<->A'B', AB'<->A'B (exact-corner donor; Q2 must flip A<->A')
  corners = [ "AB" "AB'" "A'B" "A'B'" ];
  candidateRoles = [ "A" "A'" "B" "B'" "C" ];

  # Disjoint one-token lexicon verified against Inkling-2-Mini-Base tokenizer.json.
  # All 30 names and all 12 answers are single tokens (both leading-space and sentence-initial)
  # with zero string or token-ID overlap against colors, bosses, cities, and things.
  extraWordings = {
    months = {
      names = [
        "actor" "agent" "artist" "author" "broker" "chef" "chief" "coach"
        "cook" "doctor" "driver" "editor" "farmer" "guard" "guide" "host"
        "judge" "lawyer" "leader" "mayor" "miner" "nurse" "officer" "pilot"
        "poet" "porter" "priest" "scholar" "soldier" "writer"
      ];
      answers = [
        "January" "February" "March" "April" "May" "June"
        "July" "August" "September" "October" "November" "December"
      ];
      first = "The {a} travels in {v}.";
      later = "The {a} travels in the same month as the {b}.";
      question = "Which month does the {a} travel in? The {a} travels in";
      end = ".";
    };
  };

  # Pre-declared statistical gates and verdict thresholds (settled before any E1 GPU run).
  gates = {
    parityTol = 0.00001;
    # Base gate calibrated explicitly on BOTH units:
    #   minBaseCornerAcc = 0.75 (per-corner Pass-3 Q2 accuracy across 512 corners, matching legacy 0.75)
    #   minBaseGraphAcc  = 0.60 (all 4 corners of a graph simultaneously right, >= 77/128 clean graphs)
    minBaseCornerAcc = 0.75;
    minBaseGraphAcc = 0.60;
    # Ceiling threshold: if Base already achieves >= 0.95 primary joint pass, headroom is exhausted.
    ceilingPrimaryAcc = 0.95;
    # Statistical testing: graph-clustered (seed-averaged per graph g in 0..127) paired bootstrap 95% CI
    # PLUS exact two-sided sign/permutation test alpha = 0.05 (prevents 4/0 zero-loss bootstrap false positives).
    ciLevel = 0.95;
    alpha = 0.05;
    # Clear null upper bound for distinguishing FALSIFIED vs INCONCLUSIVE.
    nullUpperBound = 0.05;
    # Off-task prose NLL regression guardrail (mean Pass-3 NLL delta on 12 external docs, nats).
    maxProseNllDelta = 0.10;
    # Minimum activity threshold to prove intervention arms are non-aliased / live (nats).
    minEditActivity = 0.0001;
    maxShardBytes = 4000000;
    maxSeqLen = 1024;
    bootstrapResamples = 2000;
  };
}
