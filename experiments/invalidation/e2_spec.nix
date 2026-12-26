# Single source of truth for E2 (v3): Crossed Weight-vs-Context Fact Revocation Experiment.
# Pure Nix data only: staged into `/work/e2_spec.json` and `/work/src/e2_spec.json`
# so Python generators, runners, and versioned checkers read exact constants with zero drift.
# Keeps legacy `spec.nix` and `e1_spec.nix` completely untouched.
{
  version = 3;
  schema = "invalidation-e2-revoke/1";
  isoSchema = "invalidation-e2-iso/1";
  proseSchema = "invalidation-e2-prose/1";
  trainSchema = "invalidation-e2-train/1";
  eotTokenId = 199999;

  # 224 facts strictly partitioned into two matched-dose disjoint halves S1 (112) and S2 (112).
  # Each `attn_middle` adapter trained on S1 or S2 serves as the other half's matched-dose placebo.
  # Combined across S1 and S2, every fact i in 0..223 is evaluated in all 4 crossed 2x2 cells:
  #   Row 0 (`old_in_ctx`): `both` (stored + old in prompt) vs `context_only` (placebo + old in prompt)
  #   Row 1 (`filler`):     `weights_only` (stored + country-bearing neutral filler) vs `neither` (placebo + filler)
  # Every eval prompt starts with `leadBuffer` ("The weather is calm.") so EVERY entity occurrence
  # across Row 0, Row 1, chains, updates, and questions is space-prefixed (`enc(" " + entity)[0]`).
  # Row 1 uses syntactically matched `{x} lives in {d}.` (x from extra_entities[224..287], d not in {v_old, v_new})
  # so Row 0 and Row 1 match in exact token length, syntactic structure, AND country count (exact 2-token diff).
  # `revoke_other` draws `other_entity` from the SAME 224 fact-entity pool (50/50 balanced same-split vs
  # opposite-split inside both S1 and S2) to eliminate lexical-pool shortcuts.
  nFacts = 224;
  halfSize = 112;
  splits = [ "S1" "S2" ];
  rows = [ "old_in_ctx" "filler" ];
  conditions = [ "native" "revoke_target" "revoke_other" ];
  corrPositions = [ "early" "late" ];
  cells = [ "both" "context_only" "weights_only" "neither" ];

  # Evaluate depths [0, 1] (depth 1 adds 1 in-context chain link pointing back to hop-0 entity) so
  # `S1/S2 s0` (--with-iso) fits safely inside ~1,300-1,530s under the 1,800s Mac collector ceiling!
  # Gate ONLY on depth 0; report depth 1 native recall & revision as a non-gating empirical readout.
  depths = [ 0 1 ];

  # Adapter recipe: attn_middle only (L6..17, attn.wq_du.weight + attn.wo_ud.weight, 2,064,384 params).
  # EOT-segment-isolated packed training: 14 distinct entities/seq (8 seqs/epoch) x 12 epochs = 96 steps
  # (~9 min train + ~2.5 min eval = ~11.5-13.5 min/job on M4 Pro, >450s below the 1,800s Mac ceiling).
  # Every checkpoint fraction [0.25, 0.5, 0.75, 1] lands on an exact integer epoch boundary (3, 6, 9, 12;
  # steps 24, 48, 72, 96) so all 112 stored facts have seen the exact same update count at each snapshot.
  # Secondary/exploratory iso-log-odds evaluation:
  #   - intermediate checkpoints evaluated on each adapter's own stored half (112 facts, Row 1 weights_only)
  #   - length-equalized repetition doses [1, 2, 3] evaluated on each adapter's placebo half (112 facts, Row 0)
  adapterMode = "attn_middle";
  train = {
    rank = 16;
    alpha = 32;
    lr = 0.0004;
    weightDecay = 0.01;
    warmupSteps = 8;
    minLrRatio = 0.1;
    gradClip = 1;
    factsPerSeq = 14;
    epochs = 12;
    trainSteps = 96;
    checkpointFractions = [ 0.25 0.5 0.75 1 ];
    checkpointSteps = [ 24 48 72 96 ];
    isoSeeds = [ "s0" ];
    repDoses = [ 1 2 3 ];
  };

  # Three independent seeds with strictly distinct (entity -> v_old, v_new, v_filler) draws, S1/S2 splits,
  # and LoRA initializations (`s0` runs first as the 1-seed pilot with secondary iso-log-odds curve).
  seeds = [
    {
      id = "s0";
      dataSeed = "invalidation-e2-data-s0";
      initSeedS1 = 20260501;
      initSeedS2 = 20260502;
    }
    {
      id = "s1";
      dataSeed = "invalidation-e2-data-s1";
      initSeedS1 = 20260511;
      initSeedS2 = 20260512;
    }
    {
      id = "s2";
      dataSeed = "invalidation-e2-data-s2";
      initSeedS1 = 20260521;
      initSeedS2 = 20260522;
    }
  ];

  # Prompt templates verified for uniform exact token length across all 288 entities x 12 answers:
  #   leadBuffer "The weather is calm."                        -> 5 tokens (BOL; ensures ALL entities are space-prefixed!)
  #   fact       "{a} lives in {v}."                           -> 5 tokens (leading-space)
  #   ctxBuffer  "The sky is clear."                           -> 5 tokens (neutral position separator)
  #   repFillers [ "The river is wide." "The path is flat." ]  -> 5 tokens each (equalizes rep=1,2,3 length!)
  #   chain      "{a} lives with {b}."                         -> 5 tokens per hop
  #   update     "Update: {a} lives in {v}."                   -> 7 tokens (same-format correction)
  #   question   "Which country does {a} live in? {a} lives in" -> 10 tokens (no "the" needed for any answer)
  #   trainPrefixes: 4 training-only neutral 5-token prefixes strictly disjoint from eval buffers/fillers.
  templates = {
    leadBuffer = "The weather is calm.";
    fact = "{a} lives in {v}.";
    chain = "{a} lives with {b}.";
    update = "Update: {a} lives in {v}.";
    question = "Which country does {a} live in? {a} lives in";
    end = ".";
    ctxBuffer = "The sky is clear.";
    repFillers = [
      "The river is wide."
      "The path is flat."
    ];
    trainPrefixes = [
      "The wind is soft."
      "The lake is still."
      "The night is quiet."
      "The day feels mild."
    ];
  };

  # 12 clean single-token countries verified against Inkling-2-Mini-Base tokenizer.json
  # (1 token with leading space, 1 token at BOL, 2 tokens with '.' and '?'; zero overlap with
  # colors/bosses/cities/months/things; uniformly balanced across S1, S2, and seeds).
  answers = [
    "France" "Spain" "Italy" "Japan" "Brazil" "Canada"
    "India" "Egypt" "Greece" "Sweden" "Poland" "Mexico"
  ];

  # 288 clean ordinary single-token proper names/surnames verified against Inkling-2-Mini-Base
  # tokenizer.json (1 tok with leading space, 1 tok at BOL, 2 toks with '.' and '?' with no merge,
  # zero string or token-ID overlap with colors/bosses/cities/months/things or answers):
  #   indices 0..223   -> 224 fact entities (partitioned 112 S1 + 112 S2 per seed; also source of revoke_other!)
  #   indices 224..287 -> 64 unrelated/chaining entities (Row-1 filler entity `x` + depth 1..3 hops `c1,c2,c3`;
  #                       NEVER stored in either S1 or S2 adapter!)
  entities = [
    "Adam" "Ahmed" "Alan" "Albert" "Alberto" "Alex" "Alexander" "Alfred" "Ali" "Allen" "Anders" "Anderson"
    "Andre" "Andrea" "Andreas" "Andrew" "Anne" "Anthony" "Anton" "Antonio" "Ari" "Arnold" "Arthur" "Bach"
    "Barbara" "Bauer" "Benjamin" "Bernard" "Bert" "Boyd" "Brad" "Braun" "Brian" "Bruce" "Bruno" "Cara"
    "Carl" "Carlo" "Carlos" "Carmen" "Castro" "Catherine" "Charles" "Charlie" "Chen" "Cheng" "Chris" "Christopher"
    "Clark" "Claude" "Cohen" "Cole" "Cooper" "Cox" "Cruz" "Dan" "Dave" "Davis" "Denis" "Diego"
    "Dirk" "Dominic" "Donald" "Douglas" "Eduardo" "Edward" "Eli" "Elizabeth" "Ellen" "Enrique" "Eric" "Erik"
    "Eva" "Evans" "Felipe" "Fernando" "Filip" "Finn" "Fisher" "Ford" "Francis" "Francisco" "Franco" "Franklin"
    "Frans" "Franz" "Fred" "Friedrich" "Gabriel" "Garcia" "Gary" "Georg" "Giovanni" "Giuseppe" "Gordon" "Graham"
    "Grant" "Greg" "Gregor" "Hamilton" "Hans" "Hansen" "Harmon" "Harris" "Harry" "Hart" "Heinrich" "Henri"
    "Herbert" "Herman" "Hermann" "Howard" "Huang" "Hugo" "Ian" "Isaac" "Isabel" "Ito" "Ivan" "Jacob"
    "Jacques" "Jakob" "James" "Jana" "Jane" "Jason" "Javier" "Jean" "Jeff" "Jens" "Jiang" "Jim"
    "Joan" "Joe" "Johan" "Johann" "Johannes" "John" "Johnson" "Jon" "Jonathan" "Jones" "Jorge" "Jose"
    "Joseph" "Juan" "Jung" "Kang" "Karen" "Karl" "Keller" "Kelly" "Ken" "Kent" "Khan" "Kim"
    "Kirk" "Klaus" "Klein" "Knight" "Koch" "Kumar" "Kurt" "Lane" "Lange" "Laurent" "Lawrence" "Lee"
    "Leon" "Leonardo" "Lewis" "Lin" "Lind" "Lisa" "Liu" "Lorenzo" "Louis" "Lucas" "Ludwig" "Luis"
    "Luke" "Manuel" "Marc" "Marco" "Marcus" "Marek" "Maria" "Marie" "Mario" "Marshall" "Martin" "Matt"
    "Matthew" "Maxim" "Meyer" "Michael" "Michel" "Miguel" "Mike" "Miller" "Ming" "Moore" "Morgan" "Morris"
    "Murray" "Nancy" "Nelson" "Neumann" "Newton" "Nicolas" "Oliver" "Otto" "Pablo" "Parker" "Pascal" "Patrick"
    "Pearson" "Pedro" "Peters" "Philip" "Philippe" "Phillip" "Pierre" "Rafael" "Ricardo" "Richard" "Rick" "Robert"
    "Roberto" "Robin" "Robinson" "Roger" "Roland" "Roman" "Rosa" "Rosen" "Ross" "Roy" "Rudolf" "Ruiz"
    "Russell" "Ryan" "Samuel" "Santos" "Sara" "Schmidt" "Schwarz" "Scott" "Sean" "Sebastian" "Sergio" "Shin"
    "Silva" "Simpson" "Singh" "Smith" "Stanley" "Stefan" "Stephan" "Stephen" "Steve" "Steven" "Stewart" "Susan"
    "Tang" "Taylor" "Teresa" "Thomas" "Thompson" "Tony" "Torres" "Tran" "Vincent" "Vivek" "Vladimir" "Vogel"
    "Wagner" "Walker" "Walter" "Wang" "Ward" "Watson" "Weber" "Werner" "William" "Williams" "Wilson" "Wright"
  ];

  # Pre-declared falsification, gate, and stop rules (v3; settled prior to any E2 GPU run).
  gates = {
    parityTol = 0.00001;
    # Depth-0-only native recall gate: BOTH weights_only AND context_only must reach >= 0.75 at depth 0
    # INDIVIDUALLY on split S1 AND individually on split S2 (not just pooled!).
    minNativeRecallDepth0 = 0.75;
    # Placebo leakage ceiling: neither depth-0 native recall must stay <= 0.30 (chance = 1/12 = 0.083).
    maxNeitherNativeRecallDepth0 = 0.30;
    # Correction-only ceiling sanity floor: neither + revoke_target at depth 0 must reach >= 0.85.
    minNeitherRevokeTargetDepth0 = 0.85;
    # KEEP control sanity floor (kills always_take_latest): revoke_other given native must reach >= 0.70
    # across ALL three cells storing v_old (`weights_only`, `context_only`, AND `both`).
    minKeepControlRate = 0.70;
    # Pilot early-stop rule: if weights_only revises >= 95% at EVERY active checkpoint dose at depth 0,
    # stop early (facts are not sticky in weights); halts e2_full.nix before s1/s2.
    pilotEarlyStopMinWeightsRevoke = 0.95;
    pilotEarlyStopMinDoseRecall = 0.50;
    # Full 3-seed depth-0 verdict rules (fact as unit N=224, paired 95% CI + exact two-sided McNemar):
    #   - WEIGHTS_HARDER_TO_REVISE:
    #       across all 3 seeds: across-row (context_only - weights_only) 95% CI lower > 0 AND McNemar p < 0.05
    #       on BOTH selective joint_rev and revoke_target, BOTH `early` AND `late` strata delta > 0,
    #       AND substantial same-prompt within-row interference `row1_neither_minus_wt` (CI lower > 0,
    #       McNemar p < 0.05, AND delta >= max(minWeightInterference=0.05, minWithinRowShare=0.5 * rt_delta))!
    #   - PROMPT_ONLY_NO_WEIGHT_INTERFERENCE:
    #       across-row positive across all 3 seeds, but same-prompt within-row `row1_neither_minus_wt` fails!
    #   - WEIGHTS_EASIER_TO_REVISE:
    #       across all 3 seeds: across-row 95% CI upper < 0 AND McNemar p < 0.05 on BOTH joint_rev and revoke_target.
    #   - NO_MEANINGFUL_WEIGHT_COST (symmetric equivalence band on BOTH across-row AND same-prompt):
    #       across all 3 seeds: across-row ci in (-0.05, +0.05) AND row1_neither_minus_wt ci[1] < +0.05
    #       AND not harder AND not easier AND context_only >= 0.50.
    #   - WEIGHT_COST_EQUALS_CONTEXT_COST:
    #       across-row ci in (-0.05, +0.05) (context_only >= 0.50), but same-prompt row1_neither_minus_wt
    #       shows real weight interference (ci[1] >= +0.05, ci[0] > 0, p < 0.05) matching context interference.
    #   - Otherwise: INCONCLUSIVE (or PROSE_DEGRADED if max external Pass-3 prose NLL delta > 0.10 nats).
    ciLevel = 0.95;
    alpha = 0.05;
    noCostEquivBound = 0.05;
    minWeightInterference = 0.05;
    minWithinRowShare = 0.5;
    maxProseNllDelta = 0.10;
    proseDocsCount = 18;
    proseExternalCount = 12;
    maxShardBytes = 4000000;
    maxSeqLen = 1024;
    bootstrapResamples = 2000;
  };
}
