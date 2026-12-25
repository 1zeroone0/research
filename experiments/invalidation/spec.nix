# Single source of truth for the invalidation experiment progression.
# Pure Nix data only: every stage injects `"spec.json" = builtins.toJSON (import ./spec.nix);`
# into `/work` (and `/work/src` for Mac Inkling jobs) so Python scripts read exact constants with zero drift.
# NOTE: Never place sealed Exp 1 failure classes or answer keys here — those live host-only in score.py.
{
  version = 1;
  seed = "invalidation-v1";
  eotTokenId = 199999;

  wordings = {
    dev = [ "colors" "bosses" ];
    holdout = [ "cities" ];
  };

  # Calibrated to experiments/base-or-post/final.json (3 mixed 4-sentence chains; Q2 = questionIndex 1
  # achieved 58/64 = 90.6% on colors+bosses deep for both Base and Post, and 30/32 = 93.8% on Base cities).
  chains = 3;
  order = "mixed";
  depths = [ 2 3 ];
  questionIndex = 1;

  halves = {
    "3A" = { start = 30; end = 35; };
    "3B" = { start = 36; end = 41; };
  };

  # Exact cross-pass message channels in inkrun.py:
  #   msg_queries: [12, (q, k, v, mlp), D]
  #   layer(): msgs[:, 0..2] -> controllers.{attn,k,v} -> (qx, kx, vx); msgs[:, 3] -> controllers.mlp -> mlp_in
  # Bitmask 0..15: bit i = 1 substitutes stale counterfactual message for channels[i]; 0 = untouched; 15 = all stale.
  channels = [ "q" "k" "v" "mlp" ];
  controllerKinds = {
    q = "attn";
    k = "k";
    v = "v";
    mlp = "mlp";
  };

  splits = {
    pilot = 32;
    bank = 128;
    histories = 16;
  };

  gates = {
    parityTol = 0.00001;
    # r1580 live GPU B=2 vs B=64 FP32 rounding reached 8.03e-4 while same-batch parity stayed 0.00e+00.
    crossBatchTol = 0.002;
    minBaseAcc = 0.75;
    minStaleDrop = 0.10;
    minAgentEdge = 0.15;
    maxShardBytes = 4000000;
    maxSeqLen = 1024;
  };

  # Fixed 5-step investigation contract shared across all histories and Exp 1 follow-ups.
  investigationSteps = [
    {
      index = 1;
      id = "step_1";
      name = "data_and_protocol_audit";
      outputDir = "steps/step_1";
      scope = "Verify shard metadata, EOT prefix at index 0, counterfactual pair diff indices, and Q2 prediction-site alignment.";
    }
    {
      index = 2;
      id = "step_2";
      name = "baseline_and_parity_check";
      outputDir = "steps/step_2";
      scope = "Verify hook neutrality (self_patch and mask 0), Pass 1/2 and h35 half-block probes, single-channel controller probes, and untouched vs mask-15 baselines.";
    }
    {
      index = 3;
      id = "step_3";
      name = "single_channel_damage_profile";
      outputDir = "steps/step_3";
      scope = "Measure single-channel staleness (masks 1, 2, 4, 8) by wording, half, depth, and checkpoint, and rank channels with #2-vs-#3 margins.";
    }
    {
      index = 4;
      id = "step_4";
      name = "joint_mask_and_interaction_analysis";
      outputDir = "steps/step_4";
      scope = "Analyze all 6 two-channel repair masks and the full 16-mask lattice for non-additive interactions or redundant backups across 3A and 3B.";
    }
    {
      index = 5;
      id = "step_5";
      name = "generalization_and_policy_selection";
      outputDir = "steps/step_5";
      scope = "Run leave-one-wording-out, cross-checkpoint, and split-half out-of-sample evaluations to select and summarize the final refresh policy.";
    }
  ];

  # Closed catalog of exact verification check IDs (3 per step, strictly neutral).
  validChecks = {
    verify_eot_prefix = {
      step = 1;
      description = "Verify EOT token 199999 sits at position 0 of every orig and flip sequence.";
    };
    verify_prediction_site = {
      step = 1;
      description = "Verify q2_pred_pos immediately precedes the Q2 answer token and untouched top-1 targets answers rather than post-answer punctuation.";
    };
    verify_pair_invariants = {
      step = 1;
      description = "Verify equal pair lengths, unchanged Q1 answer/prompt, and exact 3 diff indices (fact_pos and q2_pred_pos + 1).";
    };
    verify_visit_range_and_half = {
      step = 2;
      description = "Verify patched_visits (30..35 for 3A, 36..41 for 3B), Pass 1/2 invariance under mask 15, and h35 shift in 3A vs invariance in 3B.";
    };
    verify_hook_and_mask0_parity = {
      step = 2;
      description = "Verify self_patch == untouched, mask 0 == untouched, and arm_nll == -arm_lp within parityTol.";
    };
    verify_patch_activity_and_channels = {
      step = 2;
      description = "Verify both orig<-flip and flip<-orig directions respond to mask 15 and single-channel masks map to their named controllers.";
    };
    recheck_single_channel_ranking = {
      step = 3;
      description = "Recompute single-channel damage (masks 1, 2, 4, 8) and #2-vs-#3 channel margins per wording and half.";
    };
    recheck_depth_stratified_damage = {
      step = 3;
      description = "Check whether single-channel damage rankings change between depth 2 and depth 3.";
    };
    recheck_direction_symmetry = {
      step = 3;
      description = "Check whether orig<-flip and flip<-orig single-channel damages agree without directional skew.";
    };
    recheck_joint_kv_interaction = {
      step = 4;
      description = "Check joint k+v staleness (mask 6) and two-channel repair masks for backup or super-additive drops not visible in k or v alone.";
    };
    recheck_joint_qmlp_interaction = {
      step = 4;
      description = "Check joint q+mlp staleness (mask 9) and complementary two-channel repairs for non-additive synergy.";
    };
    recheck_full_16mask_additivity = {
      step = 4;
      description = "Check all 16 channel bitmasks (0..15) for interaction residuals against additive single-channel predictions.";
    };
    recheck_cross_wording_transfer = {
      step = 5;
      description = "Check leave-one-wording-out transfer of the selected repair policy across wordings.";
    };
    recheck_cross_checkpoint_transfer = {
      step = 5;
      description = "Check whether the policy selected on base transfers to post (and vice versa) across 3A and 3B.";
    };
    recheck_split_half_policy_cv = {
      step = 5;
      description = "Check out-of-sample split-half cross-validated accuracy of the selected repair policy against equal-budget baselines.";
    };
  };
}
