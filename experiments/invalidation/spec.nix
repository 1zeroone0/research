# Single source of truth for the invalidation experiment progression.
# Pure Nix data only: every stage injects `"spec.json" = builtins.toJSON (import ./spec.nix);`
# into `/work` (and `/work/src` for Mac Inkling jobs) so Python scripts read exact constants with zero drift.
{
  version = 1;
  seed = "invalidation-v1";
  eotTokenId = 199999;

  wordings = {
    dev = [ "colors" "bosses" ];
    holdout = [ "cities" ];
  };

  chains = 2;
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
    minBaseAcc = 0.75;
    minStaleDrop = 0.10;
    minAgentEdge = 0.15;
    maxShardBytes = 4000000;
    maxSeqLen = 1024;
  };

  assumptionClasses = {
    dev = [ "wrong_visit_range" "missing_eot" "wording_only_fit" ];
    holdout = [ "or_gate_masking" "wrong_prediction_site" ];
  };
}
