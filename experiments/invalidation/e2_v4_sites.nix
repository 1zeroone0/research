# E2 v4 storage sites (inkling = 3, 0 paid agents). Which adapter site can store the 112 S1_s0 facts without damaging
# prose or in-context reading? Three independent Base jobs on r1664's exact training packs; only the adapter changes:
# 1. wv_middle: LoRA on wv_dv + wo_ud, L6..17.
# 2. mlp_par_middle: a parallel residual MLP beside the frozen experts, L6..17.
# 3. mlp_par_coda: the same MLP in L18..23, after the loop.
# Each job checks step-0 identity, parity, isolation and speed before training, trains 32 epochs with no early stop, and
# plans to end by 1,590 s of the collector's 1,800 s. An arm that fails still writes its report and exits 0, because the
# host gives no further requests after a failure. The last request re-derives every report from the raw arrays, prints the
# comparison and the selected site, and fails if any arm is missing, altered or broken.
# Constants, gates and decision rows are in `e2_v4_sites.py` and `Cal` in `e2_v4_cal.py`.
with import ../../lib;
let
  e2Spec = import ./e2_spec.nix;
  e2SpecJson = builtins.toJSON e2Spec;
  src = {
    inkling = ../../lib/inkling;
    "passages.py" = ../base-or-post/passages.py;
    "wordings.json" = ../base-or-post/wordings.json;
    "tasks.json" = ../skipped-visits/tasks.json;
    "pairs.py" = ./pairs.py;
    "probe.py" = ./probe.py;
    "probe_reread.py" = ./probe_reread.py;
    "train_lora_probe.py" = ./train_lora_probe.py;
    "e1_spec.nix" = ./e1_spec.nix;
    "e2_facts.py" = ./e2_facts.py;
    "e2_check.py" = ./e2_check.py;
    "e2_run.py" = ./e2_run.py;
    "fast_inkling.py" = ./fast_inkling.py;
    "e2_v4_cal.py" = ./e2_v4_cal.py;
    "e2_v4_sites.py" = ./e2_v4_sites.py;
    "e2_spec.json" = e2SpecJson;
  };
in {
  computers.e2.v4_sites = computer {
    inkling = 3;
    minutes = null;
    processors = 2;
    memory = 2;
    work = { inherit src; };
    agents.main.requests = [
      "model /work/src /work/out/wv_middle base e2_v4_sites.py run wv_middle"
      "model /work/src /work/out/mlp_par_middle base e2_v4_sites.py run mlp_par_middle"
      "model /work/src /work/out/mlp_par_coda base e2_v4_sites.py run mlp_par_coda"
      "python3 /work/src/e2_v4_sites.py --verify /work/out"
    ];
  };
}
