# Post-reset 1-VM retry of the 21st `exp1_blind_revision` cell (`astra03_files_only_opus`),
# whose first attempt (`r1634`) hit Claude's 5-hour rate limit at 03:15 AM (`rate_limited: true`).
# Reuses parent `astra03` (`r1594`) verbatim and sets `sample = 2` for a clean fresh attempt.
let
  exp1 = import ./exp1_blind_revision.nix;
in {
  computers = {
    parents.astra03 = exp1.computers.parents.astra03;
    revision.astra03_files_only_opus = exp1.computers.revision.astra03_files_only_opus // {
      sample = 2;
    };
  };
}
