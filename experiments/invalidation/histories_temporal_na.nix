# Non-Claude slice (t01..t08: 4 Neon + 4 Astra) of `histories_temporal.nix`.
# Reuses exact computer derivations from `histories_temporal.nix` so full `histories_temporal`
# later cache-hits t01..t08 with zero re-execution and runs only t09..t12 (Opus 5.6).
let
  full = import ./histories_temporal.nix;
  naNames = [ "t01" "t02" "t03" "t04" "t05" "t06" "t07" "t08" ];
in {
  computers = {
    dev.bank = full.computers.dev.bank;
    histories = builtins.listToAttrs (map (n: {
      name = n;
      value = full.computers.histories.${n};
    }) naNames);
  };
}
