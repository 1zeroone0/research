with import ../../lib;
{ computers.small.all = computer { inkling = 3; minutes = 90; processors = 2; memory = 2;
    work.code = import ./code.nix;
    agents.main.requests = map (s: "model /work/code /work/out both ${s} small") [ "directions.py" "chains.py final.json" ]; }; }
