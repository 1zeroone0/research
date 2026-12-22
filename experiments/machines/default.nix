# How fast is each machine, and how much slower does a computer get when others work beside it?
#
# The work is fixed, so a change in seconds is a change in the machine or in what we gave it. Repeat it after changing either, and compare.
# The groups run one after another: one computer alone, then six at once, then twelve. The Mac's half is one Inkling job whose result is known to the bit.
with import ../../lib;
let beside = n: builtins.listToAttrs (map (i: { name = toString i; value = computer {
  processors = 2; memory = 2; disk = 5; sample = 70 * n + i; work."fixed.py" = ./fixed.py; agents.main.requests = [ "OMP_NUM_THREADS=2 python3 /work/fixed.py" ];
}; }) (builtins.genList (i: i + 1) n));
in {
  computers = {
    "1 alone" = beside 1; "2 six" = beside 6; "3 twelve" = beside 12;
    "4 inkling".base = computer { inkling = 1; processors = 1; memory = 2; agents.main.requests = [ "model /work/code /work/out base run.py base" ];
      work.code = { inkling = ../../lib/inkling; "run.py" = ../skipped-visits/run.py; "tasks.json" = ../skipped-visits/tasks.json; }; };
  };
}
