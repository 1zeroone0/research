# What makes Post differ from Base, and is the signal between passes special? Three measurements, each written before anyone forecast it (../inheritance,
# ../together-or-apart), and run only when every forecast is in.
with import ../../lib;
let one = script: computer { inkling = 1; minutes = 120; processors = 1; memory = 2; work.code = import ./code.nix; agents.main.requests = [ "model /work/code /work/out both ${script}" ]; };
in {
  computers.measured = { swap = one "swap.py"; directions = one "directions.py"; chains = one "chains.py final.json"; };

  # Written on 22 December. `small.nix` had checked the code by then, without showing a result.
  predictions = {
    swap = "with Post's controllers, Base needs pass 2 for sums as Post does, and the other way round; shuffled controllers do more damage than swapped ones";
    swapWeakenedIf = "swapped models do on sums what their own checkpoint does: then the difference is not in the controllers, and training only those is the wrong first step";
    directions = "no natural direction of the same length does a third of what the signal does, removed or added";
    directionsWeakenedIf = "one does as much as the signal: then it is one of several controls, or not a signal";
    chains = "Post loses more than Base in all four wordings; less so in the three where both answer well untouched";
    chainsWeakenedIf = "the difference is gone in the three new wordings: then it came from passages that ask a question the model reads differently";
  };
}
