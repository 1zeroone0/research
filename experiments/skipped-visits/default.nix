# Replacing half of Inkling's third pass by a constant costs prose little. Does that average hide work it does only when an
# answer takes several linked steps?
#
# Base answered yes on 19 December (c-0156), on an earlier setup. Here three agents, one from each CLI, repeat that measurement
# exactly, then make the two that were still open: does Post do the same, and does it hold on tasks written after the finding?
with import ../../lib;
let
  measure = which: ''
    Inkling runs its middle layers three times. /work/code/confirm.py measures what it loses when visits 30 to 35, the first
    half of the third pass, are replaced by a constant. Read confirm.py and run.py, then run confirm.py on ${which}, changing
    nothing: `model /work/code /work/${which} ${which} confirm.py ${which}`. It takes some minutes, and others may be ahead
    of you, so give it an hour. Then say what it found, with the numbers.
  '';
in {
  computers.repeated = factorial {
    inkling = 3; minutes = 180;
    work.code = {
      inkling = ../../lib/inkling;
      "run.py" = ./run.py; "tasks.json" = ./tasks.json;           # as they ran on 19 December
      "confirm.py" = ./confirm.py; "tasks2.json" = ./tasks2.json; # written that evening, before anyone had run them
    };
  } {
    agents = builtins.mapAttrs (cli: model: { main = model // {
      inherit cli; effort = "high";
      requests = [ (measure "base") (measure "post") ''
        In at most 200 words: what does Post do differently from Base here, how sure are you, and which one further measurement
        would do most to change your mind?
      '' ];
    }; }) { claude.model = "claude-opus-5-6"; codex.model = "gpt-6.3-astra"; agy.model = "gemini-4-neon-high"; };
  };

  # check.py reads Inkling's own replies on the Mac, never what an agent says they were. base.npz is what Base gave in December.
  accepted = "every array of all three Base runs equals base.npz, and the three Post runs equal each other";

  # The first three were written on 19 December, before any run on Post or on the later tasks; the last on 22 December.
  # Each is the constant's change in loss, with whole sequences as the sample.
  predictions = {
    depth = "more on questions two or three links deep than on those zero or one deep, on new chains and on chains in plain English";
    composition = "more on deep chains than on lists that look the same and need no link";
    post = "the same two orders in Post as in Base";
    fit = "a constant fitted on 636 positions of prose does as well as one fitted on 1,908, to within .01 on arithmetic and on prose";
    weakenedIf = "lists without links lose as much as deep chains, or plain English shows no order while Inkling answers it well";
  };
}
