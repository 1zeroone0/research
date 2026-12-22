# A computer is a value: its resources, the state it inherits, and the agent that acts in it. Writing one down starts nothing.
#
# The computer is the boundary. Agents in one computer share all of its state. Two computers share nothing observable.
# Its state is /work. Temporary files, saved output and Inkling results end with the computer.
# One gap we can't close: they take turns on one Inkling, so a wait is observable. Measure compute, never waiting.
let
  inherit (builtins) attrNames attrValues concatMap filter foldl' head length listToAttrs map;
  default = {
    processors = 8; memory = 16; disk = 20;   # GB
    minutes = 60; network = "internet";
    inkling = 0;            # jobs it may send to Inkling
    inherits = null;        # the state of another computer: all of its /work, or one folder. null: nothing
    conversation = false;   # also continue the conversation held there
    work = { };             # files we put in /work
    agent = "shell"; model = "default"; effort = "default";   # shell, claude, codex, agy. Later Inkling itself
    requests = [ ];         # given one at a time
    sample = 1;             # another sample of the same computer, to see how much it varies by itself
  };
in rec {
  id = value: builtins.substring 0 16 (builtins.hashString "sha256" (builtins.toJSON value));

  computer = given:
    let unknown = filter (f: !(default ? ${f})) (attrNames given);
    in if unknown == [ ] then default // given else throw "a computer has no '${head unknown}'";

  # The state of a computer once it has run. Named by the computer, not by the result.
  state = c: folder: { computer = id c; inherit folder; };

  # The same resources and agent, continuing from the state of c.
  fork = c: change: computer (c // { inherits = state c "."; work = { }; requests = [ ]; } // change);

  # A factorial design: every combination of the named fields. All come from one base, so nothing else can differ.
  factorial = base: fields: listToAttrs (foldl'
    (made: f: concatMap (m: map (level: {
      name = if m.name == "" then level else "${m.name}, ${level}";
      value = computer (m.value // { ${f} = fields.${f}.${level}; });
    }) (attrNames fields.${f})) made)
    [ { name = ""; value = base; } ] (attrNames fields));

  # What the runner reads: every computer by its id, and the most it could cost.
  plan = experiment: let all = concatMap attrValues (attrValues experiment.computers); sum = f: foldl' (n: c: n + f c) 0 all; in {
    id = id experiment.computers;
    computers = listToAttrs (map (c: { name = id c; value = c; }) all);
    names = builtins.mapAttrs (_: builtins.mapAttrs (_: id)) experiment.computers;
    atMost = { computers = length all; agents = length (filter (c: c.agent != "shell") all); inklingJobs = sum (c: c.inkling); requests = sum (c: length c.requests); };
  };
}
