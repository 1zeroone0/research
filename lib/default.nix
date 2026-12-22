# A computer is a value: its resources, the state it inherits, and the agents that act in it. Writing one down starts nothing.
#
# The computer is the boundary. Agents in one computer share all of its state and can read each other's conversations.
# Two computers share nothing observable, so any number of them can run at once.
# Its state is /work. Temporary files, saved output and Inkling results end with the computer.
# One gap we can't close: they take turns on one Inkling, so a wait is observable. Compare computing and tokens, never waiting.
let
  inherit (builtins) attrNames attrValues concatMap filter foldl' head length listToAttrs map mapAttrs;
  default = {
    processors = 4; memory = 4; disk = 20;   # GB
    minutes = 60; network = "internet";
    inkling = 0;            # jobs it may send to Inkling
    inherits = null;        # the state of another computer, or of a snapshot: all of its /work, or one folder. null: nothing
    conversation = false;   # its agents' conversations too: an agent of the same name continues, and all can be read
    work = { };             # files we put in /work
    agents = { };           # by name. They work at the same time
    sample = 1;             # another sample of the same computer, to see how much it varies by itself
  };
  defaultAgent = {
    cli = "shell";          # shell, claude, codex, agy. Later Inkling itself. A shell runs its requests as commands
    model = "none"; effort = "none";   # every other CLI has to name both, so a run can't change with a CLI's own default
    requests = [ ];         # given one at a time, each after the last has finished
  };
  fill = what: from: given:
    let unknown = filter (f: !(from ? ${f})) (attrNames given);
    in if unknown == [ ] then from // given else throw "${what} has no '${head unknown}'";
in rec {
  id = value: builtins.substring 0 16 (builtins.hashString "sha256" (builtins.toJSON value));

  computer = given: let c = fill "a computer" default given; in c // { agents = mapAttrs (_: fill "an agent" defaultAgent) c.agents; };

  # The state of a computer once it has run. Named by the computer, not by the result.
  state = c: folder: { computer = id c; inherit folder; };

  # The state at one moment, also of a computer still working: `lab snapshot r0001` prints the name.
  snapshot = name: folder: { snapshot = name; inherit folder; };

  # The same resources, continuing from the state of c.
  fork = c: change: computer (c // { inherits = state c "."; work = { }; agents = { }; } // change);

  # A factorial design: every combination of the named fields. All come from one base, so nothing else can differ.
  factorial = base: fields: listToAttrs (foldl'
    (made: f: concatMap (m: map (level: {
      name = if m.name == "" then level else "${m.name}, ${level}";
      value = computer (m.value // { ${f} = fields.${f}.${level}; });
    }) (attrNames fields.${f})) made)
    [ { name = ""; value = base; } ] (attrNames fields));

  # What the runner reads: every computer by its id, and the most it could cost.
  plan = name: experiment: let
    all = concatMap attrValues (attrValues experiment.computers); sum = f: foldl' (n: c: n + f c) 0 all; agents = c: attrValues c.agents;
  in {
    inherit name; id = id experiment.computers;
    computers = listToAttrs (map (c: { name = id c; value = c; }) all);
    names = mapAttrs (_: mapAttrs (_: id)) experiment.computers;
    atMost = {
      computers = length all; inklingJobs = sum (c: c.inkling);
      agents = sum (c: length (filter (a: a.cli != "shell") (agents c)));
      requests = sum (c: foldl' (n: a: n + length a.requests) 0 (agents c));
    };
  };
}
