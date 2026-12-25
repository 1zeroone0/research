# A computer is a value: its resources, the state it inherits, and the agents that act in it. Writing one down starts nothing.
#
# The computer is the boundary. Agents in one computer share all of its state and can read each other's conversations.
# Two computers share nothing observable, so any number of them can run at once.
# Its state is /work. Temporary files, saved output and Inkling results end with the computer.
# One gap we can't close: they take turns on one Inkling, so a wait is observable. Compare computing and tokens, never waiting.
let
  inherit (builtins) attrNames attrValues concatMap filter foldl' head length listToAttrs map mapAttrs;
  defaultComputer = {
    processors = 4; memory = 4; disk = 20;   # GB
    minutes = null;                          # null (no arbitrary wall-clock limit) or 1..1440 if explicitly bounded
    network = "none";                        # "none" (default, offline) or "internet" (opt-in)
    inkling = 0;            # jobs it may send to Inkling
    inherits = null;        # the state of another computer, or of a snapshot: all of its /work, or one folder. null: nothing
    conversation = false;   # its agents' conversations too: an agent of the same name continues, and all can be read
    work = { };             # files we put in /work
    agents = { };           # by name. They work at the same time
    sample = 1;             # another sample of the same computer, to see how much it varies by itself
  };
  defaultAgent = {
    cli = "shell";          # shell, claude, codex, agy, inkling. A shell runs its requests as commands
    model = "none"; effort = "none";   # every other CLI has to name its model (and effort, or "none" for inkling), so a run can't change with a CLI's own default
    requests = [ ];         # given one at a time, each after the last has finished
  };
  optionalAgentFields = {
    temperature = null; top_p = null; max_tokens = null; seed = null;   # optional inkling sampling/seed parameters; omitted when unspecified so default computer IDs stay unchanged
  };
  mergeCheckedAttrs = entityLabel: defaults: optional: overrides:
    let unknownKeys = filter (field: !(defaults ? ${field} || optional ? ${field})) (attrNames overrides);
    in if unknownKeys == [ ] then defaults // overrides else throw "${entityLabel} has no '${head unknownKeys}'";
in rec {
  id = value: builtins.substring 0 16 (builtins.hashString "sha256" (builtins.toJSON value));

  computer = overrides:
    let merged = mergeCheckedAttrs "a computer" defaultComputer { } overrides;
    in merged // { agents = mapAttrs (_: mergeCheckedAttrs "an agent" defaultAgent optionalAgentFields) merged.agents; };

  # The state of a computer once it has run. Named by the computer, not by the result.
  state = baseComputer: folder: { computer = id baseComputer; inherit folder; };

  # The state of a computer with declared relative paths excluded before child disk creation (StrictFresh).
  # Pair with `work.<path> = ...` to replace a file without parent bytes ever reaching the child disk.
  stateExcluding = baseComputer: folder: exclude: { computer = id baseComputer; inherit folder exclude; };

  # The state at one moment, also of a computer still working: `lab snapshot r0001` prints the name.
  snapshot = snapshotName: folder: { snapshot = snapshotName; inherit folder; };

  # Snapshot inheritance with declared relative paths excluded before child disk creation (StrictFresh).
  snapshotExcluding = snapshotName: folder: exclude: { snapshot = snapshotName; inherit folder exclude; };

  # The same resources, continuing from the state of baseComputer.
  fork = baseComputer: overrides:
    computer (baseComputer // { inherits = state baseComputer "."; work = { }; agents = { }; } // overrides);

  # A factorial design: every combination of the named fields. All come from one base, so nothing else can differ.
  factorial = baseComputer: factorLevels: listToAttrs (foldl'
    (combinations: factorName: concatMap (entry: map (levelName: {
      name = if entry.name == "" then levelName else "${entry.name}, ${levelName}";
      value = computer (entry.value // { ${factorName} = factorLevels.${factorName}.${levelName}; });
    }) (attrNames factorLevels.${factorName})) combinations)
    [ { name = ""; value = baseComputer; } ] (attrNames factorLevels));

  # What the runner reads: every computer by its id, and the most it could cost.
  plan = name: experiment: let
    allComputers = concatMap attrValues (attrValues experiment.computers);
    sumBy = metricFn: foldl' (total: comp: total + metricFn comp) 0 allComputers;
    agentValues = comp: attrValues comp.agents;
  in {
    inherit name;
    id = id experiment.computers;
    computers = listToAttrs (map (comp: { name = id comp; value = comp; }) allComputers);
    names = mapAttrs (_: mapAttrs (_: id)) experiment.computers;
    atMost = {
      computers = length allComputers;
      inklingJobs = sumBy (comp: comp.inkling);
      agents = sumBy (comp: length (filter (agent: agent.cli != "shell") (agentValues comp)));
      requests = sumBy (comp: foldl' (total: agent: total + length agent.requests) 0 (agentValues comp));
    };
  };
}
