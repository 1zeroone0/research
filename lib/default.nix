# A computer is a value: its resources, the state it inherits, and the agents that act in it. Writing one down starts nothing.
#
# The computer is the boundary. Agents in one computer share all of its state and can read each other's conversations.
# Two computers share nothing observable, so any number of them can run at once.
# Its state is /work. Temporary files, saved output and Inkling results end with the computer.
# One gap we can't close: they take turns on one Inkling, so a wait is observable. Compare computing and tokens, never waiting.
let
  inherit (builtins) all attrNames attrValues concatMap elem filter foldl' genList head isAttrs isFunction isInt isList isString length listToAttrs map mapAttrs match removeAttrs sort stringLength substring;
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
  optionalComputerFields = {
    board = null;           # optional KvmLive board binding; omitted on solo computers so solo IDs never change
  };
  defaultAgent = {
    cli = "shell";          # shell, claude, codex, agy, inkling. A shell runs its requests as commands
    model = "none"; effort = "none";   # every other CLI has to name its model (and effort, or "none" for inkling), so a run can't change with a CLI's own default
    requests = [ ];         # given one at a time, each after the last has finished
  };
  optionalAgentFields = {
    onWake = null;          # board: prompt on each subsequent wake after the initial requests
    temperature = null; top_p = null; max_tokens = null; seed = null;   # optional inkling sampling/seed parameters; omitted when unspecified so default computer IDs stay unchanged
  };
  defaultBoardLimits = { max_body_bytes = 65536; }; # one wire frame, not a lifetime quota
  mergeCheckedAttrs = entityLabel: defaults: optional: overrides:
    let unknownKeys = filter (field: !(defaults ? ${field} || optional ? ${field})) (attrNames overrides);
    in if unknownKeys == [ ] then defaults // overrides else throw "${entityLabel} has no '${head unknownKeys}'";
  isValidBoardName = s: isString s && stringLength s >= 1 && stringLength s <= 32 && match "[a-z][a-z0-9_]*" s != null;
  isValidHex64 = s: isString s && stringLength s == 64 && match "[0-9a-f]{64}" s != null;
  isComputer = x: isAttrs x && all (f: x ? ${f}) (attrNames defaultComputer);
  isBoard = x: isAttrs x && isString (x.group or null) && isAttrs (x.members or null) && (x ? channels) && (x ? limits);
  sortUniqueStrings = label: xs:
    let
      sorted = sort (a: b: a < b) xs;
      hasDup = (foldl' (st: x: { prev = x; dup = st.dup || st.prev == x; }) { prev = null; dup = false; } sorted).dup;
    in if hasDup then throw "duplicate entry in ${label}" else sorted;
in rec {
  principles = ./principles.md;  # participant-safe first principles: mount via `work."AGENTS.md" = principles;`
  id = value: substring 0 16 (builtins.hashString "sha256" (builtins.toJSON value));

  computer = overrides:
    let
      merged = mergeCheckedAttrs "a computer" defaultComputer optionalComputerFields overrides;
      cleaned = if (merged.board or null) == null then removeAttrs merged [ "board" ] else merged;
    in cleaned // { agents = mapAttrs (_: mergeCheckedAttrs "an agent" defaultAgent optionalAgentFields) cleaned.agents; };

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
  # Strips any board binding so downstream computers forked from a board member are clean solo computers.
  fork = baseComputer: overrides:
    computer (removeAttrs baseComputer [ "board" ] // { inherits = state baseComputer "."; work = { }; agents = { }; } // overrides);

  # A factorial design: every combination of the named fields. All come from one base, so nothing else can differ.
  factorial = baseComputer: factorLevels: listToAttrs (foldl'
    (combinations: factorName: concatMap (entry: map (levelName: {
      name = if entry.name == "" then levelName else "${entry.name}, ${levelName}";
      value = computer (entry.value // { ${factorName} = factorLevels.${factorName}.${levelName}; });
    }) (attrNames factorLevels.${factorName})) combinations)
    [ { name = ""; value = baseComputer; } ] (attrNames factorLevels));

  # For fixed experimental sequences only, build `n` requests from either a static prompt string or a `turn -> string` function (1-indexed).
  boardTurns = n: prompt:
    if !(isInt n && n >= 1) then
      throw "boardTurns requires a positive count"
    else if isFunction prompt then
      genList (i:
        let p = prompt (i + 1);
        in if isString p && p != "" then p else throw "boardTurns prompt must be a non-empty string"
      ) n
    else if isString prompt && prompt != "" then
      genList (_: prompt) n
    else
      throw "boardTurns prompt must be a non-empty string or turn function";

  # Expand groups at evaluation, not at delivery. Each member still owns one
  # computer; a group is just one public channel with an explicit wake set.
  # A computer function receives its own stable board-local name.
  # human = true (or a name) adds one host client, never a computer.
  # As before, channels replaces the defaults. extraChannels adds e.g. private replies.
  board = { members ? { }, groups ? { }, human ? null, channels ? null, extraChannels ? { }, limits ? { }, sample ? 1 }:
    let
      groupNames = attrNames groups;
      expand = prefix: { count, computer }:
        if !(isValidBoardName prefix) || prefix == "all" then throw "invalid board group name '${prefix}'"
        else if !(isInt count && count >= 1 && count <= 32) then throw "board group count must be 1..32"
        else genList (i: let name = prefix + toString (i + 1); in {
          inherit name;
          value = if isFunction computer then computer name else computer;
        }) count;
      expanded = mapAttrs expand groups;
      entries = concatMap (g: expanded.${g}) groupNames;
      machines = members // listToAttrs entries;
      peers = attrNames machines;
      client = if human == true then "human" else human;
      assisted = client != null;
      roster = if assisted then machines // { ${client}.kind = "human"; } else machines;
      memberNames = attrNames roster;
      memberCount = length memberNames;
      badMemberNames = filter (m: !(isValidBoardName m)) memberNames;
      nonComputers = filter (m: !(isComputer machines.${m}) || machines.${m} ? board) peers;
      validSlots = m:
        let agents = machines.${m}.agents; names = attrNames agents;
        in names != [ ] && length names <= 32 && all (a:
          let turns = length agents.${a}.requests;
          in match "[a-z][a-z0-9]{0,15}" a != null && turns >= 1
            && (!(agents.${a} ? onWake) || (isString agents.${a}.onWake && agents.${a}.onWake != ""))
        ) names;
      normLimits = mergeCheckedAttrs "board limits" defaultBoardLimits { } limits;
      limitsOk = isInt normLimits.max_body_bytes && normLimits.max_body_bytes >= 1 && normLimits.max_body_bytes <= 65536;
      normalizeChannel = raw:
        let
          merged = mergeCheckedAttrs "a board channel" { name = null; from = null; to = null; wake = null; allow = null; } { } raw;
          wakeList = if merged.wake == null then merged.to else merged.wake;
        in
          if !(isValidBoardName merged.name) then throw "invalid board channel name '${toString merged.name}'"
          else if !(isString merged.from && roster ? ${merged.from}) then throw "board channel '${merged.name}' has unknown sender '${toString merged.from}'"
          else if !(isList merged.to && all (t: isString t && roster ? ${t}) merged.to) then throw "board channel '${merged.name}' has invalid 'to' members"
          else if !(isList wakeList && all (w: elem w merged.to) wakeList) then throw "board channel '${merged.name}' has 'wake' member not in 'to'"
          else if assisted && elem client merged.to && (merged.from == client || !(elem client wakeList)) then throw "human inbox channels must be sent by a VM and wake the human"
          else if !(merged.allow == null || (isList merged.allow && length merged.allow <= 64 && all isValidHex64 merged.allow)) then throw "board channel '${merged.name}' has invalid 'allow' hashes"
          else {
            inherit (merged) name from;
            to = sortUniqueStrings "channel '${merged.name}' to" merged.to;
            wake = sortUniqueStrings "channel '${merged.name}' wake" wakeList;
            allow = if merged.allow == null then null else sortUniqueStrings "channel '${merged.name}' allow" merged.allow;
          };
      namedChannels = cs: map (name: { inherit name; } // cs.${name}) (attrNames cs);
      rawChannelList =
        if channels == null then
          map (m: let others = filter (o: o != m) memberNames; in { name = m; from = m; to = others; wake = others; allow = null; }) memberNames
          ++ (if !assisted then [ ] else concatMap (p: [
            { name = "at_${p}"; from = client; to = peers; wake = [ p ]; }
            { name = "dm_${p}"; from = client; to = [ p ]; wake = [ p ]; }
          ]) peers ++ map (g: {
            name = "at_${g}"; from = client; to = peers; wake = map (e: e.name) expanded.${g};
          }) groupNames)
        else if isAttrs channels then
          namedChannels channels
        else if isList channels then
          channels
        else
          throw "board channels must be null, a list, or an attrset";
      normChannels =
        let
          sorted = sort (a: b: a.name < b.name) (map normalizeChannel (rawChannelList ++ namedChannels extraChannels));
          _ = sortUniqueStrings "board channel names" (map (c: c.name) sorted);
        in if length sorted > 64 then throw "board allows at most 64 channels" else builtins.seq _ sorted;
      canonicalBoardSpec = {
        mode = "live";
        members = roster;
        inherit sample;
        channels = normChannels;
        limits = normLimits;
      };
      group = builtins.hashString "sha256" (builtins.toJSON canonicalBoardSpec);
      boundMembers = mapAttrs (m: comp: comp // { board = { inherit group; member = m; mode = "live"; }; }) machines;
    in
      if !(isAttrs members && isAttrs groups) then throw "board members and groups must be attrsets"
      else if length peers != length (attrNames members) + length entries
        || !(all (g: !(elem g memberNames)) groupNames) then throw "board group or generated member name collision"
      else if assisted && elem "all" peers then throw "all is reserved for broadcast"
      else if assisted && (!(isValidBoardName client) || elem client peers) then throw "human must be true or a distinct board name"
      else if memberCount < 2 || memberCount > 32 then throw "board requires 2 to 32 members"
      else if badMemberNames != [ ] then throw "invalid board member name '${head badMemberNames}'"
      else if nonComputers != [ ] then throw "board member '${head nonComputers}' must be a solo computer value"
      else if !(isInt sample && sample >= 1 && sample <= 1000) then throw "board sample must be an integer from 1 to 1000"
      else if !limitsOk then throw "board limits out of v1 bounds"
      else if assisted && !(all validSlots peers)
      then throw "each VM peer needs 1..32 valid agent slots with an initial request"
      else if assisted && foldl' (n: c: n + (if c.allow == null then 0 else length c.allow)) 0 normChannels > 256
      then throw "board allows at most 256 allow hashes"
      else {
        inherit group sample;
        members = boundMembers;
        channels = normChannels;
        limits = normLimits;
      } // (if assisted then { human = client; } else { });

  # What the runner reads: every computer by its id, and the most it could cost.
  plan = name: experiment: let
    rawComputers = experiment.computers or { };
    rawBoards = experiment.boards or { };
    boardsFromComputers = filter isBoard (attrValues rawComputers);
    boardsFromField =
      if isAttrs rawBoards then
        map (k:
          let b = rawBoards.${k};
          in if isBoard b then b else throw "experiment.boards.${k} is not a board"
        ) (attrNames rawBoards)
      else
        throw "experiment.boards must be an attrset of boards";
    allBoardValues = boardsFromComputers ++ boardsFromField;
    hasBoards = allBoardValues != [ ];
    sumBy = list: metricFn: foldl' (total: comp: total + metricFn comp) 0 list;
    agentValues = comp: attrValues comp.agents;
  in if !hasBoards then
    let
      allComputers = concatMap attrValues (attrValues experiment.computers);
      strayBoard = filter (c: c ? board) allComputers;
    in if strayBoard != [ ] then
      throw "computer '${id (head strayBoard)}' carries a board binding without its board in experiment"
    else {
      inherit name;
      id = id experiment.computers;
      computers = listToAttrs (map (comp: { name = id comp; value = comp; }) allComputers);
      names = mapAttrs (_: mapAttrs (_: id)) experiment.computers;
      atMost = {
        computers = length allComputers;
        inklingJobs = sumBy allComputers (comp: comp.inkling);
        agents = sumBy allComputers (comp: length (filter (agent: agent.cli != "shell") (agentValues comp)));
        requests = sumBy allComputers (comp: foldl' (total: agent: total + length agent.requests) 0 (agentValues comp));
      };
    }
  else
    let
      uniqueBoardsMap = foldl' (acc: b:
        let g16 = substring 0 16 b.group;
        in if acc ? ${g16} then
          if builtins.toJSON acc.${g16} == builtins.toJSON b then acc
          else throw "conflicting board definitions for group '${g16}'"
        else acc // { ${g16} = b; }
      ) { } allBoardValues;
      boardsMap = mapAttrs (_: b: {
        inherit (b) group sample channels limits;
        members = mapAttrs (_: id) b.members // (if b ? human then { ${b.human}.kind = "human"; } else { });
      }) uniqueBoardsMap;
      baseGroups = mapAttrs (_: v: if isBoard v then v.members else v) rawComputers;
      normalizedGroups = foldl' (acc: k:
        let b = rawBoards.${k};
        in if acc ? ${k} then
          if builtins.toJSON acc.${k} == builtins.toJSON b.members then acc
          else throw "conflicting group '${k}' in experiment.computers and experiment.boards"
        else acc // { ${k} = b.members; }
      ) baseGroups (attrNames rawBoards);
      groupComputers = concatMap attrValues (attrValues normalizedGroups);
      computersMap = listToAttrs (map (comp: { name = id comp; value = comp; }) groupComputers);
      allUniqueComputers = attrValues computersMap;
      checkBoardMember = comp:
        if !(comp ? board) then true
        else
          let
            g16 = substring 0 16 comp.board.group;
            b = boardsMap.${g16} or (throw "computer '${id comp}' references board '${g16}' missing from experiment");
          in if b.group != comp.board.group || (b.members.${comp.board.member} or null) != id comp then
            throw "computer '${id comp}' board binding disagrees with board '${g16}'"
          else true;
      _checked = all checkBoardMember allUniqueComputers;
    in builtins.seq _checked {
      inherit name;
      id = id { computers = normalizedGroups; boards = boardsMap; };
      computers = computersMap;
      boards = boardsMap;
      names = mapAttrs (_: mapAttrs (_: id)) normalizedGroups;
      atMost = {
        computers = length allUniqueComputers;
        inklingJobs = sumBy allUniqueComputers (comp: comp.inkling);
        agents = sumBy allUniqueComputers (comp: length (filter (agent: agent.cli != "shell") (agentValues comp)));
        requests = if all (c: all (a: !(a ? onWake)) (agentValues c)) allUniqueComputers
          then sumBy allUniqueComputers (comp: foldl' (total: agent: total + length agent.requests) 0 (agentValues comp))
          else null;
      };
    };
}
