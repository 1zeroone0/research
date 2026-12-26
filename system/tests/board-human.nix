# nix eval --impure --file system/tests/board-human.nix --json
with import ../../lib;
let
  a = computer { agents.x.requests = boardTurns 3 "one"; };
  b = computer { agents.y.requests = boardTurns 2 "two"; };
  members = { inherit a b; };
  solo = plan "test" { computers.g.a = a; };
  pair = plan "test" { boards.g = board { inherit members; }; };
  chat = plan "test" { boards.g = board { inherit members; human = "roone"; }; };
  room = builtins.head (builtins.attrValues chat.boards);
  hash = x: builtins.hashString "sha256" (builtins.toJSON x);
  fits = opts: (builtins.tryEval (board ({ inherit members; human = true; } // opts)).group).success;
  peers = n: builtins.listToAttrs (builtins.genList (i: { name = "p${toString i}"; value = a; }) n);
  groups = {
    astra = { count = 2; computer = name: computer { agents.x.requests = boardTurns 3 name; }; };
    opus = { count = 1; computer = b; };
  };
  numbered = board { inherit groups; human = "roone"; };
  explicit = board {
    human = "roone";
    members = {
      astra1 = groups.astra.computer "astra1";
      astra2 = groups.astra.computer "astra2";
      opus1 = b;
    };
    extraChannels = {
      at_astra = { from = "roone"; to = [ "astra1" "astra2" "opus1" ]; wake = [ "astra1" "astra2" ]; };
      at_opus = { from = "roone"; to = [ "astra1" "astra2" "opus1" ]; wake = [ "opus1" ]; };
    };
  };
  numberedPlan = plan "test" { boards.g = numbered; };
in
# Exact full JSON (including all IDs) from 2cf4fff.
assert hash solo == "eedd3fe3a36582718897ec1f80349b54c09d31de1aaacdd75263931c7362ddd4";
# Default board identities intentionally change: no implicit post or call quota.
assert (builtins.head (builtins.attrValues pair.boards)).limits == { max_body_bytes = 65536; };
assert chat.atMost == pair.atMost && chat.id != pair.id && room.members.roone == { kind = "human"; };
assert hash chat == "80645c0eea9eb79c7c46002eeb096b9f9a3381210c88a2059f4b75f2a05848b6";
assert room.limits == { max_body_bytes = 65536; };
assert fits { members = peers 6; };
assert fits { members = peers 7; };
assert fits { members.a = computer { agents.main = { requests = [ "begin" ]; onWake = "read"; }; }; };
assert !(fits { members.a = computer { agents.main = { requests = [ "begin" ]; onWake = ""; }; }; });
assert fits { members.a = computer { agents.main.requests = boardTurns 101 "fixed"; }; };
assert !(fits { human = "a"; });
assert !(fits { members.a = computer { }; });
assert !(fits { members.a = computer { agents.x.requests = []; }; });
assert !(fits { channels.a = { from = "a"; to = [ "human" ]; wake = []; }; });
assert fits { extraChannels.reply = { from = "a"; to = [ "human" ]; }; };
assert fits { channels = []; };
# No new execution semantics or identity convention in the host.
assert numbered == explicit;
assert numberedPlan.atMost.computers == 3 && numberedPlan.atMost.requests == 8;
assert (board { inherit groups; human = true; channels = []; }).channels == [];
assert !(fits { inherit groups; members.astra1 = b; });
assert !(fits { inherit groups; members.astra = a; });
assert !(fits { inherit groups; human = "opus"; });
assert !(fits { groups.all = groups.opus; });
assert !(fits { groups.bad = { count = 0; computer = a; }; });
assert !(fits { groups.bad = { count = 1.5; computer = a; }; });
assert !(fits { inherit groups; extraChannels.at_astra = { from = "human"; to = [ "a" ]; }; });
assert !(fits { members = { inherit a; all = b; }; });
chat
