# nix eval --impure --file system/tests/board-human.nix --json
with import ../../lib;
let
  a = computer { agents.x.requests = boardTurns 3 "one"; };
  b = computer { agents.y.requests = boardTurns 2 "two"; };
  members = { inherit a b; };
  solo = plan "test" { computers.g.a = a; };
  pair = plan "test" { boards.g = board { inherit members; }; };
  chat = plan "test" { boards.g = board { inherit members; human = "roone"; }; };
  room = chat.boards."434976b8af6a3feb";
  hash = x: builtins.hashString "sha256" (builtins.toJSON x);
  fits = opts: (builtins.tryEval (board ({ inherit members; human = true; } // opts)).group).success;
  peers = n: builtins.listToAttrs (builtins.genList (i: { name = "p${toString i}"; value = a; }) n);
in
# Exact full JSON (including all IDs) from 2cf4fff.
assert hash solo == "eedd3fe3a36582718897ec1f80349b54c09d31de1aaacdd75263931c7362ddd4";
assert hash pair == "e456d1e0fa2d7cf470755f08b4e85d6228967b5bd4fcd1a224cd111f59bdff8c";
assert chat.atMost == pair.atMost && chat.id != pair.id && room.members.roone == { kind = "human"; };
assert hash chat == "364df69d8ccfa0e6dccaa2b549666a2485382e6abda405870df24668d36f141f";
assert fits { members = peers 6; };
assert !(fits { members = peers 7; });
assert fits { members = peers 7; limits.max_posts_per_member = 14; };
assert fits { limits.max_calls_per_member = 80; };
assert !(fits { limits.max_calls_per_member = 79; });
assert !(fits { human = "a"; });
assert !(fits { members.a = computer { }; });
assert !(fits { members.a = computer { agents.x.requests = []; }; });
assert !(fits { channels.a = { from = "a"; to = [ "human" ]; wake = []; }; });
assert fits { extraChannels.reply = { from = "a"; to = [ "human" ]; }; };
assert fits { channels = []; };
chat
