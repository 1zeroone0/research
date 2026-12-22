# One forecast and one small group, before the night's run. The same requests and files; not among its samples.
with import ../../lib;
let group = (import ../together-or-apart).computers."group 1".together;
    find = f: s: builtins.head (builtins.filter f (builtins.attrValues s));
    history = find (c: c.agents.main.cli == "claude" && c.work.inherited or null == ../inheritance/given/history) (import ../inheritance).computers."sample 01";
in { computers.rehearsal = { forecast = computer (history // { sample = 99; }); group = computer (group // { sample = 99; inkling = 4; agents = { inherit (group.agents) a b; }; }); }; }
