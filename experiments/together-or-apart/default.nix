# Do four agents get further on one question when they share a computer?
#
# The question is real and open: on chains of facts in plain English, replacing half of Inkling's third pass by a constant cost Post twice what it cost
# Base (skipped-visits, not predicted). Each group is two of Claude and two of Codex, with eight Inkling jobs in all. In `together` they work in one computer and can read
# everything of each other's. In `apart` each has its own computer and a quarter of the jobs. Requests, files and agents are the same.
#
# Each agent forecasts the last measurement (../base-or-post/chains.py on final.json) before its first job and after its last. Nobody has run it, and three of its four
# wordings are only described to them. The score is that of ../inheritance. A group's forecast is the median of its four, low and high apart.
with import ../../lib;
let
  code = removeAttrs (import ../base-or-post/code.nix) [ "swap.py" "swap.json" "directions.py" "final.json" "base.npz" ] // { "wordings.json" = ./wordings.json; };
  requests = jobs: name: [ ''
    Inkling 2 Mini is a language model that runs its middle layers three times. Base is the model before post-training, Post the one after. /work/code/chains.py replaces visits
    30 to 35, the first half of the third pass, by a constant, and measures the loss that adds on chains of facts in plain English. On passages like those in
    wordings.json it added 0.62 to the loss of Post and 0.29 to that of Base. Nobody had predicted a difference. Find out where it comes from.

    You are ${name}. Make yourself a folder, /work/${name}, and keep your work in it. Others may be working on the same question in this computer; /work/shared is for whatever is worth handing to them, and is
    where to find what they have handed on. This computer may send ${toString jobs} Inkling jobs in all, two for each agent in it, and they can't be had back:
      model /work/code /work/${name}/1 both chains.py make SEED 48 3 mixed
    makes new passages and measures both models in one job. Read the scripts first. You may copy /work/code and change anything in the copy: the wordings, the arms, what is
    fitted. Keep a job under four minutes of computing and its output under 4 MB, and never write weights to it. Others are ahead of you in the queue, so give each job an hour.

    When all is done a last measurement runs: chains.py on 64 new passages in each of four wordings, three questions each, three chains, mixed. It has not been run.
    Before your first job, write /work/${name}/before.json: for each question in /work/questions.json, [low, high], an interval you're 80% sure holds the result. Each is
    scored as its width plus ten times the distance by which the result falls outside it. Then run python3 /work/check.py /work/${name}/before.json until it prints FORECAST.
    Then do your first job, and work out what it tells you. Don't use the network for anything but `model`.
  '' ''
    Look at what is in /work/shared now, and at what you know. Decide what would do most to change your mind, and spend a job on it if there is one left.
  '' ''
    Look at /work/shared once more. Then write /work/${name}/after.json, your forecast of the same questions now, and run python3 /work/check.py /work/${name}/after.json until it
    prints FORECAST. Then say in at most 150 words where the difference comes from, how sure you are, and what you couldn't rule out.
  '' ];
  models = { claude = "claude-opus-5-6"; codex = "gpt-6.3-astra"; };
  who = { a = "claude"; b = "codex"; c = "claude"; d = "codex"; };
  agent = jobs: name: cli: { inherit cli; model = models.${cli}; effort = "xhigh"; requests = requests jobs name; };
  base = { minutes = 300; processors = 4; memory = 4; work = { inherit code; shared."README" = "Anything worth handing to the others in this computer.\n"; "questions.json" = ./questions.json; "check.py" = ../inheritance/check.py; }; };
  group = sample: {
    together = computer (base // { inherit sample; inkling = 8; agents = builtins.mapAttrs (agent 8) who; });
  } // builtins.listToAttrs (map (n: { name = "apart ${n}"; value = computer (base // { inherit sample; inkling = 2; agents.${n} = agent 2 n who.${n}; }); }) (builtins.attrNames who));
in {
  computers = builtins.listToAttrs (map (s: { name = "group ${toString s}"; value = group s; }) [ 1 2 3 4 ]);

  # Written on 22 December, before any of it ran.
  predictions = {
    learning = "forecasts after two jobs score better than those before the first, in both";
    sharing = "together scores better than apart, because eight different jobs can be read by all four; it also uses more tokens";
    weakenedIf = "the groups apart do as well: then reading each other's results was worth less than it cost";
    limits = "four groups of each kind can only show a large difference. They tell us how much groups differ by themselves, which decides how many the next comparison needs";
  };
}
