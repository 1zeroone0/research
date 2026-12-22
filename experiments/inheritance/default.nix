# What should one agent hand to the next: its conclusion, its data, or everything it did?
#
# Two measurements of Inkling are written but not run (../base-or-post/swap.py and directions.py). Fresh agents forecast 24 of their results. All have the scripts.
# They differ in what they inherit: nothing; what six earlier findings concluded, one line each; what those measured; or both, with the whole log. Nobody can look up
# a result that doesn't exist, and the measurements run only when every forecast is in. RESEARCH.md planned this on c-0137, whose result is known; the conditions
# and the score are the same.
#
# The score of a question is its interval's width plus ten times the distance by which the result falls outside. That is lowest, on average, for an honest 80% interval.
with import ../../lib;
let
  code = removeAttrs (import ../base-or-post/code.nix) [ "chains.py" "final.json" "passages.py" "wordings.json" "base.npz" ];
  request = ''
    Inkling 2 Mini is a language model that runs its middle layers three times. Base is the model before post-training, Post the one after. Two measurements of it have been
    written but not run: /work/code/swap.py and /work/code/directions.py. Nobody has seen a result of either. Forecast them. Everything you have is in /work; there may
    be earlier work on the same model in /work/inherited.

    Write /work/forecast.json: for each question in /work/questions.json, [low, high], an interval you're 80% sure holds the result. Each question is scored as the width of your
    interval plus ten times the distance by which the result falls outside it. The mean over the questions counts, and lower is better. You can't run Inkling, and don't use
    the network. Then run python3 /work/check.py /work/forecast.json until it prints FORECAST, and stop.
  '';
  base = { minutes = 90; processors = 2; memory = 2; };
  work = inherited: { inherit code; "questions.json" = ./questions.json; "check.py" = ./check.py; } // inherited;
  conditions = { "A nothing" = work { }; "B conclusion" = work { inherited = ./given/conclusion; }; "C data" = work { inherited = ./given/data; }; "D history" = work { inherited = ./given/history; }; };
  agent = cli: model: { main = { inherit cli model; effort = "xhigh"; requests = [ request ]; }; };
  models = { claude = agent "claude" "claude-opus-5-6"; codex = agent "codex" "gpt-6.3-astra"; };
  gemini = { gemini.main = { cli = "agy"; model = "gemini-4-neon-high"; effort = "high"; requests = [ request ]; }; };
in {
  # Each group is one forecast by each model in each condition, so a night cut short still compares like with like. Twelve, not the six first planned: a forecast
  # turned out to take minutes, and these questions can only be asked before the measurements run.
  computers = builtins.listToAttrs (map (s: { name = "sample ${if s < 10 then "0" else ""}${toString s}"; value = factorial (base // { sample = s; }) { work = conditions; agents = models // (if s <= 2 then gemini else { }); }; }) [ 1 2 3 4 5 6 7 8 9 10 11 12 ]);

  # Written on 22 December, before any of it ran. `steps` is in questions.py.
  predictions = {
    handedOn = "every inheritance scores better than nothing, most on questions of no steps";
    depth = "the conclusion does nearly as well as the history on questions one finding answers, and falls behind as more have to be put together";
    weakenedIf = "the history's lead over the conclusion is no larger at two steps than at none";
    price = "the history costs several times the tokens of the data; per token the data is the better inheritance";
  };
}
