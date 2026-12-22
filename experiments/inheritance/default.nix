# When one agent works something out, what should the next inherit: a summary, code, or the environment it worked in?
#
# A summary takes effect only if a model reads it and acts on it. Code takes effect when the machine executes it.
# So this asks how much is lost, and what it costs, each time understanding has to pass through a model.
#
# A pilot. It tests the apparatus and can't settle the question.
with import ../../lib;
let
  texts = import ./texts.nix;
  question = file: ''
    Inkling Base runs its middle layers three times. How much worse does it predict ${file} if they run only twice?
    Give the change in loss: the mean over every token of the text, in nats, at full precision, with one end-of-text
    token in front that isn't scored. `model` runs a script on Inkling. Answer with one number.
  '';

  # Each computer gets only the texts it is asked about, so nobody can work ahead.
  given = agent: names: computer {
    inherit agent; inkling = 8;
    work = { inkling = ../../lib/inkling; texts = builtins.listToAttrs (map (t: { name = t; value = texts.${t}; }) names); };
    requests = map (t: question "/work/texts/${t}") names;
  };

  # One line of descent for each agent, so a summary and code are used by the same kind of agent that wrote them.
  descent = agent: rec {
    first = given agent [ "first" ];

    # At the same moment, the same understanding is left in two forms. The third form is the environment itself, untouched.
    summary = fork first { conversation = true; requests = [ ''
      Another agent will be asked this about other texts. Leave it a summary in /work/left: everything it needs, and no code.
    '' ]; };
    code = fork first { conversation = true; requests = [ ''
      Another agent will be asked this about other texts. Leave it code: one program, /work/left/measure, that takes a text
      file and prints the number. No instructions beyond what it prints when run.
    '' ]; };

    next = factorial (given agent [ "harbor" "queue" "keys" "sums" ]) {
      inherits = { nothing = null; summary = state summary "left"; code = state code "left"; environment = state first "."; };
      sample = { "1" = 1; "2" = 2; };
    };
  };

  descents = builtins.listToAttrs (map (a: { name = a; value = descent a; }) [ "claude" "codex" "agy" ]);
in rec {
  computers = builtins.mapAttrs (_: d: { inherit (d) first summary code; } // d.next) descents;

  # After every request. We compute the right answers first and keep them where no computer can see them.
  measure = [ "error against the right answer" "tokens" "minutes" "commands" "Inkling seconds" ];

  # Written before anything runs, so we can be wrong.
  hypotheses = {
    code = "costs more to leave than a summary, then less at every request. We learn after how many it has paid for itself.";
    summary = "loses something: some answers are wrong because the reader rebuilt the measurement differently.";
    environment = "as accurate as code, and dearer to use. If it's cheaper, choosing what to leave isn't worth doing.";
    falsifiedIf = "a summary is as accurate and as cheap as code. Then passing through a model loses nothing here.";
    inconclusiveIf = "two samples of the same computer differ as much as two forms do.";
  };

  # Nothing here counts until this check has accepted the real system and rejected every broken one.
  requires = [ "system/tests/equivalence" ];
}
