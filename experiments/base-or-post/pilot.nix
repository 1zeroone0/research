with import ../../lib;
{ computers.pilot.all = computer { inkling = 2; minutes = 60; processors = 2; memory = 2;
    work.code = { inkling = ../../lib/inkling; "passages.py" = ./passages.py; "wordings.json" = ./wordings.json; "pilot.py" = ./pilot.py; };
    agents.main.requests = [ "model /work/code /work/out both pilot.py" ]; }; }
