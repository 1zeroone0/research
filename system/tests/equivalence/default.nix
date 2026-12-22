# Two computers that inherit the same state can't be told apart from inside, whatever happened before them or beside them.
# The check must accept the real system and one built differently, and reject each broken one for its own reason.
with import ../../../lib;
let
  job = "model /work/job /work/out base job.py"; observe = "/work/job/observe";
  base = computer { processors = 2; memory = 1; disk = 1; minutes = 10; inkling = 1; work.job = ./job; };
in rec {
  computers = rec {
    parents = factorial base { requests = {
      apple = [ "seq 100000; echo apple | tee /tmp/a /var/tmp/a" job "rm -r /work/out" "echo done" ];
      melon = [ "echo melon | tee /tmp/m" ];
    }; };
    children = builtins.mapAttrs (_: p: fork p { requests = [ job observe ]; }) parents;
    control.given = computer (base // { requests = [ job observe ]; });   # the same state, given instead of inherited
  };

  accepts."state is copied instead of shared on disk" = { edit."src/computer.rs" = [ [ "--reflink=always" "--reflink=never" ] ]; };

  # The first four are how this system was when the check was written, 2026-12-21. The fifth was found while writing it.
  rejects = let also = from: to: ''if let Some(p) = &parent { run("cp", &["-a", text(&p.join("files/${from}"))?, text(&files.join("${to}"))?])?; }''; in {
    "temporary files are inherited" = { because = "/var/tmp/a";
      edit."src/computer.rs" = [ [ "    put_files(&work, " "    ${also "var/tmp" "var"}\n    put_files(&work, " ] ]; };
    "saved output is inherited" = { because = "/tmp/output/3.txt";
      edit."src/computer.rs" = [ [ "    put_files(&work, " "    ${also "tmp/output" "tmp"}\n    put_files(&work, " ] ]; };
    "an Inkling result is shared between computers" = { because = "saved result";
      edit."src/main.rs" = [
        [ ''join(format!("{run}-{id}"))'' "join(id)" ]
        [ "            Begin::Fresh(permit) => match self.compute(" ''
          Begin::Fresh(permit) if saved.exists() => {
                          let (mut h, out) = receive_job(File::open(&saved)?)?; h["log"] = json!("saved result");
                          journal.reply(permit, caller, key, json!({}))?; let mut b = Vec::new(); send_job(&mut b, &h, &out)?; b }
                      Begin::Fresh(permit) => match self.compute('' ]
      ]; };
    "a computer can appear before it is whole" = { because = "half-made";
      edit."src/computer.rs" = [ [ ''let new = at("building");'' ''let new = at("runs").join(&name);'' ] ]; };
    "every program on the machine can be seen" = { because = "built-later";
      edit."hosts/minis/sandbox.nix" = [ [ "--bind-ro=\${store}:/nix/store" "--bind-ro=/nix/store" ] ]; };
  };
}
