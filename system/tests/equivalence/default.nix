# Two computers that inherit the same state can't be told apart from inside, whatever happened before them or beside them.
# The check must accept the real system and one built differently, and reject each broken one for its own reason.
with import ../../../lib;
let
  job = "model /work/job /work/out base job.py"; observe = "/work/job/observe";
  base = computer { processors = 2; memory = 1; disk = 1; minutes = 10; inkling = 1; work.job = ./job; };
  asks = requests: { a = { inherit requests; }; };
  given = base.work // { kept = "kept\n"; };   # what both parents leave behind, by different routes
in rec {
  computers = rec {
    parents = factorial base { agents = builtins.mapAttrs (_: asks) {
      apple = [ "seq 100000; echo apple | tee /tmp/a /var/tmp/a; echo gone > gone; echo kept > kept; rm gone" job "rm -r /work/out" "echo done" ];
      melon = [ "echo melon | tee /tmp/m; echo kept > kept" ];
    }; };
    children = builtins.mapAttrs (_: p: fork p { agents = asks [ job observe ]; }) parents;
    control.given = computer (base // { work = given; agents = asks [ job observe ]; });   # the same state, given instead of inherited
  };

  accepts."state is copied instead of shared on disk" = { edit."src/computer.rs" = [ [ "--reflink=always" "--reflink=never" ] ]; };

  # All but the boot line are how this system once was. The programs of the whole machine could be seen too, until each
  # computer had its own kernel and its own image of programs.
  rejects = {
    "an Inkling job can leave something for the next" = { because = "left by an earlier job";
      edit."src/main.rs" = [ [ "        if work.exists() { fs::rename(&work, &old)?; clear()?; }\n        fs::create_dir(&work)?;" "        let _ = fs::remove_dir_all(&work); fs::create_dir_all(&work)?;" ]
        [ "fs::create_dir(&input)?; fs::create_dir(&output)?;" "fs::create_dir_all(&input)?; fs::create_dir_all(&output)?;" ] ]; };
    "temporary files and saved output are inherited" = { because = "/var/tmp/a";
      edit."src/computer.rs" = [ [ "    fs::write(new.join(\"manifest.json\")" ''
            if let Some(p) = &parent { run("cp", &["-a", text(&p.join("scratch.img"))?, text(&new)?])?; }
            fs::write(new.join("manifest.json")'' ] ]; };
    "the whole disk is inherited, not only its files" = { because = "inode";
      edit."src/computer.rs" = [ [ "    for dir in [\"conversations\", \"trace\"]" ''
            if let Some(p) = &old { run("cp", &["--reflink=always", text(p)?, text(&disk)?])?; }
            for dir in ["conversations", "trace"]'' ] ]; };
    "the boot line says where a computer came from" = { because = "from=";
      edit."src/computer.rs" = [ [ "address(2), address(1))" ''address(2), format!("{} from={}", address(1), d["inherits"]["computer"].as_str().unwrap_or("nothing")))'' ] ]; };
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
      edit."src/computer.rs" = [
        [ ''    fill(&new, '' ''
              run("cp", &["-a", text(&new)?, text(&at("runs").join(&name))?])?;
              fill(&new, '' ]
        [ "    fs::rename(&new, " "    fs::remove_dir_all(at(\"runs\").join(&name))?; fs::rename(&new, " ]
      ]; };
  };
}
