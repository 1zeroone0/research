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

  accepts."state is copied instead of shared on disk" = { edit."crates/host/src/computer.rs" = [ [ "--reflink=always" "--reflink=never" ] ]; };

  # All but the boot line are how this system once was. The programs of the whole machine could be seen too, until each
  # computer had its own kernel and its own image of programs.
  rejects = {
    "an Inkling job can leave something for the next" = { because = "left by an earlier job";
      edit."crates/collector/src/collector.rs" = [ [
        "        if work.symlink_metadata().is_ok() {\n            fs::rename(&work, &old)?;\n            remove_tree_force(&old)?;\n        }\n        fs::create_dir(&work)?;\n        let (input, output) = (work.join(\"in\"), work.join(\"out\"));\n        fs::create_dir(&input)?;\n        fs::create_dir(&output)?;"
        "        let _ = fs::remove_dir_all(&work);\n        fs::create_dir_all(&work)?;\n        let (input, output) = (work.join(\"in\"), work.join(\"out\"));\n        fs::create_dir_all(&input)?;\n        fs::create_dir_all(&output)?;"
      ] ]; };
    "temporary files and saved output are inherited" = { because = "/var/tmp/a";
      edit."crates/host/src/computer.rs" = [ [
        "    write_file_atomic(\n        &new.join(\"manifest.json\"),"
        "    if let Some(p) = &parent { exec_checked(\"cp\", [\"-a\", path_to_str(&p.join(\"scratch.img\"))?, path_to_str(&new)?])?; }\n    write_file_atomic(\n        &new.join(\"manifest.json\"),"
      ] ]; };
    "the whole disk is inherited, not only its files" = { because = "inode";
      edit."crates/host/src/computer.rs" = [ [
        "    for dir in [\"conversations\", \"trace\"]"
        "    if let Some(p) = &old { exec_checked(\"cp\", [\"--reflink=always\", path_to_str(p)?, path_to_str(&disk)?])?; }\n    for dir in [\"conversations\", \"trace\"]"
      ] ]; };
    "the boot line says where a computer came from" = { because = "from=";
      edit."crates/host/src/computer.rs" = [ [
        "    write_file_atomic(&lines.join(\"machine\"), format_machine_env(d, n).as_bytes())?;"
        "    let from = d[\"inherits\"][\"computer\"].as_str().unwrap_or(\"nothing\");\n    let machine_env = format_machine_env(d, n).replace(\"GATEWAY=\\n\", &format!(\"GATEWAY=from={from}\\n\")).replace(\"\\nTAP=lab\", &format!(\" from={from}\\nTAP=lab\"));\n    write_file_atomic(&lines.join(\"machine\"), machine_env.as_bytes())?;"
      ] ]; };
    "an Inkling result is shared between computers" = { because = "saved result";
      edit."crates/collector/src/collector.rs" = [
        [ "join(format!(\"{run}-{id}\"))" "join(id)" ]
        [
          "            JournalAdmission::Fresh(permit) => {"
          "            JournalAdmission::Fresh(permit) if saved.exists() => {\n                let (mut h, out) = read_frame_bounded(File::open(&saved)?, MAX_JOB_RESULT_BYTES)?;\n                h[\"log\"] = json!(\"saved result\");\n                let fenced = stamp_worker_fence_header(h, &self.config.worker_id, epoch);\n                journal.record_reply(permit, json!({}))?;\n                let mut b = Vec::new();\n                write_frame(&mut b, &fenced, &out)?;\n                b\n            }\n            JournalAdmission::Fresh(permit) => {"
        ]
      ]; };
    "a computer can appear before it is whole" = { because = "half-made";
      edit."crates/host/src/computer.rs" = [
        [
          "    provision_work_disk(&new, "
          "    exec_checked(\"cp\", [\"-a\", path_to_str(&new)?, path_to_str(&state_path(\"runs\").join(&name))?])?;\n    provision_work_disk(&new, "
        ]
        [
          "    fs::rename(&new, "
          "    fs::remove_dir_all(state_path(\"runs\").join(&name))?; fs::rename(&new, "
        ]
      ]; };
  };
}
