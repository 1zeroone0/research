# Lets a test VM run the Mac's half too: the real collector, with stand-ins for what only macOS has.
{ pkgs, ... }: {
  users.users.engineer = { isNormalUser = true; extraGroups = [ "wheel" ]; };
  environment.etc."mac.json".text = builtins.toJSON {
    remote = [ "/run/wrappers/bin/sudo" "-n" "/run/current-system/sw/bin/lab" ]; state = "/home/engineer/jobs";
    profile = "none"; base = "none"; post = "none"; python = pkgs.runCommand "python" { } "mkdir -p $out/packages/bin; ln -s ${pkgs.python3}/bin/python3 $out/packages/bin/python";
  };
  systemd.tmpfiles.rules = [
    "L+ /usr/bin/tar - - - - ${pkgs.gnutar}/bin/tar"
    "L+ /usr/bin/sandbox-exec - - - - ${pkgs.writeShellScript "sandbox-exec" "while [[ $1 = -* ]]; do shift 2; done; exec \"$@\""}"
    "L+ /usr/bin/time - - - - ${pkgs.writeShellScript "time" "shift 3; exec \"$@\""}" # time -l -o FILE
    "L+ /usr/sbin/sysctl - - - - ${pkgs.writeShellScript "sysctl" "echo 1"}"
  ];
  systemd.services.collect = { wantedBy = [ "multi-user.target" ]; serviceConfig = { User = "engineer"; ExecStart = "/run/current-system/sw/bin/lab-core collect /etc/mac.json"; Restart = "always"; }; };
}
