# Lets a test VM run the Mac's half too: the real collector, with stand-ins for what only macOS has.
{ pkgs, lib, ... }:
let
  labCollectPkg = import ../build-crate.nix {
    inherit pkgs lib;
    root = ../.;
    pname = "lab-collect";
    crateDirs = [ "rules" "primitives" "collector" ];
  };
in
{
  users.users.engineer = { isNormalUser = true; extraGroups = [ "wheel" ]; };
  environment.systemPackages = [ labCollectPkg ];
  environment.etc."mac.json".text = builtins.toJSON {
    remote = [ "/run/wrappers/bin/sudo" "-n" "/run/current-system/sw/bin/lab" ]; state = "/home/engineer/jobs";
    profile = "none"; base = "none"; post = "none"; published = { }; python = pkgs.runCommand "python" { } "mkdir -p $out/packages/bin; ln -s ${pkgs.python3}/bin/python3 $out/packages/bin/python";
  };
  systemd.tmpfiles.rules = [
    "L+ /usr/bin/tar - - - - ${pkgs.gnutar}/bin/tar"
    "L+ /usr/bin/sandbox-exec - - - - ${pkgs.writeShellScript "sandbox-exec" "while [[ $1 = -* ]]; do shift 2; done; exec \"$@\""}"
    "L+ /usr/bin/time - - - - ${pkgs.writeShellScript "time" "shift 3; exec \"$@\""}" # time -l -o FILE
    "L+ /usr/sbin/sysctl - - - - ${pkgs.writeShellScript "sysctl" "echo 1"}"
  ];
  systemd.services.collect = { wantedBy = [ "multi-user.target" ]; serviceConfig = { User = "engineer"; ExecStart = "${labCollectPkg}/bin/lab-collect collect /etc/mac.json"; Restart = "always"; }; };
}
