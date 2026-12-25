# Runs tests/equivalence on one version of the system, in a VM: the real one, or one with edits. `because` names the reason to reject it.
{ pkgs, edit ? { }, because ? null }:
let
  lib = import ../../lib;
  experiment = import ./equivalence;
  replace = file: e: "substituteInPlace ${file} --replace-fail ${pkgs.lib.escapeShellArg (builtins.head e)} ${pkgs.lib.escapeShellArg (pkgs.lib.last e)}\n";
  system = if edit == { } then ../. else pkgs.runCommand "edited-system" { } ("cp -r ${../.} $out; chmod -R u+w $out; cd $out\n"
    + pkgs.lib.concatStrings (pkgs.lib.concatLists (pkgs.lib.mapAttrsToList (file: map (replace file)) edit)));
  write = name: computers: pkgs.writeText name (builtins.toJSON (lib.plan name { inherit computers; }));
in pkgs.testers.runNixOSTest {
  name = "equivalence";
  nodes.box = { pkgs, ... }: {
    networking.dhcpcd.extraConfig = "interface eth0\nnoarp";   # eth0 is QEMU's own: nobody else to ask for the address, for 5 s
    imports = [ "${system}/hosts/minis/computers.nix" "${system}/tests/mac.nix" ];
    virtualisation = { memorySize = 5120; cores = 4; emptyDiskImages = [ 4096 ]; fileSystems."/srv/lab" = { device = "/dev/vdb"; fsType = "btrfs"; autoFormat = true; }; };
    boot.supportedFilesystems = [ "btrfs" ];
    environment.etc = { "plan.json".source = write "plan.json" experiment.computers; "first.json".source = write "first.json" { inherit (experiment.computers) control; }; };
  };
  testScript = "import json\nbecause = json.loads(${builtins.toJSON (builtins.toJSON because)})\n" + builtins.readFile ./equivalence.py;
  skipLint = true; skipTypeCheck = true;
}
