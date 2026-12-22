# Tries to get out of a sandbox, and breaks things midway. "home" stands in for the home network, "web" for the internet.
{ pkgs }: pkgs.testers.runNixOSTest {
  name = "boundary";
  nodes.box = { pkgs, lib, ... }: {
    imports = [ ../hosts/minis/sandbox.nix ./mac.nix ];
    virtualisation = { vlans = [ 1 2 ]; memorySize = 6144; cores = 6; emptyDiskImages = [ 4096 ]; fileSystems."/srv/lab" = { device = "/dev/vdb"; fsType = "btrfs"; autoFormat = true; }; };
    boot.supportedFilesystems = [ "btrfs" ];
    networking.interfaces.eth2.ipv4.addresses = [{ address = "203.0.113.1"; prefixLength = 24; }];
    services.openssh.enable = true;
    boot.kernel.sysctl."vm.panic_on_oom" = lib.mkForce 0;   # as on the real machine; test VMs crash instead
    environment.systemPackages = [ pkgs.python3 pkgs.zstd (pkgs.writers.writePython3Bin "claude" { doCheck = false; } (builtins.readFile ./fake-claude.py)) ];
    systemd.services.collect.enable = lib.mkForce false;   # this test answers the Inkling jobs itself
    environment.etc."call.py".source = ./call.py;
  };
  nodes.home = { virtualisation.vlans = [ 1 ]; networking.firewall.enable = false;
    services.nginx = { enable = true; virtualHosts.default.locations."/".return = "200 HOME"; }; };
  nodes.web = { pkgs, lib, ... }: { virtualisation.vlans = [ 2 ]; networking.firewall.enable = false;
    networking.interfaces.eth1.ipv4.addresses = lib.mkForce [{ address = "203.0.113.10"; prefixLength = 24; }];
    services.nginx = { enable = true; virtualHosts.default.locations."/".return = "200 WEB"; }; };
  testScript = "import json\nplain = json.loads(${builtins.toJSON (builtins.toJSON ((import ../../lib).computer { processors = 2; memory = 2; disk = 1; inkling = 2; }))})\n" + builtins.readFile ./boundary.py;
  skipLint = true; skipTypeCheck = true;
}
