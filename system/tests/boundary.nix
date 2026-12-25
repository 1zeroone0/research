# Tries to get out of a computer, and breaks things midway. "home" stands in for the home network, "web" for the internet.
{ pkgs, name ? "boundary-isolation", memorySize ? 12288, cores ? 6 }: pkgs.testers.runNixOSTest {
  inherit name;
  defaults.networking.dhcpcd.extraConfig = "interface eth0\nnoarp";   # eth0 is QEMU's own: nobody else to ask for the address, for 5 s
  nodes.box = { pkgs, lib, ... }: {
    imports = [ ../hosts/minis/computers.nix ./mac.nix ];
    virtualisation = { vlans = [ 1 2 ]; inherit memorySize cores; emptyDiskImages = [ 4096 ]; fileSystems."/srv/lab" = { device = "/dev/vdb"; fsType = "btrfs"; autoFormat = true; }; };
    boot.supportedFilesystems = [ "btrfs" ];
    networking.interfaces.eth2.ipv4.addresses = [{ address = "203.0.113.1"; prefixLength = 24; }];
    services.openssh.enable = true;
    environment.systemPackages = [ pkgs.python3 pkgs.zstd (pkgs.writers.writePython3Bin "claude" { doCheck = false; } (builtins.readFile ./fake-claude.py)) ];
    systemd.services.collect.enable = lib.mkForce false;   # this test answers the Inkling jobs itself
    environment.etc."call.py".source = ./call.py;
  };
  nodes.home = { virtualisation.vlans = [ 1 ]; networking.firewall.enable = false;
    services.nginx = { enable = true; virtualHosts.default.locations."/".return = "200 HOME"; }; };
  nodes.web = { pkgs, lib, ... }: { virtualisation.vlans = [ 2 ]; networking.firewall.enable = false;
    networking.interfaces.eth1.ipv4.addresses = lib.mkForce [{ address = "203.0.113.10"; prefixLength = 24; }];
    services.nginx = { enable = true; virtualHosts.default.locations."/".return = "200 WEB"; }; };
  testScript = "import json\nplain = json.loads(${builtins.toJSON (builtins.toJSON ((import ../../lib).computer { processors = 2; memory = 2; disk = 1; inkling = 2; }))})\n" + builtins.readFile ./helpers.py + builtins.readFile ./${name}.py;
  skipLint = true; skipTypeCheck = true;
}
