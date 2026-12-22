# Tries to get out of a sandbox, and breaks things midway. "home" stands in for the home network, "web" for the internet.
{ pkgs }: pkgs.testers.runNixOSTest {
  name = "boundary";
  nodes.box = { pkgs, lib, ... }: {
    imports = [ ../hosts/minis/sandbox.nix ];
    virtualisation = { vlans = [ 1 2 ]; memorySize = 6144; cores = 6; emptyDiskImages = [ 4096 ]; };
    boot.supportedFilesystems = [ "btrfs" ];
    networking.interfaces.eth2.ipv4.addresses = [{ address = "203.0.113.1"; prefixLength = 24; }];
    services.openssh.enable = true;
    users.users.engineer = { isNormalUser = true; extraGroups = [ "wheel" ]; };
    environment.systemPackages = [ pkgs.python3 pkgs.zstd (pkgs.writers.writePython3Bin "claude" { doCheck = false; } (builtins.readFile ./fake-claude.py)) ];
    # Limits below what this VM has, to see whether a sandbox is told the truth about them.
    systemd.services."sandbox@".serviceConfig = { CPUQuota = lib.mkForce "200%"; MemoryMax = lib.mkForce "2G"; };
    environment.etc."call.py".source = ./call.py;
  };
  nodes.home = { virtualisation.vlans = [ 1 ]; networking.firewall.enable = false;
    services.nginx = { enable = true; virtualHosts.default.locations."/".return = "200 HOME"; }; };
  nodes.web = { pkgs, lib, ... }: { virtualisation.vlans = [ 2 ]; networking.firewall.enable = false;
    networking.interfaces.eth1.ipv4.addresses = lib.mkForce [{ address = "203.0.113.10"; prefixLength = 24; }];
    services.nginx = { enable = true; virtualHosts.default.locations."/".return = "200 WEB"; }; };
  testScript = builtins.readFile ./boundary.py;
  skipLint = true; skipTypeCheck = true;
}
