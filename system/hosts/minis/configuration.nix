{ pkgs, ... }: {
  boot.loader.systemd-boot.enable = true;
  boot.loader.efi.canTouchEfiVariables = true;
  hardware.enableRedistributableFirmware = true;

  # Labels are set in step 6, so this builds before the drive is erased.
  fileSystems =
    let sub = name: extra: {
      device = "/dev/disk/by-label/nixos";
      fsType = "btrfs";
      options = [ "subvol=${name}" "compress=zstd" ] ++ extra;
    };
    in {
      "/" = sub "root" [ ];
      "/home" = sub "home" [ ];
      "/nix" = sub "nix" [ "noatime" ];
      "/srv/lab" = sub "lab" [ ];
      "/boot" = {
        device = "/dev/disk/by-label/BOOT";
        fsType = "vfat";
        options = [ "umask=0077" ];
      };
    };

  networking.hostName = "minis";          # DHCP and the firewall are on by default
  services.openssh = {
    enable = true;
    settings.PasswordAuthentication = false;
    settings.KbdInteractiveAuthentication = false;
    settings.PermitRootLogin = "no";
  };

  users.users.engineer = {
    isNormalUser = true;
    extraGroups = [ "wheel" ];
    linger = true;                        # starts Rex at boot, keeps it after logout
    openssh.authorizedKeys.keys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIBfkcNhnpzgeWncNHTL8zrRghLTDLAI3MxFw+su4gSZt" ];
  };

  nix.settings.experimental-features = [ "nix-command" "flakes" ];
  environment.systemPackages = with pkgs; [
    git btrfs-progs ethtool smartmontools strace bpftrace bpftools
    claude-code codex antigravity-cli     # for workers; never signed in as engineer
  ];
  nixpkgs.config.allowUnfree = true;      # claude-code and antigravity-cli
  nixpkgs.overlays = [ (import ./clis.nix) ];
  system.stateVersion = "26.11";
}
