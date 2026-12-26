{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";
    home-manager.url = "github:nix-community/home-manager/release-26.11";
    home-manager.inputs.nixpkgs.follows = "nixpkgs";
    rex.url = "https://pkgs.superlogical.com/rex/nix/preview.tar.gz";
  };
  outputs = { self, nixpkgs, home-manager, rex, ... }:
    let pkgs = import nixpkgs { system = "x86_64-linux"; config.allowUnfree = true; };
    in {
      nixosConfigurations.minis = nixpkgs.lib.nixosSystem {
        system = "x86_64-linux";
        modules = [
          ./hosts/minis/hardware-configuration.nix
          ./hosts/minis/configuration.nix
          ./hosts/minis/computers.nix
          home-manager.nixosModules.home-manager
          {
            home-manager.users.engineer = {
              imports = [ rex.homeManagerModules.default ];
              home.stateVersion = "26.11";
              programs.ssh.enable = true;
              programs.rex.enable = true;       # the rex command
              services.rex.enable = true;       # the server; config changes leave its sessions running
              services.rex.tailscale.enable = true;
              services.rex.tailscale.hostname = "minis-rex";
            };
          }
        ];
      };
      checks.x86_64-linux = let e = import ./tests/equivalence; in {
        boundary-isolation = import ./tests/boundary.nix { inherit pkgs; name = "boundary-isolation"; };
        boundary-lifecycle = import ./tests/boundary.nix { inherit pkgs; name = "boundary-lifecycle"; };
        boundary-ebpf = import ./tests/boundary.nix { inherit pkgs; name = "boundary-ebpf"; memorySize = 6144; cores = 4; };
        boundary-board = import ./tests/boundary.nix { inherit pkgs; name = "boundary-board"; };
        plans = import ./tests/boundary.nix { inherit pkgs; name = "plans"; };
        equivalence = import ./tests/equivalence.nix { inherit pkgs; };
      } // pkgs.lib.mapAttrs' (name: v: { name = "accepts ${name}"; value = import ./tests/equivalence.nix ({ inherit pkgs; } // v); }) e.accepts
        // pkgs.lib.mapAttrs' (name: v: { name = "rejects ${name}"; value = import ./tests/equivalence.nix ({ inherit pkgs; } // v); }) e.rejects;
    };
}
