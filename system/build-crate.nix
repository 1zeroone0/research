# Build one binary crate from the Cargo workspace without pulling unrelated sibling sources into its Nix hash.
{ pkgs, lib, root, pname, crateDirs, buildInputs ? [ ] }:
let
  allDirs = [ "rules" "primitives" "engine" "host" "guest" "collector" ];
  stubDirs = lib.subtractLists crateDirs allDirs;
  isLib = d: builtins.elem d [ "rules" "primitives" "engine" ];
  stubCmds = lib.concatMapStrings (d:
    let
      file = if isLib d then "lib.rs" else "main.rs";
      body = if isLib d then "" else "fn main() {}";
    in ''
      mkdir -p "$sourceRoot/crates/${d}/src"
      printf '%s\n' '${body}' > "$sourceRoot/crates/${d}/src/${file}"
    ''
  ) stubDirs;
in
pkgs.rustPlatform.buildRustPackage {
  inherit pname buildInputs;
  version = "0.1.0";
  src = lib.fileset.toSource {
    inherit root;
    fileset = lib.fileset.unions (
      [ (root + "/Cargo.toml") (root + "/Cargo.lock") ]
      ++ map (d: root + "/crates/${d}") crateDirs
      ++ map (d: root + "/crates/${d}/Cargo.toml") stubDirs
    );
  };
  cargoLock.lockFile = root + "/Cargo.lock";
  cargoBuildFlags = [ "-p" pname ];
  cargoTestFlags = [ "-p" pname ];
  postUnpack = stubCmds;
}
