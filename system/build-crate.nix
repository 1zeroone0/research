# Build one binary crate from the Cargo workspace without pulling unrelated sibling sources into its Nix hash.
# What it uses from crates.io is compiled in a derivation of its own that sees no workspace source, so no edit here rebuilds it.
{ pkgs, lib, root, pname, crateDirs, buildInputs ? [ ] }:
let
  allDirs = [ "rules" "primitives" "engine" "host" "guest" "collector" ];
  isLib = d: builtins.elem d [ "rules" "primitives" "engine" ];
  # The build with the sources of `crateDirs`, and an empty crate in place of every other.
  build = crateDirs: extra:
    let
      stubDirs = lib.subtractLists crateDirs allDirs;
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
    pkgs.rustPlatform.buildRustPackage ({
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
    } // extra);
  dependencies = build [ ] {
    pname = "${pname}-dependencies";
    cargoTestFlags = [ "-p" pname "--no-run" ];
    installPhase = "cp -r target $out";
    dontFixup = true;
  };
in
build crateDirs {
  # Cargo compiles again what is newer than its result. So all from crates.io, and its results, are as old as the Nix store dates them;
  # the sources here are new, and nothing compiled from an empty crate can pass for the real one.
  preBuild = ''
    cp -r --reflink=auto --preserve=timestamps ${dependencies} target; chmod -R u+w target
    find ../cargo-vendor-dir -exec touch -d @1 {} +; find crates -type f -exec touch {} +
  '';
}
