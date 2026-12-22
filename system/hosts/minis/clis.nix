# The three CLIs, each from its own maker, at one exact version. An update is a change here, tested like any other.
final: prev: let inherit (final) fetchurl lib; in {
  claude-code = prev.claude-code.overrideAttrs (_: rec {
    version = "2.1.355";
    src = fetchurl { url = "https://downloads.claude.ai/claude-code-releases/${version}/linux-x64/claude.zst"; sha256 = "e0e4c62c5d9c9ae6b8c66104ab3dedca89d8b702fddd21a219a44e4a57a18426"; };
  });
  codex = final.stdenvNoCC.mkDerivation rec {
    pname = "codex"; version = "0.179.0"; dontUnpack = true;
    src = fetchurl { url = "https://github.com/openai/codex/releases/download/rust-v${version}/codex-package-x86_64-unknown-linux-musl.tar.gz"; sha256 = "415bdd1152999b6d54c36986fb8f0b6fcf0ed6dfd1fdeab6f3137273cf1eb3cf"; };
    installPhase = "mkdir -p $out; tar -xzf $src -C $out; test -x $out/bin/codex";
  };
  antigravity-cli = prev.antigravity-cli.overrideAttrs (_: {
    version = "1.6.2";
    src = fetchurl { url = "https://storage.googleapis.com/antigravity-public/antigravity-cli/1.6.2-5702762789470208/linux-x64/cli_linux_x64.tar.gz"; sha512 = "97ce6d696c04f8cc871a92097c043e0f9d092298963a7ec2af8d9b5f72d83dc2b62ebb067fbf2ab8d4d06bbabb91408504dbfd24f93f557fd39d40088cdae971"; };
  });
}
