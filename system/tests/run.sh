#!/bin/sh
# Copy system/ and lib/ to the Minisforum and run the named checks of flake.nix there, in throwaway VMs. No name: all of them.
# Not here: the engine's tests and simulation, the mutants, the proofs and tests/inkling.py. The README has their commands.
# Changes nothing on the machine itself.
set -eu; cd "$(dirname "$0")/../.."
minis() { ssh -o BatchMode=yes minis "$@"; }
there=$(minis 'mktemp -d'); trap 'minis "rm -rf $there"' EXIT
COPYFILE_DISABLE=1 tar --no-xattrs --exclude target --exclude __pycache__ --exclude .DS_Store -cf - system lib | minis "tar xf - -C $there"
checks="path:$there?dir=system#checks.x86_64-linux"
if [ $# = 0 ]; then names=$(minis "nix eval --raw '$checks' --apply 'c: builtins.concatStringsSep \"\n\" (builtins.attrNames c)'"); else names=$(printf '%s\n' "$@"); fi
printf '%s\n' "$names" | sed 's/^/check: /'
# Six checks at a time, each in its own nix build, so a long one starts its VMs as soon as its own parts are ready.
printf '%s\n' "$names" | minis "xargs -d '\n' -P 6 -I{} nix build --no-link -L '$checks.\"{}\"' 2>&1"
echo "all $(printf '%s\n' "$names" | wc -l | tr -d ' ') passed"
