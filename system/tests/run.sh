#!/bin/sh
# Copy system/ and lib/ to the Minisforum and run the named checks there, in throwaway VMs. No name: all of them.
# Changes nothing on the machine itself.
set -eu; cd "$(dirname "$0")/../.."
minis() { ssh -o BatchMode=yes minis "$@"; }
there=$(minis 'mktemp -d'); trap 'minis "rm -rf $there"' EXIT
COPYFILE_DISABLE=1 tar --no-xattrs --exclude target --exclude __pycache__ --exclude .DS_Store -cf - system lib | minis "tar xf - -C $there"
checks="path:$there?dir=system#checks.x86_64-linux"
if [ $# = 0 ]; then names=$(minis "nix eval --raw '$checks' --apply 'c: builtins.concatStringsSep \"\n\" (builtins.attrNames c)'"); else names=$(printf '%s\n' "$@"); fi
printf '%s\n' "$names" | sed 's/^/check: /'
printf '%s\n' "$names" | minis "while read -r n; do printf '%s\0' \"$checks.\\\"\$n\\\"\"; done | xargs -0 nix build --no-link --keep-going --max-jobs 6 -L 2>&1"
echo "all $(printf '%s\n' "$names" | wc -l | tr -d ' ') passed"
