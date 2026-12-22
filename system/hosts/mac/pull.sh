#!/bin/sh
# Copy every run that changed since the last copy from the Minisforum to the Mac. Runs live on one disk until this has run.
set -eu; dest=$HOME/rsc/data/runs; mkdir -p "$dest"
lab() { /usr/bin/ssh -o BatchMode=yes minis sudo -n /run/current-system/sw/bin/lab "$@" </dev/null; }
lab changes | while read -r run stamp; do
  [ -e "$dest/$run-$stamp.tar.zst" ] && continue
  lab archive "$run" >"$dest/.$run.part"
  /usr/bin/tar -tf "$dest/.$run.part" ./manifest.json >/dev/null
  mv "$dest/.$run.part" "$dest/$run-$stamp.tar.zst"; echo "saved $run"
done
