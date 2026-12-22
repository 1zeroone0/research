#!/bin/sh
# Copy system/ to the box and run its breakout test there, in throwaway VMs. Changes nothing on the box itself.
set -eu; cd "$(dirname "$0")/.."
COPYFILE_DISABLE=1 tar --exclude target --exclude .git -cf - . | ssh -o BatchMode=yes minis 'rm -rf ~/lab-build && mkdir ~/lab-build && tar xf - -C ~/lab-build && cd ~/lab-build && nix build --no-link -L "path:.#checks.x86_64-linux.boundary" 2>&1'
