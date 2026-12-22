#!/bin/sh
# Switch both machines to what system/ says. Asks for your password on the Minisforum. Undo there: sudo nixos-rebuild switch --rollback
set -eu; cd "$(dirname "$0")/../../.."
COPYFILE_DISABLE=1 tar --no-xattrs --exclude target --exclude __pycache__ --exclude .DS_Store -cf - system lib | ssh -o BatchMode=yes minis 'rm -rf ~/next && mkdir ~/next && tar xf - -C ~/next'
ssh -t minis 'sudo nixos-rebuild switch --flake "path:$HOME/next?dir=system#minis"'
exec system/hosts/mac/setup.sh
