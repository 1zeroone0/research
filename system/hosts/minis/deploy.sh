#!/bin/sh
# Send system/ to the Minisforum and switch to it. Asks for the password there. Undo: sudo nixos-rebuild switch --rollback
set -eu; cd "$(dirname "$0")/../.."
COPYFILE_DISABLE=1 tar --no-xattrs --exclude target --exclude .git -cf - . | ssh -o BatchMode=yes minis 'rm -rf ~/system && mkdir ~/system && tar xf - -C ~/system'
exec ssh -t minis 'sudo nixos-rebuild switch --flake path:/home/engineer/system#minis'
