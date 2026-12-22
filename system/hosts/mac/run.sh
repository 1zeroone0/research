#!/bin/sh
# run.sh EXPERIMENT [go]: turn experiments/EXPERIMENT into a plan, record it, and print what it could cost at most.
# With "go", the Minisforum carries it out, whether or not this Mac stays on. Sending it again carries on where it was.
set -eu; cd "$(dirname "$0")/../../.."; name=$1
[ -f "experiments/$name/default.nix" ] || { echo "no experiment $name" >&2; exit 1; }
plan=$(COPYFILE_DISABLE=1 tar --no-xattrs --exclude __pycache__ --exclude .DS_Store -cf - lib "experiments/$name" | ssh -o BatchMode=yes minis 'T=$(mktemp -d) && trap "rm -rf $T" EXIT && tar xf - -C "$T" && cd "$T" && nix eval --impure --raw --expr "with import ./lib; builtins.toJSON (plan \"'"$name"'\" (import ./experiments/'"$name"'))"')
file=data/experiments/$name-$(printf %s "$plan" | /usr/bin/python3 -I -c 'import json, sys; print(json.load(sys.stdin)["id"])').json
mkdir -p data/experiments; [ -e "$file" ] || printf '%s\n' "$plan" >"$file"
printf '%s' "$plan" | /usr/bin/python3 -I -c 'import json, sys; print("at most:", json.load(sys.stdin)["atMost"])'; echo "plan: $file"
[ "${2-}" != go ] || ssh -o BatchMode=yes minis sudo -n /run/current-system/sw/bin/lab run <"$file"
