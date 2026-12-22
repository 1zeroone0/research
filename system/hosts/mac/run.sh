#!/bin/sh
# run.sh EXPERIMENT[/FILE] [go]: turn experiments/EXPERIMENT (default.nix, or FILE.nix in it) into a plan, record it, and print what it could cost at most.
# With "go", the Minisforum carries it out, whether or not this Mac stays on. Sending it again carries on where it was.
set -eu; cd "$(dirname "$0")/../../.."; file=${1%.nix}
[ -f "experiments/$file/default.nix" ] || file=$file.nix; [ -e "experiments/$file" ] || { echo "no experiment $1" >&2; exit 1; }
name=$(printf %s "${file%.nix}" | tr / -)
plan=$(COPYFILE_DISABLE=1 tar --no-xattrs --exclude __pycache__ --exclude .DS_Store -cf - lib experiments | ssh -o BatchMode=yes minis 'T=$(mktemp -d) && trap "rm -rf $T" EXIT && tar xf - -C "$T" && cd "$T" && nix eval --impure --raw --expr "with import ./lib; builtins.toJSON (plan \"'"$name"'\" (import ./experiments/'"$file"'))"')
file=data/experiments/$name-$(printf %s "$plan" | /usr/bin/python3 -I -c 'import json, sys; print(json.load(sys.stdin)["id"])').json
mkdir -p data/experiments; [ -e "$file" ] || printf '%s\n' "$plan" >"$file"
printf '%s' "$plan" | /usr/bin/python3 -I -c 'import json, sys; print("at most:", json.load(sys.stdin)["atMost"])'; echo "plan: $file"
[ "${2-}" != go ] || ssh -o BatchMode=yes minis sudo -n /run/current-system/sw/bin/lab run <"$file"
