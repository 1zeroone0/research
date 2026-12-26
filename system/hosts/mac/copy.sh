#!/bin/sh
# Second copies, every ten minutes: runs and boards from the Minisforum to this Mac, then everything that can't be rebuilt to Google Drive.
# A run is copied when it has ended, and once an hour while it is on. Only the latest copy of each is kept here.
# Weights and Python are left out: both can be downloaded again, exactly.
set -eu; cd "$(dirname "$0")/../../.."; mkdir -p data/runs data/boards data/copied
lab() { /usr/bin/ssh -o BatchMode=yes -o ConnectTimeout=10 minis sudo -n /run/current-system/sw/bin/lab "$@" </dev/null; }
age() { echo $(($(date +%s) - $(stat -f %m "$1" 2>/dev/null || echo 0))); }

lab changes >data/copied/.changes || echo "the Minisforum did not answer" >&2
while read -r run stamp on; do
  to=data/runs/$run.tar.zst; mark=data/copied/$run
  [ "$(cat "$mark" 2>/dev/null)" != "$stamp $on" ] || continue
  if [ "$on" = on ] && [ "$(age "$to")" -lt 3600 ]; then continue; fi
  lab archive "$run" >"$to.part" || { echo "$run was not copied" >&2; rm -f "$to.part"; continue; } # whole, or it isn't kept
  mv "$to.part" "$to"; echo "$stamp $on" >"$mark"; echo "$(date '+%F %T') copied $run"
done <data/copied/.changes

# Sealed boards (fails open if minis is still running pre-deploy lab without board-changes/board-archive).
if lab board-changes >data/copied/.board-changes.part 2>/dev/null; then
  mv data/copied/.board-changes.part data/copied/.board-changes
  while read -r board stamp on; do
    case "$board" in ""|*/*|.|..) continue ;; esac
    to=data/boards/$board.tar.zst; mark=data/copied/board-$board
    [ "$(cat "$mark" 2>/dev/null)" != "$stamp $on" ] || continue
    if [ "$on" = on ] && [ "$(age "$to")" -lt 3600 ]; then continue; fi
    lab board-archive "$board" >"$to.part" && [ -s "$to.part" ] || { echo "board $board was not copied" >&2; rm -f "$to.part"; continue; }
    mv "$to.part" "$to"; echo "$stamp $on" >"$mark"; echo "$(date '+%F %T') copied board $board"
  done <data/copied/.board-changes
else
  rm -f data/copied/.board-changes.part
fi

# A background program may write to the drive but not list it. So setup.sh found the folder, and what was sent is remembered here.
drive=$(cat data/drive) && [ -d "$drive/runs" ] || { echo "no Google Drive folder: run setup.sh" >&2; exit 1; }
put() { # NAME STAMP COMMAND...: write the command's output to the drive, unless it was sent with this stamp
  name=$1 stamp=$2; shift 2; mark=data/copied/drive-$(echo "$name" | tr / -)
  [ "$(cat "$mark" 2>/dev/null)" != "$stamp" ] || return 0
  "$@" >data/copied/.part; cp data/copied/.part "$drive/$name"; cmp -s data/copied/.part "$drive/$name"; rm data/copied/.part
  echo "$stamp" >"$mark"; echo "$(date '+%F %T') sent $name"
}
newest() { find "$@" -type f -exec stat -f %m {} + 2>/dev/null | sort -n | tail -1; }
pack() { COPYFILE_DISABLE=1 /usr/bin/tar -czf - "$@"; } # gzip: macOS has nothing of its own for zstd
for f in data/runs/*.tar.zst; do [ -e "$f" ] || continue; put "runs/$(basename "$f")" "$(stat -f %m "$f")" cat "$f"; done
for f in data/boards/*.tar.zst; do
  [ -e "$f" ] || continue
  [ -d "$drive/boards" ] || mkdir -p "$drive/boards"
  put "boards/$(basename "$f")" "$(stat -f %m "$f")" cat "$f"
done
[ "$(age data/copied/drive-history.tar.gz)" -lt 86400 ] || put history.tar.gz "$(newest data/history)" pack data/history
mkdir -p data/jobs data/experiments; put results.tar.gz "$(newest data/jobs data/experiments)" pack data/jobs data/experiments
put code.bundle "$(git rev-parse HEAD)" git bundle create -q - --all
