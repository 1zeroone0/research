#!/bin/sh
# The night of 22 December, from start to finish, with nobody watching. Safe to start again: what is done is not done twice.
#   run.sh [UNTIL]   no new group of forecasts starts after UNTIL (09:15)
# Forecasts and groups side by side, then the measurements they were about, then the scores, then a fresh thread to read them.
set -u; cd "$(dirname "$0")/../.."; here=data/work/night; mkdir -p "$here"; py=data/python/packages/bin/python; until=${1:-09:15}
system/hosts/mac/work.py watch >/dev/null 2>&1 & watch=$!; trap 'kill $watch 2>/dev/null' EXIT
waves() { system/hosts/mac/waves.py "$@" || { sleep 120; system/hosts/mac/waves.py "$@"; } || { sleep 900; system/hosts/mac/waves.py "$@"; }; } # it carries on where it was
{ waves --until "$until" inheritance & forecasts=$! # its own rehearsal is over; the groups' may not be
  groups=0; if $py experiments/night/score.py rehearsal; then waves --until "$until" together-or-apart || groups=1; else echo "the groups were not started: their rehearsal failed"; fi
  wait $forecasts && [ $groups = 0 ]; echo $? >"$here/asked"; } 2>&1 | tee -a "$here/log.txt"
# Only when every forecast that will ever be made is in may there be an answer to leak.
if [ "$(cat "$here/asked")" = 0 ]; then waves base-or-post 2>&1 | tee -a "$here/log.txt"; else echo "NOT MEASURED: the forecasts broke off, see above" | tee -a "$here/log.txt"; fi
copy=gui/$(id -u)/research.copy # the scores are read from the copies on this Mac. Twice: the first may have begun before the last run ended
for i in 1 2; do launchctl kickstart "$copy"; sleep 5; while launchctl print "$copy" | grep -q '^	state = running'; do sleep 5; done; done >>"$here/log.txt" 2>&1
$py experiments/night/score.py >"$here/scores.txt" 2>&1; system/hosts/mac/work.py 12 >"$here/machines.txt" 2>&1; system/hosts/mac/work.py rows 12 >"$here/rows.jsonl" 2>/dev/null
echo "$(date +%H:%M:%S) scored; starting the thread" | tee -a "$here/log.txt"
rex new night-results --cwd "$PWD" -- claude --model claude-opus-5-6 --effort xhigh --permission-mode auto --name night-results "$(cat experiments/night/thread.txt)"
