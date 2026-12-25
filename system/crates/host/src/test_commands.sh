#!/bin/sh
# systemctl, systemd-run, busctl, tar, cp, chown and sync of the made-up machine in test_machine.rs. The
# current directory is the machine. A unit is on while on/UNIT exists; queued/ and loaded/ are alike.
# What a test adds is in `rules`: `before` runs before a command takes effect and `after` after it, both
# with its arguments.
me="${0##*/}"
line="$me $*"
echo "$line" >> log
nth=0; while read -r _; do nth=$((nth + 1)); done < log # which command this is

# Something happened that never may.
broken() { echo "$*" >> broken; }
# lab-host dies here.
die() { kill -9 "$PPID"; exit 1; }
# Runs another lab-host to its end, without `rules`.
other_lab_host() { LAB_TEST_NESTED=1 LAB_TEST_DO="$*" "$LAB_TEST_BIN" --exact "$LAB_TEST_CHILD" --ignored --nocapture; }

before() { :; }
after() { :; }
[ -n "$LAB_TEST_NESTED" ] || . ./rules
before "$@"

case "$line" in
"systemctl list-units"*)
    case "$line" in *"agent-*"*) units='on/*' ;; *) units='on/computer@*' ;; esac
    for u in $units; do [ -e "$u" ] && echo "${u#on/}.service loaded active running -"; done
    true ;;
"systemctl list-jobs"*)
    for u in queued/*; do [ -e "$u" ] && echo "1 ${u#queued/}.service start waiting"; done
    true ;;
"systemctl show -P MemoryMax lab.slice") echo $(($(cat room_mb) * 1048576)) ;;
"systemctl show -P MemoryMax agents.slice") echo 1099511627776 ;;
"systemctl show "*) false ;; # no usage to record
"systemctl -q is-active "*) [ -e "on/$3" ] || (exit 3) ;;
"systemctl daemon-reload")
    for d in run/systemd/system/*.service.d; do d="${d##*/}"; touch "loaded/${d%.service.d}"; done ;;
"systemctl start make@"*) echo MADE > "srv/lab/building/${2#make@}/console" ;;
"systemctl start computer@"*)
    [ -e "loaded/$2" ] || broken "a computer was started without its limits"
    run="${2#computer@}" # what it requires stays on after it
    touch "on/net@$run" "on/queue@$run.socket" "on/trace@$run.socket" "on/$2" ;;
"systemctl start share@"*) touch "on/$2" ;;
"systemctl stop "*)
    shift
    for u; do
        case "$u" in computer@*) rm -f "on/share@${u#computer@}" "on/agent-${u#computer@}"-* ;; esac
        rm -f "on/$u" "queued/$u" "loaded/$u"
    done ;;
"systemd-run "*)
    for arg; do case "$arg" in --unit=agent-*) request="${arg#--unit=agent-}" ;; esac; done
    run="${request%%-*}" n="${request##*-}"
    agent="${request#*-}" agent="${agent%-*}"
    echo "$request" >> asked
    [ -e "on/computer@$run" ] || broken "an agent was asked while its computer was off"
    [ -e "on/share@$run" ] || broken "an agent was asked while its computer's share was off"
    echo 0 > "srv/lab/runs/$run/trace/$agent/$agent-$n.exit" ;; # it finishes at once
"busctl get-property "*)
    unit="computer@$(expr "$line" : '.*computer_40\(r[0-9]*\)_2e')"
    conf="run/systemd/system/$unit.service.d/limits.conf"
    limit() { sed -n "s/^$1=\([0-9]*\).*/\1/p" "$conf"; }
    if [ -e "loaded/$unit" ]; then
        echo "t $(($(limit CPUQuota) * 10000))"
        echo "t $(($(limit MemoryMax) * 1048576))"
        echo "t $(($(limit RuntimeMaxSec) * 60000000))"
    else
        for _ in 1 2 3; do echo "t 18446744073709551615"; done
    fi ;;
"cp "*) for to; do :; done; : > "$to" ;;
"tar "*) while [ "$1" != -cf ]; do shift; done; : > "$2" ;;
"chown "* | "sync "*) ;;
*) broken "the made-up machine has no: $line" ;;
esac
status=$?
after "$@"
exit $status
