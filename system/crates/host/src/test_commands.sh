#!/bin/sh
# systemctl, systemd-run, busctl, tar, cp, chown and sync of the made-up machine in test_machine.rs. The
# current directory is the machine. A unit is on while on/UNIT exists; queued/ and loaded/ are alike.
# What a test adds is in `rules`: `before` runs before a command takes effect and `after` after it, both
# with its arguments.
me="${0##*/}"
line="$me $*"
# board-archive runs tar inside the pinned board, not at the machine root.
if [ "$line" = "tar --zstd -cf - ." ]; then [ -f board.wal ] && echo ARCHIVE_OK; exit $?; fi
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
"systemctl show -p Id -p MemoryMax lab.slice agents.slice")
    printf 'Id=lab.slice\nMemoryMax=%s\n\nId=agents.slice\nMemoryMax=1099511627776\n' "$(($(cat room_mb) * 1048576))" ;;
"systemctl show "*) false ;; # no usage to record
"systemctl -q is-active "*) [ -e "on/$3" ] || (exit 3) ;;
"systemctl daemon-reload")
    for d in run/systemd/system/*.service.d; do
        [ -e "$d" ] || continue
        d="${d##*/}"
        touch "loaded/${d%.service.d}"
    done ;;
"systemctl start make@"*) echo MADE > "srv/lab/building/${2#make@}/console" ;;
"systemctl start board-port@"*.socket)
    run="${2#board-port@}"; run="${run%.socket}"
    [ -e "loaded/board-port@$run" ] || broken "board-port@$run.socket was started without loaded board.conf"
    [ -f "run/systemd/system/board-port@$run.service.d/board.conf" ] || broken "board-port@$run.socket was started without board.conf"
    touch "on/$2" ;;
"systemctl start computer@"*)
    [ -e "loaded/$2" ] || broken "a computer was started without its limits"
    run="${2#computer@}" # what it requires stays on after it
    touch "on/net@$run" "on/queue@$run.socket" "on/trace@$run.socket" "on/$2" ;;
"systemctl start share@"*) touch "on/$2" ;;
"systemctl stop "*)
    shift
    for u; do
        base="${u%.service}"
        case "$base" in computer@*) rm -f "on/share@${base#computer@}" "on/agent-${base#computer@}"-* ;; esac
        rm -f "on/$u" "on/$base" "queued/$u" "queued/$base" "loaded/$u" "loaded/$base"
    done ;;
"systemd-run "*)
    board_turn=""
    for arg; do
        case "$arg" in
            --unit=agent-*) request="${arg#--unit=agent-}" ;;
            --setenv=BOARD_TURN=*) board_turn="${arg#--setenv=BOARD_TURN=}" ;;
        esac
    done
    run="${request%%-*}" n="${request##*-}"
    agent="${request#*-}" agent="${agent%-*}"
    echo "$request" >> asked
    if [ -n "$board_turn" ]; then
        echo "$request turn=$board_turn" >> asked_turns
    fi
    [ -e "on/computer@$run" ] || broken "an agent was asked while its computer was off"
    [ -e "on/share@$run" ] || broken "an agent was asked while its computer's share was off"
    echo 0 > "srv/lab/runs/$run/trace/$agent/$agent-$n.exit" ;; # it finishes at once
"busctl get-property "*)
    case "$line" in
    *board_2dport_40*)
        run="$(expr "$line" : '.*board_2dport_40\(r[0-9]*\)_2e')"
        unit="board-port@$run"
        conf="run/systemd/system/$unit.service.d/board.conf"
        if [ -e "loaded/$unit" ] && [ -f "$conf" ]; then
            bp="$(sed -n 's/^BindPaths=//p' "$conf")"
            envline="$(sed -n 's/^Environment=//p' "$conf")"
            if [ -n "$bp" ]; then
                echo "a(ssbt) 1 \"$bp\" \"$bp\" false 0"
            else
                echo "a(ssbt) 0"
            fi
            n=0; out=""
            for tok in $envline; do n=$((n + 1)); out="$out \"$tok\""; done
            echo "as $n$out"
        else
            echo "a(ssbt) 0"
            echo "as 0"
        fi ;;
    *)
        unit="computer@$(expr "$line" : '.*computer_40\(r[0-9]*\)_2e')"
        conf="run/systemd/system/$unit.service.d/limits.conf"
        limit() { sed -n "s/^$1=\([0-9]*\).*/\1/p" "$conf"; }
        if [ -e "loaded/$unit" ]; then
            echo "t $(($(limit CPUQuota) * 10000))"
            echo "t $(($(limit MemoryMax) * 1048576))"
            rmax="$(limit RuntimeMaxSec)"
            if [ -n "$rmax" ]; then
                echo "t $((rmax * 60000000))"
            else
                echo "t 18446744073709551615"
            fi
        else
            for _ in 1 2 3; do echo "t 18446744073709551615"; done
        fi ;;
    esac ;;
"cp "*) for to; do :; done; : > "$to" ;;
"tar "*) while [ "$1" != -cf ]; do shift; done; if [ "$2" = "-" ]; then echo "ARCHIVE_OK"; else : > "$2"; fi ;;
"chown "* | "sync "*) ;;
*) broken "the made-up machine has no: $line" ;;
esac
status=$?
after "$@"
exit $status
