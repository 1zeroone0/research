# lab: everything that can be asked of this machine. Runs as root; computers are made and described by lab-core.
# The Mac may use the verbs marked *, without a password. The others are the plan runner's steps, or need you.
root=/srv/lab
die() { echo "lab: $*" >&2; exit 1; }
valid() { [[ $1 =~ ^r[0-9]{4}$ && -d $root/runs/$1 ]] || die "no run $1"; }
plan() { [[ $1 =~ ^[0-9a-f]{16}$ && -e $root/plans/$1.json ]] || die "no plan $1"; }
job() { valid "$1"; [[ $2 =~ ^[0-9a-f]{16}$ ]] || die "not a job"; echo "$root/jobs/$1/$2"; }
on() { systemctl -q is-active "computer@$1"; }
copy() { "$CORE" copy "/run/lab/$1/vsock" "$root/runs/$1" "$2"; } # RUN TO: as it is at one moment, even while its agents work
used() { # what running it has cost, once for each time it was started
  local v=() p; for p in InvocationID CPUUsageNSec MemoryPeak; do v+=("$(systemctl show "computer@$1" -p $p --value)"); done
  if [[ ${v[0]} =~ ^[0-9a-f]{32}$ && ${v[1]} =~ ^[0-9]+$ && ${v[2]} =~ ^[0-9]+$ ]]; then echo "{\"cpu_seconds\": $((v[1] / 1000000000)), \"memory_mb\": $((v[2] / 1048576))}" >"$root/runs/$1/trace/used-${v[0]}.json"; fi
}

verb=${1:-status}; shift || true
case $verb in
run) name=$("$CORE" keep); touch "$root/plans/$name.on"; sync "$root/plans/$name.on"; systemctl reset-failed "plan@$name" 2>/dev/null || true; systemctl start --no-block "plan@$name"; echo "$name" ;; # * lab run <plan: carry it out. The same plan carries on where it was
resume) for f in "$root"/plans/*.on; do [ ! -e "$f" ] || systemctl start --no-block "plan@$(basename "$f" .on)"; done ;; # when the machine starts: plans that were being carried out carry on
cancel) plan "$1"; rm -f "$root/plans/$1.on"; systemctl stop "plan@$1" # * stop a plan and every computer of it that is on
  "$CORE" status | jq -r --slurpfile p "$root/plans/$1.json" '.[] | select(.active and $p[0].computers[.id]) | .run' | while read -r r; do "$0" stop "$r"; done ;;
status) "$CORE" status ;; # *
plans) for f in "$root"/plans/*.json; do [ -e "$f" ] || continue; n=$(basename "$f" .json) # * each plan, whether it is being carried out, and its computers
  jq -c --arg on "$(systemctl is-active "plan@$n" || true)" '{name, id, on: $on, computers: (.computers | keys)}' "$f"; done ;;
create) "$CORE" create ;; # lab create <definition: prints its run. The same definition is the same computer
start) # prints "on", or "no room" if the machine has none for it now
  valid "$1"; on "$1" || "$0" stop "$1"; said=$("$CORE" start "$1"); [ "$said" != on ] || systemctl start "share@$1"; echo "$said" ;;
ask) # lab ask RUN AGENT N: give an agent its next request, once. Returns at once; the agent keeps going
  valid "$1"; run=$1 agent=$2 n=$3; [[ $n =~ ^[1-9][0-9]?[0-9]?$ && $agent =~ ^[a-z][a-z0-9]{0,15}$ ]] || die "not a request"
  exec 9>"$root/.lock"; flock 9; asked=$("$CORE" ask "$run" "$agent" "$n"); mapfile -t a <<<"$asked"
  c=$root/runs/$run/conversations/$agent; t=$root/runs/$run/trace; install -d -o agents -g agents "$c"/native/{claude,codex,agy,agy-brain}
  touch "$c/$n.jsonl"; chown agents: "$c/$n.jsonl"
  h=/var/lib/agents
  systemd-run --quiet --unit="agent-$run-$agent-$n" --uid=agents --gid=agents --slice=agents.slice --property=RuntimeMaxSec="${a[4]}min" --property=MemoryMax=4G \
    --property=BindsTo="computer@$run.service" --property=After="computer@$run.service" \
    --property=ProtectSystem=strict --property=ProtectHome=yes --property=PrivateTmp=yes --property=NoNewPrivileges=yes --property="RestrictAddressFamilies=AF_UNIX AF_INET AF_NETLINK" --property=ReadWritePaths=$h \
    --property=TemporaryFileSystem="$h/work:uid=$(id -u agents),mode=0700" --property=WorkingDirectory=$h/work \
    --property=TemporaryFileSystem=/srv/lab:ro --property=BindPaths="$c:$c" --property=BindPaths="$t:$t" \
    --property=BindPaths="$c/native/claude:$h/.claude/projects $c/native/codex:$h/.codex/sessions $c/native/agy:$h/.gemini/antigravity-cli/conversations $c/native/agy-brain:$h/.gemini/antigravity-cli/brain" \
    --property=IPAddressDeny="10.0.0.0/8 172.16.0.0/12 192.168.0.0/16 100.64.0.0/10 169.254.0.0/16 fc00::/7 fe80::/10" --property=BindReadOnlyPaths="$RESOLV:/etc/resolv.conf" \
    --property=StandardInput="file:$c/$n-prompt.txt" --property=StandardOutput="append:$c/$n.jsonl" --property=StandardError="append:$t/$agent-$n.err" \
    --setenv=HOME=$h --setenv=PATH=/run/current-system/sw/bin --setenv=CORE="$CORE" --setenv=RUN="$run" --setenv=NAME="$agent" --setenv=N="$n" --setenv=CLI="${a[0]}" --setenv=MODEL="${a[1]}" --setenv=EFFORT="${a[2]}" --setenv=CONTINUE="${a[3]}" --setenv=ABOUT="${a[5]}" \
    --setenv=DISABLE_AUTOUPDATER=1 --setenv=MCP_TOOL_TIMEOUT=3700000 "$AGENT" ;;
stop) valid "$1"; used "$1"; systemctl stop "computer@$1"; systemctl stop "queue@$1.socket" "queue@$1" "trace@$1.socket" "trace@$1" "net@$1"; rm -rf "/run/lab/$1" ;; # * its agents end with it
discard) valid "$1"; "$0" stop "$1"; touch "$root/runs/$1/discarded" ;; # * kept as evidence, no longer this definition's computer
snapshot) valid "$1"; n=1; while [ -e "$root/snapshots/$1-$n" ]; do n=$((n + 1)); done; copy "$1" "$root/snapshots/$1-$n"; echo "$1-$n" ;; # * others can inherit from it by this name
changes) # * each run, when it last changed, and whether it is on
  for d in "$root"/runs/r*; do [ -d "$d" ] || continue
    echo "${d##*/} $(find "$d" -type f -printf '%T@\n' | sort -n | tail -1 | cut -d. -f1) $(on "${d##*/}" && echo on || echo off)"; done ;;
archive) valid "$1"; t=$root/snapshots/.$1; rm -rf "$t"; copy "$1" "$t"; tar -C "$t" --sparse --zstd -cf - .; rm -rf "$t" ;; # *
login) # your part: sign the agents' account in, once per CLI
  case $1 in claude) set -- claude auth login ;; codex) set -- codex login --device-auth ;; agy) set -- agy ;; *) die "claude, codex or agy" ;; esac
  cd /var/lib/agents; exec runuser -u agents -- env -i HOME=/var/lib/agents TERM="${TERM:-xterm}" PATH=/run/current-system/sw/bin "$@" ;;
job-list) # * jobs without a reply. With "wait": as soon as there is one, or after a minute
  cd "$root/jobs"; for _ in $(seq "$([ "${1-}" = wait ] && echo 120 || echo 1)"); do
    found=$(for f in r*/*.request; do [ -e "$f" ] || continue; [ -e "${f%.request}.reply" ] || { f=${f%.request}; echo "${f%/*} ${f#*/}"; }; done)
    if [ -n "$found" ]; then echo "$found"; break; fi; [ "${1-}" != wait ] || sleep 0.5; done ;;
job-get) f=$(job "$1" "$2"); cat "$f.request" ;; # *
job-put) f=$(job "$1" "$2"); [ -e "$f.request" ] || die "no such job"; head -c 70000000 >"$f.new"; sync "$f.new"; chown agents: "$f.new"; mv "$f.new" "$f.reply" ;; # *
machine) # * room left, and anything that failed
  jq -cn --arg load "$(cut -d' ' -f1 /proc/loadavg)" --arg free "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" --arg disk "$(df --output=pcent "$root" | tail -1 | tr -dc 0-9)" \
    --arg failed "$(systemctl list-units --plain --no-legend --state=failed 'computer@*' 'net@*' 'queue@*' 'trace@*' 'share@*' 'plan@*' make.service | awk '{printf "%s ", $1}')" \
    '{load: ($load | tonumber), free_gb: ($free | tonumber), disk_percent: ($disk | tonumber), failed: ($failed | split(" ") | map(select(. != "")))}' ;;
*) die "usage: lab run | cancel PLAN | status | plans | machine | stop RUN | discard RUN | snapshot RUN | changes | archive RUN | login CLI | create | start RUN | ask RUN AGENT N | job-list [wait] | job-get RUN JOB | job-put RUN JOB" ;;
esac
