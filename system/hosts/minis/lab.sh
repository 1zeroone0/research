# lab: everything the Mac may ask of this machine. Runs as root; computers are made and described by lab-core.
root=/srv/lab
die() { echo "lab: $*" >&2; exit 1; }
valid() { [[ $1 =~ ^r[0-9]{4}$ && -d $root/runs/$1 ]] || die "no run $1"; }

job() { valid "$1"; [[ $2 =~ ^[0-9a-f]{16}$ ]] || die "not a job"; echo "$root/jobs/$1/$2"; }

verb=${1:-ps}; shift || true
case $verb in
create) "$CORE" create ;; # lab create <definition: prints its run. The same definition is the same computer
status) "$CORE" status ;;
start) valid "$1"; "$CORE" start "$1" ;;
discard) valid "$1"; "$0" stop "$1"; touch "$root/runs/$1/discarded" ;; # kept as evidence, no longer this definition's computer
snapshot) # frozen while copying, so files and conversations agree
  valid "$1"; n=1; while [ -e "$root/snapshots/$1-$n" ]; do n=$((n + 1)); done; live=0
  if systemctl -q is-active "sandbox@$1"; then live=1; systemctl freeze "sandbox@$1"; trap 'systemctl thaw "sandbox@$1"' EXIT; fi
  mkdir "$root/snapshots/$1-$n"; cp -a --reflink=always "$root/runs/$1"/{manifest.json,trace,conversations} "$root/snapshots/$1-$n/"
  btrfs -q subvolume snapshot -r "$root/runs/$1/files" "$root/snapshots/$1-$n/files"
  if [ $live = 1 ]; then systemctl thaw "sandbox@$1"; trap - EXIT; fi; echo "$1-$n" ;;
stop) valid "$1"; systemctl stop "sandbox@$1.socket" "queue@$1.socket" "queue@$1" "sandbox@$1" "sandbox-net@$1" ;;
ask) # lab ask RUN N: give a computer its next request, once. Returns at once; the agent keeps going
  valid "$1"; run=$1 n=$2; [[ $n =~ ^[1-9][0-9]?[0-9]?$ ]] || die "not a request number"
  exec 9>"$root/.lock"; flock 9; asked=$("$CORE" ask "$run" "$n"); mapfile -t a <<<"$asked"
  c=$root/runs/$run/conversations; install -d -o agents -g agents "$c"/native/{claude,codex,agy,agy-brain}
  touch "$c/$n.jsonl"; chown agents: "$c/$n.jsonl"
  h=/var/lib/agents
  systemd-run --quiet --unit="agent-$run-$n" --uid=agents --gid=agents --slice=agents.slice --property=RuntimeMaxSec="${a[4]}min" --property=MemoryMax=8G \
    --property=ProtectSystem=strict --property=ProtectHome=yes --property=PrivateTmp=yes --property=NoNewPrivileges=yes --property="RestrictAddressFamilies=AF_UNIX AF_INET AF_NETLINK" --property=ReadWritePaths=$h \
    --property=TemporaryFileSystem="$h/work:uid=$(id -u agents),mode=0700" --property=WorkingDirectory=$h/work \
    --property=TemporaryFileSystem=/srv/lab:ro --property=BindPaths="$c:$c" --property=BindPaths="$root/runs/$run/trace:$root/runs/$run/trace" \
    --property=BindPaths="$c/native/claude:$h/.claude/projects $c/native/codex:$h/.codex/sessions $c/native/agy:$h/.gemini/antigravity-cli/conversations $c/native/agy-brain:$h/.gemini/antigravity-cli/brain" \
    --property=IPAddressDeny="10.0.0.0/8 172.16.0.0/12 192.168.0.0/16 100.64.0.0/10 169.254.0.0/16 fc00::/7 fe80::/10" --property=BindReadOnlyPaths="$RESOLV:/etc/resolv.conf" \
    --property=StandardInput="file:$c/$n-prompt.txt" --property=StandardOutput="append:$c/$n.jsonl" --property=StandardError="append:$root/runs/$run/trace/agent-$n.err" \
    --setenv=HOME=$h --setenv=PATH=/run/current-system/sw/bin --setenv=CORE="$CORE" --setenv=RUN="$run" --setenv=N="$n" --setenv=CLI="${a[0]}" --setenv=MODEL="${a[1]}" --setenv=EFFORT="${a[2]}" --setenv=CONTINUE="${a[3]}" --setenv=LIMITS="${a[5]}" \
    --setenv=DISABLE_AUTOUPDATER=1 --setenv=MCP_TOOL_TIMEOUT=3700000 "$AGENT"
  echo "$run-$n" ;;
login) # your part: sign the agents' account in, once per CLI
  case $1 in claude) set -- claude auth login ;; codex) set -- codex login --device-auth ;; agy) set -- agy ;; *) die "claude, codex or agy" ;; esac
  cd /var/lib/agents; exec runuser -u agents -- env -i HOME=/var/lib/agents TERM="${TERM:-xterm}" PATH=/run/current-system/sw/bin "$@" ;;
changes) # each run and when it last changed, for the Mac's backup
  for d in "$root"/runs/r*; do [ -d "$d" ] || continue
    echo "${d##*/} $(find "$d/trace" "$d/conversations" "$d/manifest.json" "$d/files/work" -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)"; done ;;
archive) valid "$1"; s=$("$0" snapshot "$1"); tar -C "$root/snapshots/$s" --zstd -cf - . ;;
job-list) cd "$root/jobs"; for f in r*/*.request; do [ -e "$f" ] || continue; [ -e "${f%.request}.reply" ] || { f=${f%.request}; echo "${f%/*} ${f#*/}"; }; done ;;
job-get) f=$(job "$1" "$2"); cat "$f.request" ;;
job-put) f=$(job "$1" "$2"); [ -e "$f.request" ] || die "no such job"; head -c 70000000 >"$f.new"; sync "$f.new"; chown agents: "$f.new"; mv "$f.new" "$f.reply" ;;
ps)
  "$CORE" status | jq -r '.[] | [.run, .active, (.requests | map(tostring) | join(","))] | @tsv' | sort | {
    printf '%-6s %-8s %-7s %-7s %-9s %s\n' RUN STATE AGENT PARENT COMMANDS REQUESTS
    while IFS=$'\t' read -r id on asked; do d=$root/runs/$id
      printf '%-6s %-8s %-7s %-7s %-9s %s\n' "$id" "$([ "$on" = true ] && echo running || echo stopped)" "$(jq -r .definition.agent "$d/manifest.json")" \
        "$(jq -r '.parent // "-"' "$d/manifest.json")" "$(grep -c '"event":"invoke"' "$d/trace/execute.jsonl" 2>/dev/null || true)" "${asked:--}/$(jq '.definition.requests | length' "$d/manifest.json")"; done; }
  echo; echo "Needs you:"
  { systemctl list-units --plain --no-legend --state=failed 'agent-*' 'sandbox@*' 'sandbox-net@*' 'queue@*' 'trace*' | awk '{print "  failed: " $1}'
    for f in "$root"/runs/r*/trace/execute.jsonl; do [ -e "$f" ] || continue; u=$(grep -c '"event":"unknown"' "$f" || true)
      if [ "$u" -gt 0 ]; then echo "  outcome unknown: $u in $(basename "$(dirname "$(dirname "$f")")")"; fi; done
    find "$root/jobs" -name '*.request' -mmin +45 | while read -r f; do if [ ! -e "${f%.request}.reply" ]; then echo "  Inkling job waiting over 45 minutes: $f"; fi; done
    df --output=pcent "$root" | awk 'NR == 2 && $1 + 0 > 85 {print "  disk is " $1 " full"}'; } | awk '{print} END {if (NR == 0) print "  nothing"}'
  echo "Inkling jobs waiting: $("$0" job-list | wc -l)" ;;
*) die "usage: lab create | status | ps | start RUN | ask RUN N | stop RUN | discard RUN | snapshot RUN | archive RUN | changes | login CLI | job-list | job-get RUN JOB | job-put RUN JOB" ;;
esac
