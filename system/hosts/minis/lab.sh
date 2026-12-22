# lab: runs as processes. new, fork, start, stop, snapshot, ps. Runs as root.
root=/srv/lab
die() { echo "lab: $*" >&2; exit 1; }
valid() { [[ $1 =~ ^r[0-9]{4}$ && -d $root/runs/$1 ]] || die "no run $1"; }

next_id() { # permanent and never reused, even if a run is deleted
  exec 9>"$root/.lock"; flock 9
  local n; n=$(cat "$root/next" 2>/dev/null || echo 1); [ "$n" -le 9999 ] || die "out of run numbers"
  echo $((n + 1)) >"$root/next.tmp"; sync "$root/next.tmp"; mv "$root/next.tmp" "$root/next"
  exec 9>&-; printf 'r%04d' "$n"
}
label() { # what this run started from: enough to build the same start again
  printf 'run=%s\nparent=%s\ninherits=%s\ncreated=%s\nsystem=%s\n' "$1" "$2" "$3" "$(date -u +%FT%TZ)" "$(readlink -f /run/current-system)" >"$root/runs/$1/manifest"
}
field() { sed -n "s/^$2=//p" "$root/runs/$1/manifest"; }
job() { valid "$1"; [[ $2 =~ ^[0-9a-f]{16}$ ]] || die "not a job"; echo "$root/jobs/$1/$2"; }

verb=${1:-ps}; shift || true
case $verb in
new) # lab new: an empty run
  id=$(next_id); run=$root/runs/$id; btrfs -q subvolume create "$run"
  f=$run/files; mkdir -p "$f"/{etc,bin,usr/bin,usr/local,lib64,nix/store,proc,sys,dev,run,conversations,work,var} "$run"/{conversations,trace}
  install -d -m 1777 "$f/tmp" "$f/var/tmp"; ln -s /usr/local/bin/bash "$f/bin/sh"; ln -s /usr/local/bin/env "$f/usr/bin/env"; ln -s /usr/local/bin/getent "$f/usr/bin/getent"
  echo 'root:x:0:0::/:/bin/sh
work:x:4000:4000::/work:/usr/local/bin/bash' >"$f/etc/passwd"; echo 'root:x:0:
work:x:4000:' >"$f/etc/group"; touch "$f/etc/resolv.conf"
  chown 4000:4000 "$f/work"; chown agents:agents "$run"/{conversations,trace}; label "$id" none nothing; echo "$id" ;;
fork) # lab fork RUN|SNAPSHOT [files]: a writable snapshot. "files" leaves the conversations behind
  from=$1; what=${2:-files+conversations}; [[ $what = files || $what = files+conversations ]] || die "inherit files, or files+conversations"
  if [[ $from =~ ^r[0-9]{4}$ ]]; then from=$("$0" snapshot "$from"); fi
  [[ $from =~ ^r[0-9]{4}-[0-9]+$ && -d $root/snapshots/$from ]] || die "no snapshot $from"
  id=$(next_id); btrfs -q subvolume snapshot "$root/snapshots/$from" "$root/runs/$id"
  find "$root/runs/$id/trace" -mindepth 1 -delete # the parent's evidence stays with the parent
  if [ "$what" = files ]; then find "$root/runs/$id/conversations" -mindepth 1 -delete; fi
  label "$id" "$from" "$what"; echo "$id" ;;
snapshot) # frozen while copying, so files and conversations agree
  valid "$1"; n=1; while [ -e "$root/snapshots/$1-$n" ]; do n=$((n + 1)); done; live=0
  if systemctl -q is-active "sandbox@$1"; then live=1; systemctl freeze "sandbox@$1"; trap 'systemctl thaw "sandbox@$1"' EXIT; fi
  sync -f "$root/runs/$1"; btrfs -q subvolume snapshot -r "$root/runs/$1" "$root/snapshots/$1-$n"
  if [ $live = 1 ]; then systemctl thaw "sandbox@$1"; trap - EXIT; fi; echo "$1-$n" ;;
load) # lab load RUN <files.tar: unpack into the run's /work, with the sandbox user's rights only
  valid "$1"; cd "$root/runs/$1/files/work"; setpriv --reuid=4000 --regid=4000 --clear-groups tar --no-same-owner --warning=no-unknown-keyword -xf - ;;
start) valid "$1"; install -d -m 0750 -o agents -g agents "$root/jobs/$1"; systemctl start "sandbox@$1" ;;
stop) valid "$1"; systemctl stop "sandbox@$1.socket" "queue@$1.socket" "queue@$1" "sandbox@$1" "sandbox-net@$1" ;;
ask) # lab ask RUN claude|codex|agy [model=M] [effort=E] [resume=ID] <prompt. Returns at once; the agent keeps going
  valid "$1"; run=$1 cli=$2; [[ $cli =~ ^(claude|codex|agy)$ ]] || die "no CLI $cli"; shift 2
  model='' effort='' resume=''
  for a in "$@"; do [[ $a =~ ^(model|effort|resume)=([A-Za-z0-9._-]+)$ ]] || die "not understood: $a"; printf -v "${BASH_REMATCH[1]}" %s "${BASH_REMATCH[2]}"; done
  systemctl -q is-active "sandbox@$run" || "$0" start "$run"
  c=$root/runs/$run/conversations; n=1; while [ -e "$c/$n-$cli.jsonl" ] || compgen -G "$c/$n-*" >/dev/null; do n=$((n + 1)); done
  install -d -o agents -g agents "$c"/native/{claude,codex,agy,agy-brain}
  head -c 100000 >"$c/$n-prompt.txt"; touch "$c/$n-$cli.jsonl"; chown agents: "$c/$n-"*
  echo "$(date -u +%FT%TZ) $n $cli model=${model:-default} effort=${effort:-default} resume=${resume:-none}" >>"$root/runs/$run/trace/agents.txt"
  h=/var/lib/agents
  systemd-run --quiet --unit="agent-$run-$n" --uid=agents --gid=agents --slice=agents.slice --property=RuntimeMaxSec=12h --property=MemoryMax=8G \
    --property=ProtectSystem=strict --property=ProtectHome=yes --property=PrivateTmp=yes --property=NoNewPrivileges=yes --property="RestrictAddressFamilies=AF_UNIX AF_INET AF_NETLINK" --property=ReadWritePaths=$h \
    --property=TemporaryFileSystem="$h/work:uid=$(id -u agents),mode=0700" --property=WorkingDirectory=$h/work \
    --property=TemporaryFileSystem=/srv/lab:ro --property=BindPaths="$c:$c" --property=BindPaths="$root/runs/$run/trace:$root/runs/$run/trace" \
    --property=BindPaths="$c/native/claude:$h/.claude/projects $c/native/codex:$h/.codex/sessions $c/native/agy:$h/.gemini/antigravity-cli/conversations $c/native/agy-brain:$h/.gemini/antigravity-cli/brain" \
    --property=IPAddressDeny="10.0.0.0/8 172.16.0.0/12 192.168.0.0/16 100.64.0.0/10 169.254.0.0/16 fc00::/7 fe80::/10" --property=BindReadOnlyPaths="$RESOLV:/etc/resolv.conf" \
    --property=StandardInput="file:$c/$n-prompt.txt" --property=StandardOutput="append:$c/$n-$cli.jsonl" --property=StandardError="append:$root/runs/$run/trace/agent-$n.err" \
    --setenv=HOME=$h --setenv=PATH=/run/current-system/sw/bin --setenv=CORE="$CORE" --setenv=RUN="$run" --setenv=CLI="$cli" --setenv=MODEL="$model" --setenv=EFFORT="$effort" --setenv=RESUME="$resume" \
    --setenv=DISABLE_AUTOUPDATER=1 --setenv=MCP_TOOL_TIMEOUT=3700000 "$AGENT"
  echo "$run-$n" ;;
login) # your part: sign the agents' account in, once per CLI
  case $1 in claude) set -- claude auth login ;; codex) set -- codex login --device-auth ;; agy) set -- agy ;; *) die "claude, codex or agy" ;; esac
  cd /var/lib/agents; exec runuser -u agents -- env -i HOME=/var/lib/agents TERM="${TERM:-xterm}" PATH=/run/current-system/sw/bin "$@" ;;
changes) # each run and when it last changed, for the Mac's backup
  for d in "$root"/runs/r*; do [ -d "$d" ] || continue
    echo "${d##*/} $(find "$d/trace" "$d/conversations" "$d/manifest" "$d/files/work" -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)"; done ;;
archive) valid "$1"; s=$("$0" snapshot "$1"); tar -C "$root/snapshots/$s" --zstd -cf - . ;;
job-list) cd "$root/jobs"; for f in r*/*.request; do [ -e "$f" ] || continue; [ -e "${f%.request}.reply" ] || { f=${f%.request}; echo "${f%/*} ${f#*/}"; }; done ;;
job-get) f=$(job "$1" "$2"); cat "$f.request" ;;
job-put) f=$(job "$1" "$2"); [ -e "$f.request" ] || die "no such job"; head -c 70000000 >"$f.new"; sync "$f.new"; chown agents: "$f.new"; mv "$f.new" "$f.reply" ;;
ps)
  printf '%-6s %-9s %-7s %-9s %-7s %-10s %s\n' RUN STATE AGENTS COMMANDS MEMORY PARENT INHERITS
  for d in "$root"/runs/r*; do [ -d "$d" ] || continue; id=${d##*/}
    m=$(systemctl show -P MemoryCurrent "sandbox@$id"); [[ $m =~ ^[0-9]+$ ]] && m=$((m >> 20))M || m=-
    printf '%-6s %-9s %-7s %-9s %-7s %-10s %s\n' "$id" "$(systemctl is-active "sandbox@$id" || true)" \
      "$(systemctl list-units --plain --no-legend --state=active "agent-$id-*" | wc -l)" \
      "$(grep -c '"invoke"' "$d/trace/execute.jsonl" 2>/dev/null || true)" "$m" "$(field "$id" parent)" "$(field "$id" inherits)"; done
  echo; echo "Needs you:"
  { systemctl list-units --plain --no-legend --state=failed 'agent-*' 'sandbox@*' 'sandbox-net@*' 'queue@*' | awk '{print "  failed: " $1}'
    for f in "$root"/runs/r*/trace/execute.jsonl; do [ -e "$f" ] || continue; u=$(grep -c '"event":"unknown"' "$f" || true)
      if [ "$u" -gt 0 ]; then echo "  outcome unknown: $u in $(basename "$(dirname "$(dirname "$f")")")"; fi; done
    find "$root/jobs" -name '*.request' -mmin +45 | while read -r f; do if [ ! -e "${f%.request}.reply" ]; then echo "  Inkling job waiting over 45 minutes: $f"; fi; done
    df --output=pcent "$root" | awk 'NR == 2 && $1 + 0 > 85 {print "  disk is " $1 " full"}'; } | awk '{print} END {if (NR == 0) print "  nothing"}'
  echo "Inkling jobs waiting: $("$0" job-list | wc -l)" ;;
*) die "usage: lab new | load RUN | fork RUN|SNAPSHOT | start RUN | stop RUN | snapshot RUN | ps | job-list | job-get RUN JOB | job-put RUN JOB | ask RUN CLI [model= effort= resume=] | login CLI | changes | archive RUN" ;;
esac
