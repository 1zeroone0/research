# Follow one sandbox's cgroup until it stops.
log=/srv/lab/runs/$1/trace/kernel.txt
for _ in $(seq 100); do
  group=$(find /sys/fs/cgroup/lab.slice -type d -path "*/sandbox@$1.service/payload" 2>/dev/null | head -1)
  if [ -n "$group" ]; then
    id=$(stat -c %i "$group"); echo "$(date -u +%FT%TZ) tracing cgroup $id" >>"$log"
    exec bpftrace "$TRACE" "$id" >>"$log" 2>&1
  fi
  sleep 0.1
done
exit 1
