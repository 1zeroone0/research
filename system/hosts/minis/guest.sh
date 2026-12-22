# The first program in every computer. The host's boot line says which of two jobs it has:
#   make   put the inherited files and the given ones on a new disk, then switch off
#   run    use that disk as /work, then hand over to lab-core, which starts the trace and takes commands
off() { sync; echo o >/proc/sysrq-trigger; sleep 60; }
trap off EXIT # whatever goes wrong, it switches off
mkdir -p /etc /bin /usr/bin /run /tmp /var/tmp /work /conversations /scratch /dev/shm /dev/pts
ln -s /proc/self/fd /dev/fd; for n in 0:stdin 1:stdout 2:stderr; do ln -s "/proc/self/fd/${n%:*}" "/dev/${n#*:}"; done
mount -t tmpfs -o mode=1777 shm /dev/shm; mount -t devpts pts /dev/pts; mount -t tmpfs -o mode=755 run /run
ln -s "$TOOLS" /usr/local; for f in bin/sh:bash usr/bin/env:env usr/bin/getent:getent; do ln -s "/usr/local/bin/${f#*:}" "/${f%:*}"; done
printf 'root:x:0:0::/:/bin/sh\nwork:x:4000:4000::/work:/usr/local/bin/bash\n' >/etc/passwd; printf 'root:x:0:\nwork:x:4000:\n' >/etc/group
printf 'nameserver 1.1.1.1\nnameserver 9.9.9.9\noptions no-aaaa\n' >/etc/resolv.conf; echo '127.0.0.1 localhost computer' >/etc/hosts
echo computer >/proc/sys/kernel/hostname; echo 1 >/proc/sys/kernel/dmesg_restrict

# Every disk starts as the same empty filesystem. A copied one would carry its parent's ID and traces of what was deleted.
empty() { mkfs.ext4 -q -m 0 -U 00000000-0000-0000-0000-000000000002 -E lazy_itable_init=1,hash_seed=00000000-0000-0000-0000-000000000003 "$1"; }

# job, folder, address and gateway come from the boot line
if [ "$job" = make ]; then
  empty /dev/vdb; mount /dev/vdb /work; rmdir /work/lost+found
  if [ -n "${folder-}" ]; then mkdir /parent; mount /dev/vdd /parent; tar --format=posix --sort=name -C /parent -cf - "$folder" | tar -C /work -xpf -; umount /parent; fi
  tar --keep-old-files --no-same-owner -C /work -xf /dev/vdc
  chown -Rh 4000:4000 /work; umount /work; echo MADE >/dev/ttyS0; exit
fi

echo -1000 >/proc/self/oom_score_adj # the machine's own programs are never the ones to go when memory runs out
mount /dev/vdb /work
blkid /dev/vdc >/dev/null || empty /dev/vdc
mount /dev/vdc /scratch; for d in tmp var/tmp; do mkdir -p "/scratch/$d"; chmod 1777 "/scratch/$d"; mount --bind "/scratch/$d" "/$d"; done
rm -rf /scratch/conversations; mkdir /scratch/conversations; mount --bind /scratch/conversations /conversations # sent again from the start
ip link set lo up; ip addr add "$address/30" dev eth0; ip link set eth0 up; ip route add default via "$gateway"
mount -t tracefs tracefs /sys/kernel/tracing; mount -t debugfs debugfs /sys/kernel/debug
trap - EXIT; exec tini -s -- /usr/local/bin/bash -c '"$0" guest "$1"; sync; echo o >/proc/sysrq-trigger; sleep 60' "$CORE" "$TRACE"
