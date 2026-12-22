# One sandbox per run: a container whose root is the run's own files.
# Commands inside run directly on the kernel but hold no authority over the host.
{ pkgs, lib, ... }:
let
  # All that is left is changing user and killing what it started. Commands run as another user and get none.
  dropped = map (c: "CAP_" + c) (lib.splitString " " ("AUDIT_CONTROL AUDIT_WRITE CHOWN DAC_OVERRIDE DAC_READ_SEARCH FOWNER FSETID IPC_OWNER LEASE "
    + "LINUX_IMMUTABLE MKNOD NET_ADMIN NET_BIND_SERVICE NET_BROADCAST NET_RAW SETFCAP SETPCAP SYS_ADMIN SYS_BOOT SYS_CHROOT SYS_NICE SYS_PTRACE SYS_RESOURCE SYS_TTY_CONFIG"));
  core = pkgs.rustPlatform.buildRustPackage {
    pname = "lab-core"; version = "0.1.0"; src = lib.fileset.toSource { root = ../..; fileset = lib.fileset.unions [ ../../Cargo.toml ../../Cargo.lock ../../src ]; }; cargoLock.lockFile = ../../Cargo.lock;
  };
  model = pkgs.writeShellScriptBin "model" "exec ${core}/bin/lab-core model \"$@\"";
  tools = pkgs.buildEnv {
    name = "sandbox-tools";
    paths = [ model ] ++ (with pkgs; [
      bashInteractive coreutils findutils gnugrep gnused gawk gnutar gzip xz zstd diffutils patch
      procps util-linux iproute2 iputils which file less tree ripgrep fd jq git curl cacert
      (python3.withPackages (p: [ p.numpy p.scipy p.matplotlib ])) uv nodejs
      cargo rustc rustfmt clippy gcc gnumake pkg-config getent
    ]);
    ignoreCollisions = true;
  };
  resolv = pkgs.writeText "resolv.conf" "nameserver 1.1.1.1\nnameserver 9.9.9.9\noptions no-aaaa\n";

  # Its own network: one pair of IPv4 addresses, no IPv6, no route except through the host's rules.
  net = pkgs.writeShellApplication {
    name = "sandbox-net";
    runtimeInputs = with pkgs; [ iproute2 procps ];
    text = ''
      verb=$1 id=$2 n=$((10#''${2#r}))
      host=lab$n a=10.231.$((n / 64)).$((n % 64 * 4 + 1)) b=10.231.$((n / 64)).$((n % 64 * 4 + 2))
      if [ "$verb" = up ]; then
        ip netns add "$id"
        ip netns exec "$id" sysctl -qw net.ipv6.conf.all.disable_ipv6=1 net.ipv6.conf.default.disable_ipv6=1
        ip link add "$host" type veth peer name eth0 netns "$id"
        sysctl -qw "net.ipv6.conf.$host.disable_ipv6=1"
        ip addr add "$a/30" dev "$host"; ip link set "$host" up
        ip -n "$id" addr add "$b/30" dev eth0; ip -n "$id" link set lo up; ip -n "$id" link set eth0 up
        ip -n "$id" route add default via "$a"
      else
        ip link del "$host" 2>/dev/null || true; ip netns del "$id" 2>/dev/null || true
      fi
    '';
  };
  trace = pkgs.writeShellApplication {
    name = "sandbox-trace"; runtimeInputs = with pkgs; [ bpftrace coreutils findutils ];
    text = ''
      export TRACE=${./trace.bt}
      ${builtins.readFile ./trace.sh}
    '';
  };
  agent = pkgs.writeShellApplication { name = "lab-agent"; text = builtins.readFile ./agent.sh; };
  lab = pkgs.writeShellApplication {
    name = "lab"; runtimeInputs = with pkgs; [ btrfs-progs coreutils util-linux systemd findutils gnugrep gawk gnused gnutar zstd ];
    text = "export CORE=${core}/bin/lab-core AGENT=${lib.getExe agent} RESOLV=${resolv}\n" + builtins.readFile ./lab.sh;
  };
in {
  users.users.agents = { isSystemUser = true; group = "agents"; home = "/var/lib/agents"; createHome = true; };
  users.groups.agents = { };
  systemd.tmpfiles.rules = [ "d /srv/lab/runs 0755 root root" "d /srv/lab/snapshots 0755 root root" "d /srv/lab/jobs 0755 root root" "d /run/lab 0750 root agents" ]
    ++ map (d: "d /var/lib/agents/${d} 0700 agents agents") [ "" ".claude" ".claude/projects" ".codex" ".codex/sessions" ".gemini" ".gemini/antigravity-cli" ".gemini/antigravity-cli/conversations" ".gemini/antigravity-cli/brain" "work" ];
  networking.nftables.enable = true;
  boot.kernel.sysctl."net.ipv4.ip_forward" = 1;
  networking.nftables.tables.lab = {
    family = "inet";
    content = ''
      set private { type ipv4_addr; flags interval; elements = {
        0.0.0.0/8, 10.0.0.0/8, 100.64.0.0/10, 127.0.0.0/8, 169.254.0.0/16, 172.16.0.0/12,
        192.0.0.0/24, 192.168.0.0/16, 198.18.0.0/15, 224.0.0.0/3 }
      }
      counter blocked {
      }
      chain input { type filter hook input priority -10; policy accept;
        iifname "lab*" counter name blocked log prefix "lab-blocked " drop
      }
      chain forward { type filter hook forward priority -10; policy accept;
        iifname "lab*" meta nfproto ipv6 counter name blocked drop
        iifname "lab*" ip daddr @private counter name blocked log prefix "lab-blocked " drop
        iifname "lab*" oifname "lab*" drop
        oifname "lab*" ct state established,related accept
        oifname "lab*" drop
      }
      chain nat { type nat hook postrouting priority 100;
        ip saddr 10.231.0.0/16 oifname != "lab*" masquerade
      }
    '';
  };

  systemd.services."sandbox-net@" = {
    serviceConfig = { Type = "oneshot"; RemainAfterExit = true;
      ExecStart = "${lib.getExe net} up %i"; ExecStop = "${lib.getExe net} down %i"; };
  };
  # The host makes both sockets. The sandbox is handed one listening end and can't choose what the host opens.
  systemd.sockets."sandbox@" = {
    socketConfig = { ListenStream = "/run/lab/%i.exec"; SocketMode = "0660"; SocketGroup = "agents"; RemoveOnStop = true; };
  };
  systemd.sockets."queue@" = {
    socketConfig = { ListenStream = "/run/lab/%i.model"; SocketMode = "0666"; RemoveOnStop = true; };
  };
  systemd.services."queue@" = {
    serviceConfig = {
      User = "agents"; ExecStart = "${core}/bin/lab-core queue /srv/lab/jobs/%i"; MemoryMax = "2G";
      ProtectSystem = "strict"; ProtectHome = true; ReadWritePaths = "/srv/lab/jobs/%i"; PrivateNetwork = true; NoNewPrivileges = true;
    };
  };
  systemd.services."sandbox@" = {
    requires = [ "sandbox-net@%i.service" "sandbox@%i.socket" "queue@%i.socket" ];
    after = [ "sandbox-net@%i.service" "sandbox@%i.socket" "queue@%i.socket" ];
    bindsTo = [ "sandbox-net@%i.service" ]; wants = [ "trace@%i.service" ];
    environment.SYSTEMD_NSPAWN_TMPFS_TMP = "0";   # /tmp is part of the run
    serviceConfig = {
      Slice = "lab.slice"; Delegate = true; KillMode = "mixed"; TimeoutStopSec = 10;
      MemoryMax = "16G"; MemorySwapMax = 0; TasksMax = 4096; CPUQuota = "1200%"; RuntimeMaxSec = "24h"; OOMPolicy = "continue";
      ExecStart = lib.concatStringsSep " " [
        "${pkgs.systemd}/bin/systemd-nspawn --quiet --keep-unit --register=no --as-pid2 --machine=%i --hostname=sandbox"
        "--directory=/srv/lab/runs/%i/files --private-users=pick --private-users-ownership=map"
        "--network-namespace-path=/run/netns/%i --resolv-conf=off --timezone=off --link-journal=no"
        "--no-new-privileges=yes --drop-capability=${lib.concatStringsSep "," dropped}"
        "--bind-ro=/nix/store --bind-ro=${tools}:/usr/local --bind-ro=${resolv}:/etc/resolv.conf"
        "--bind-ro=/srv/lab/runs/%i/conversations:/conversations --bind=/run/lab/%i.model:/run/model.sock"
        "--setenv=PATH=/work/.local/bin:/usr/local/bin --setenv=HOME=/work --setenv=SSL_CERT_FILE=/usr/local/etc/ssl/certs/ca-bundle.crt"
        "--chdir=/work ${core}/bin/lab-core guest"
      ];
    };
  };
  systemd.services."trace@" = {
    bindsTo = [ "sandbox@%i.service" ]; after = [ "sandbox@%i.service" ];
    serviceConfig = { ExecStart = "${lib.getExe trace} %i"; Restart = "on-failure"; RestartSec = 1; };
  };
  systemd.slices.agents.sliceConfig = { MemoryMax = "12G"; };
  systemd.slices.lab.sliceConfig = { MemoryMax = "48G"; CPUWeight = 50; };
  environment.systemPackages = [ lab core ];
  # The Mac drives this machine through this one command. Its arguments are checked; it runs nothing it is given.
  security.sudo.extraRules = [{ users = [ "engineer" ]; commands = [{ command = "/run/current-system/sw/bin/lab"; options = [ "NOPASSWD" ]; }]; }];
}
