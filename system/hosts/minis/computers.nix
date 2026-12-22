# Every computer is a virtual machine: KVM traps, Cloud Hypervisor provides its devices, lab-core allocates.
# It has four ways out, all through this host: commands, Inkling jobs, its trace, and the internet through the rules below.
{ pkgs, lib, ... }:
let
  core = pkgs.rustPlatform.buildRustPackage {
    pname = "lab-core"; version = "0.1.0"; src = lib.fileset.toSource { root = ../..; fileset = lib.fileset.unions [ ../../Cargo.toml ../../Cargo.lock ../../src ]; }; cargoLock.lockFile = ../../Cargo.lock;
  };
  guest = import ./guest.nix { inherit pkgs lib core; };
  resolv = pkgs.writeText "resolv.conf" "nameserver 1.1.1.1\nnameserver 9.9.9.9\noptions no-aaaa\n";

  # Its own network link: one pair of IPv4 addresses, no IPv6, no route except through the host's rules.
  net = pkgs.writeShellApplication {
    name = "computer-net"; runtimeInputs = with pkgs; [ iproute2 procps ];
    text = ''
      verb=$1 n=$((10#''${2#r})); tap=lab$n
      if [ "$verb" = up ]; then
        ip tuntap add "$tap" mode tap user computers; sysctl -qw "net.ipv6.conf.$tap.disable_ipv6=1" "net.ipv4.conf.$tap.rp_filter=1"
        ip addr add "10.231.$((n / 64)).$((n % 64 * 4 + 1))/30" dev "$tap"; ip link set "$tap" up
      else ip link del "$tap" 2>/dev/null || true; fi
    '';
  };
  # The program that provides a machine's devices is the one an attacker would reach first, so it is given only those.
  machine = paths: {
    User = "computers"; Group = "computers"; Slice = "lab.slice"; UMask = "0000"; MemorySwapMax = 0; NoNewPrivileges = true; CapabilityBoundingSet = "";
    ProtectSystem = "strict"; ProtectHome = true; PrivateTmp = true; PrivatePIDs = true; ProtectKernelTunables = true; ProtectControlGroups = true; RestrictNamespaces = true;
    DevicePolicy = "closed"; DeviceAllow = [ "/dev/kvm rw" "/dev/net/tun rw" ]; RestrictAddressFamilies = "AF_UNIX AF_INET"; IPAddressDeny = "any";
    TemporaryFileSystem = "/srv/lab:ro /run/lab:ro"; BindPaths = paths;
  };
  hypervisor = line: disks: "${pkgs.cloud-hypervisor}/bin/cloud-hypervisor --kernel ${guest.kernel} --initramfs ${guest.initrd} --cmdline \"console=ttyS0 quiet panic=-1 ipv6.disable=1 ${line}\" "
    + "--console off --disk path=${guest.programs},readonly=on,image_type=raw ${lib.concatMapStringsSep " " (d: "path=${d},image_type=raw") disks}";
  agent = pkgs.writeShellApplication { name = "lab-agent"; runtimeInputs = [ pkgs.jq ]; text = builtins.readFile ./agent.sh; };
  lab = pkgs.writeShellApplication {
    name = "lab"; runtimeInputs = with pkgs; [ coreutils util-linux systemd findutils gnugrep gawk jq gnutar zstd ];
    text = "export CORE=${core}/bin/lab-core AGENT=${lib.getExe agent} RESOLV=${resolv}\n" + builtins.readFile ./lab.sh;
  };
in {
  users.users.agents = { isSystemUser = true; group = "agents"; home = "/var/lib/agents"; createHome = true; };
  users.groups.agents = { };
  users.users.computers = { isSystemUser = true; group = "computers"; };
  users.groups.computers = { };
  systemd.tmpfiles.rules = [ "d /srv/lab/runs 0755 root root" "d /srv/lab/snapshots 0755 root root" "d /srv/lab/jobs 0755 root root" "d /srv/lab/plans 0755 root root" "d /run/lab 0755 root root" ]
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

  systemd.services."net@" = {
    serviceConfig = { Type = "oneshot"; RemainAfterExit = true; ExecStart = "${lib.getExe net} up %i"; ExecStop = "${lib.getExe net} down %i"; };
  };
  systemd.services."net@".restartIfChanged = false;   # nor any below: updating this machine leaves computers that are on alone
  # Where a computer's own calls arrive. It can reach these two and nothing else on this host.
  systemd.sockets."queue@".unitConfig.X-RestartIfChanged = false; systemd.sockets."trace@".unitConfig.X-RestartIfChanged = false;
  systemd.sockets."queue@".socketConfig = { ListenStream = "/run/lab/%i/vsock_2"; SocketMode = "0666"; RemoveOnStop = true; };
  systemd.sockets."trace@".socketConfig = { ListenStream = "/run/lab/%i/vsock_3"; SocketMode = "0666"; RemoveOnStop = true; };
  systemd.services."queue@".restartIfChanged = false; systemd.services."trace@".restartIfChanged = false;
  systemd.services."queue@".serviceConfig = {
    User = "agents"; ExecStart = "${core}/bin/lab-core queue /srv/lab/jobs/%i"; MemoryMax = "2G";
    ProtectSystem = "strict"; ProtectHome = true; ReadWritePaths = "/srv/lab/jobs/%i"; PrivateNetwork = true; NoNewPrivileges = true;
  };
  systemd.services."trace@".serviceConfig = {
    User = "agents"; ExecStart = "${core}/bin/lab-core receive /srv/lab/runs/%i/trace/kernel.txt"; MemoryMax = "256M";
    ProtectSystem = "strict"; ProtectHome = true; ReadWritePaths = "/srv/lab/runs/%i/trace"; PrivateNetwork = true; NoNewPrivileges = true;
  };
  # Sends the agents' conversations in, where they can only be read.
  systemd.services."share@" = {
    restartIfChanged = false;
    bindsTo = [ "computer@%i.service" ]; after = [ "computer@%i.service" ];
    serviceConfig = {
      Type = "notify"; User = "agents"; ExecStart = "${core}/bin/lab-core share /run/lab/%i/vsock /srv/lab/runs/%i/conversations"; Restart = "on-failure"; RestartSec = 1; MemoryMax = "256M";
      ProtectSystem = "strict"; ProtectHome = true; PrivateNetwork = true; NoNewPrivileges = true;
    };
  };
  # Carries out one plan. It keeps nothing, so it can be stopped and started again at any point.
  systemd.services."plan@" = {
    path = [ pkgs.systemd ];
    serviceConfig = { ExecStart = "${core}/bin/lab-core run /srv/lab/plans/%i.json"; Restart = "on-failure"; RestartSec = 10; };
  };
  systemd.services.resume = { wantedBy = [ "multi-user.target" ]; serviceConfig = { Type = "oneshot"; ExecStart = "${lib.getExe lab} resume"; }; };
  systemd.services."computer@" = rec {
    restartIfChanged = false;
    requires = [ "net@%i.service" "queue@%i.socket" "trace@%i.socket" ]; after = requires; bindsTo = [ "net@%i.service" ];
    serviceConfig = machine [ "/srv/lab/runs/%i/work.img" "/srv/lab/runs/%i/scratch.img" "/run/lab/%i" ] // {
      EnvironmentFile = "/run/lab/%i/machine";   # processors, memory and addresses, from the definition
      ExecStart = hypervisor "job=run address=\${ADDRESS} gateway=\${GATEWAY}" [ "/srv/lab/runs/%i/work.img" "/srv/lab/runs/%i/scratch.img" ]
        + " --cpus boot=\${PROCESSORS} --memory size=\${MEMORY}G --net tap=\${TAP},mac=02:00:00:00:00:02 --vsock cid=3,socket=/run/lab/%i/vsock --serial file=/run/lab/%i/console";
      ExecStop = "-${core}/bin/lab-core halt /run/lab/%i/vsock"; TimeoutStopSec = 15;
    };
  };
  # Puts files on a new computer's disk. A disk an agent wrote is only ever opened in a machine like this, never by the host.
  systemd.services.make.serviceConfig = machine (map (f: "/srv/lab/building/${f}") [ "work.img" "given.tar" "parent.img" "console" ]) // {
    Type = "oneshot"; TimeoutStartSec = 900; MemoryMax = "3G"; EnvironmentFile = "/srv/lab/building/machine";
    ExecStart = hypervisor "job=make folder=\${FOLDER}" [ "/srv/lab/building/work.img" "/srv/lab/building/given.tar" "/srv/lab/building/parent.img" ]
      + " --cpus boot=2 --memory size=2G --serial file=/srv/lab/building/console";
  };
  systemd.slices.agents.sliceConfig = { MemoryMax = "12G"; };
  systemd.slices.lab.sliceConfig = { MemoryMax = "40G"; CPUWeight = 50; };
  environment.systemPackages = [ lab core ];
  # What the Mac may do here without a password: carry out a checked plan, look, stop, copy, and answer Inkling jobs.
  # Signing in, or making and asking a computer outside a plan, takes yours.
  security.sudo.extraRules = [{ users = [ "engineer" ]; commands = map (verb: { command = "/run/current-system/sw/bin/lab ${verb}"; options = [ "NOPASSWD" ]; })
    [ "run" "cancel *" "status" "plans" "machine" "stop *" "discard *" "snapshot *" "changes" "archive *" "job-list" "job-list wait" "job-get *" "job-put *" ]; }];
}
