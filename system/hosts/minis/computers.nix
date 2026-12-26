# Every computer is a virtual machine: KVM traps, Cloud Hypervisor provides its devices, lab-host allocates.
# It has four ways out, all through this host: commands, Inkling jobs, its trace, and the internet through the rules below.
{ pkgs, lib, ... }:
let
  labHostPkg = import ../../build-crate.nix {
    inherit pkgs lib;
    root = ../..;
    pname = "lab-host";
    crateDirs = [ "rules" "primitives" "engine" "host" ];
  };
  guest = import ./guest.nix { inherit pkgs lib; };
  guestResolvConf = pkgs.writeText "resolv.conf" "nameserver 1.1.1.1\nnameserver 9.9.9.9\noptions no-aaaa\n";

  # The program that provides a machine's devices is the one an attacker would reach first, so it is given only those.
  hypervisorServiceConfig = paths: {
    User = "computers"; Group = "computers"; Slice = "lab.slice"; UMask = "0000"; MemorySwapMax = 0; NoNewPrivileges = true; CapabilityBoundingSet = "";
    ProtectSystem = "strict"; ProtectHome = true; PrivateTmp = true; PrivatePIDs = true; ProtectKernelTunables = true; ProtectControlGroups = true; RestrictNamespaces = true;
    DevicePolicy = "closed"; DeviceAllow = [ "/dev/kvm rw" "/dev/net/tun rw" ]; RestrictAddressFamilies = "AF_UNIX AF_INET"; IPAddressDeny = "any";
    TemporaryFileSystem = "/srv/lab:ro /run/lab:ro"; BindPaths = paths;
  };
  cloudHypervisorCommand = line: disks:
    "${pkgs.cloud-hypervisor}/bin/cloud-hypervisor --kernel ${guest.kernel} --initramfs ${guest.initrd} --cmdline \"console=ttyS0 quiet panic=-1 ipv6.disable=1 ${line}\" "
    + "--console off --disk path=${guest.guestStoreImage},readonly=on,image_type=raw ${lib.concatMapStringsSep " " (d: "path=${d},image_type=raw") disks}";
  labCliWrapper = pkgs.runCommand "lab" { } "mkdir -p $out/bin; ln -s ${labHostPkg}/bin/lab-host $out/bin/lab";

  hostDaemonBase = {
    User = "agents"; Group = "agents";
    ProtectSystem = "strict"; ProtectHome = true; PrivateTmp = true; PrivatePIDs = true; PrivateNetwork = true;
    NoNewPrivileges = true; CapabilityBoundingSet = ""; RestrictNamespaces = true;
    ProtectKernelTunables = true; ProtectControlGroups = true; DevicePolicy = "closed";
    TemporaryFileSystem = "/srv/lab:ro /run/lab:ro";
  };
in {
  users.users.agents = { isSystemUser = true; group = "agents"; home = "/var/lib/agents"; createHome = true; };
  users.users.agent-claude = { isSystemUser = true; group = "agents"; home = "/var/lib/agent-claude"; createHome = true; };
  users.users.agent-codex = { isSystemUser = true; group = "agents"; home = "/var/lib/agent-codex"; createHome = true; };
  users.users.agent-agy = { isSystemUser = true; group = "agents"; home = "/var/lib/agent-agy"; createHome = true; };
  users.groups.agents = { };
  users.users.computers = { isSystemUser = true; group = "computers"; };
  users.groups.computers = { };
  users.users.boards = { isSystemUser = true; group = "boards"; };
  users.groups.boards = { };

  environment.etc."lab-resolv.conf".source = guestResolvConf;

  systemd.tmpfiles.rules = [
    "d /srv/lab/runs 0755 root root"
    "d /srv/lab/snapshots 0755 root root"
    "d /srv/lab/jobs 0755 root root"
    "d /srv/lab/plans 0755 root root"
    "d /srv/lab/boards 0755 root root"
    "d /run/lab 0755 root root"
  ]
    ++ map (d: "d /var/lib/agents/${d} 0700 agents agents") [ "" "work" ]
    ++ map (d: "d /var/lib/agent-claude/${d} 0700 agent-claude agents") [ "" ".claude" ".claude/projects" "work" ]
    ++ map (d: "d /var/lib/agent-codex/${d} 0700 agent-codex agents") [ "" ".codex" ".codex/sessions" "work" ]
    ++ map (d: "d /var/lib/agent-agy/${d} 0700 agent-agy agents") [ "" ".gemini" ".gemini/antigravity-cli" ".gemini/antigravity-cli/conversations" ".gemini/antigravity-cli/brain" "work" ];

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
    restartIfChanged = false; # nor any below: updating this machine leaves computers that are on alone
    path = [ pkgs.iproute2 pkgs.procps ];
    serviceConfig = {
      Type = "oneshot";
      RemainAfterExit = true;
      ExecStart = "${labHostPkg}/bin/lab-host lab net up %i";
      ExecStop = "${labHostPkg}/bin/lab-host lab net down %i";
    };
  };
  # Where a computer's own calls arrive. SocketMode=0600 owned by computers:computers ensures ONLY
  # Cloud Hypervisor can connect to vsock_2 / vsock_3; host agents cannot forge traces or queue jobs.
  systemd.sockets."queue@".unitConfig.X-RestartIfChanged = false;
  systemd.sockets."trace@".unitConfig.X-RestartIfChanged = false;
  systemd.sockets."queue@".socketConfig = {
    ListenStream = "/run/lab/%i/vsock_2";
    SocketUser = "computers";
    SocketGroup = "computers";
    SocketMode = "0600";
    RemoveOnStop = true;
  };
  systemd.sockets."trace@".socketConfig = {
    ListenStream = "/run/lab/%i/vsock_3";
    SocketUser = "computers";
    SocketGroup = "computers";
    SocketMode = "0600";
    RemoveOnStop = true;
  };
  systemd.services."queue@".restartIfChanged = false;
  systemd.services."trace@".restartIfChanged = false;
  systemd.services."queue@".serviceConfig = hostDaemonBase // {
    ExecStart = "${labHostPkg}/bin/lab-host queue /srv/lab/jobs/%i";
    MemoryMax = "2G";
    BindPaths = [ "/srv/lab/jobs/%i" "/run/lab/%i" ];
  };
  systemd.services."trace@".serviceConfig = hostDaemonBase // {
    ExecStart = "${labHostPkg}/bin/lab-host receive /srv/lab/runs/%i/trace/kernel.txt";
    MemoryMax = "256M";
    BindPaths = [ "/srv/lab/runs/%i/trace" "/run/lab/%i" ];
  };
  # Optional per-computer rsc-board/1 transport (vsock:4). Never required by computer@ so solo VMs keep port(4) closed.
  systemd.sockets."board-port@".unitConfig.X-RestartIfChanged = false;
  systemd.sockets."board-port@".socketConfig = {
    ListenStream = "/run/lab/%i/vsock_4";
    SocketUser = "computers";
    SocketGroup = "computers";
    SocketMode = "0600";
    RemoveOnStop = true;
    Accept = false;
  };
  systemd.services."board-port@".restartIfChanged = false;
  systemd.services."board-port@".serviceConfig = hostDaemonBase // {
    User = "boards";
    Group = "boards";
    ExecStart = "${labHostPkg}/bin/lab-host board-serve %i";
    MemoryMax = "256M";
    # Runtime drop-in /run/systemd/system/board-port@{run}.service.d/board.conf binds ONLY
    # /srv/lab/boards/<group16> and sets BOARD_* env (zero sibling-board or /run/lab/%i access).
  };
  # Sends the agents' conversations in, where they can only be read.
  systemd.services."share@" = {
    restartIfChanged = false;
    bindsTo = [ "computer@%i.service" ]; after = [ "computer@%i.service" ];
    serviceConfig = hostDaemonBase // {
      Type = "notify";
      ExecStart = "${labHostPkg}/bin/lab-host share /run/lab/%i/vsock /srv/lab/runs/%i/conversations";
      Restart = "on-failure";
      RestartSec = 1;
      MemoryMax = "256M";
      BindReadOnlyPaths = [ "/srv/lab/runs/%i/conversations" ];
      BindPaths = [ "/run/lab/%i" ];
    };
  };
  # Carries out one plan via the Verus-verified WAL engine.
  systemd.services."plan@" = {
    path = [ pkgs.systemd pkgs.coreutils pkgs.util-linux pkgs.gnutar pkgs.zstd pkgs.iproute2 pkgs.procps ];
    serviceConfig = {
      ExecStart = "${labHostPkg}/bin/lab-host run /srv/lab/plans/%i.json";
      Restart = "on-failure";
      RestartSec = 10;
      RestartPreventExitStatus = 78;
    };
  };
  systemd.services.resume = {
    wantedBy = [ "multi-user.target" ];
    path = [ pkgs.systemd ];
    serviceConfig = { Type = "oneshot"; ExecStart = "${labHostPkg}/bin/lab-host lab resume"; };
  };
  systemd.services."computer@" = rec {
    restartIfChanged = false;
    requires = [ "net@%i.service" "queue@%i.socket" "trace@%i.socket" ]; after = requires; bindsTo = [ "net@%i.service" ];
    serviceConfig = hypervisorServiceConfig [ "/srv/lab/runs/%i/work.img" "/srv/lab/runs/%i/scratch.img" "/run/lab/%i" ] // {
      EnvironmentFile = "/run/lab/%i/machine";   # processors, memory and addresses, from the definition
      ExecStart = cloudHypervisorCommand "job=run address=\${ADDRESS} gateway=\${GATEWAY}" [ "/srv/lab/runs/%i/work.img" "/srv/lab/runs/%i/scratch.img" ]
        + " --cpus boot=\${PROCESSORS} --memory size=\${MEMORY}G $NET_ARG --vsock cid=3,socket=/run/lab/%i/vsock --serial file=/run/lab/%i/console";
      ExecStop = "-${labHostPkg}/bin/lab-host halt /run/lab/%i/vsock";
      TimeoutStopSec = 15;
    };
  };
  # Puts files on a new computer's disk. A disk an agent wrote is only ever opened in a machine like this, never by the host.
  # Several at once, one in each of lab-host's BUILD_SLOTS (8). They get memory of their own: a computer's is promised to it alone.
  systemd.services."make@".serviceConfig = hypervisorServiceConfig (map (f: "/srv/lab/building/%i/${f}") [ "work.img" "given.tar" "parent.img" "console" ]) // {
    Type = "oneshot"; TimeoutStartSec = 900; Slice = "make.slice"; MemoryMax = "768M"; EnvironmentFile = "/srv/lab/building/%i/machine";
    ExecStart = cloudHypervisorCommand "job=make folder=\${FOLDER}" [ "/srv/lab/building/%i/work.img" "/srv/lab/building/%i/given.tar" "/srv/lab/building/%i/parent.img" ]
      + " --cpus boot=2 --memory size=512M --serial file=/srv/lab/building/%i/console";
  };
  # All of this memory may be in use at once, so together the three must fit in what the host has: 54G of 60G.
  systemd.slices.make.sliceConfig = { MemoryMax = "6144M"; CPUWeight = 50; };
  systemd.slices.agents.sliceConfig = { MemoryMax = "12G"; };
  systemd.slices.lab.sliceConfig = { MemoryMax = "36G"; CPUWeight = 50; };
  environment.systemPackages = [ labCliWrapper labHostPkg pkgs.iproute2 pkgs.procps pkgs.gnutar pkgs.zstd pkgs.findutils pkgs.gnugrep ];
  # What the Mac may do here without a password: carry out a checked plan, look, stop, copy, and answer Inkling jobs.
  # Signing in, or making and asking a computer outside a plan, takes yours.
  security.sudo.extraRules = [{ users = [ "engineer" ]; commands = map (verb: { command = "/run/current-system/sw/bin/lab ${verb}"; options = [ "NOPASSWD" ]; })
    [ "run" "cancel *" "status" "plans" "machine" "stop *" "discard *" "snapshot *" "changes" "archive *" "board-follow *" "board-say *" "board-verify *" "board-changes" "board-archive *" "discard-board *" "job-list" "job-list wait" "job-get *" "job-put *" "job-fence *" "id" ]; }];
}
