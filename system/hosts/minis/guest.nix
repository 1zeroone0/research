# What every computer boots: a kernel, a first stage that finds the programs, and one read-only image of those programs.
{ pkgs, lib, core }:
let
  model = pkgs.writeShellScriptBin "model" "exec ${core}/bin/lab-core model \"$@\"";
  tools = pkgs.buildEnv {
    name = "computer-tools";
    paths = [ model ] ++ (with pkgs; [
      bashInteractive coreutils findutils gnugrep gnused gawk gnutar gzip xz zstd diffutils patch
      procps util-linux iproute2 iputils which file less tree ripgrep fd jq git curl cacert
      (python3.withPackages (p: [ p.numpy p.scipy p.matplotlib ])) uv nodejs
      cargo rustc rustfmt clippy gcc gnumake pkg-config getent
    ]);
    ignoreCollisions = true;
  };
  boot = pkgs.writeShellApplication {
    name = "boot"; excludeShellChecks = [ "SC2154" "SC2016" ];   # its variables come from the boot line
    runtimeInputs = with pkgs; [ coreutils util-linux e2fsprogs iproute2 procps gnutar bpftrace tini ];
    text = "TOOLS=${tools} CORE=${core}/bin/lab-core TRACE=${./trace.bt}\n" + builtins.readFile ./guest.sh;
  };
  modules = pkgs.makeModulesClosure {
    kernel = pkgs.aggregateModules [ (kernel.modules or kernel) ]; firmware = pkgs.runCommand "none" { } "mkdir -p $out/lib/firmware";
    rootModules = [ "virtio_pci" "virtio_blk" "virtio_net" "virtio_rng" "vmw_vsock_virtio_transport" "erofs" "ext4" ];
  };
  kernel = pkgs.linuxPackages.kernel;
  # Names the boot program without containing it: that comes from the image, and this has to fit in memory.
  first = pkgs.writeScript "init" ''
    #!${pkgs.busybox}/bin/sh
    export PATH=${pkgs.kmod}/bin:${pkgs.busybox}/bin
    mkdir -p /proc /sys /dev /root; mount -t proc proc /proc; mount -t sysfs sys /sys; mount -t devtmpfs dev /dev
    modprobe -a -d ${modules} virtio_pci virtio_blk virtio_net virtio_rng vmw_vsock_virtio_transport erofs ext4
    mount -t tmpfs -o mode=755 root /root; mkdir -p /root/nix/store /root/proc /root/sys /root/dev
    mount -t erofs -o ro /dev/vda /root/nix/store
    for d in proc sys dev; do mount -o move /$d /root/$d; done
    exec switch_root /root ${builtins.unsafeDiscardStringContext boot}/bin/boot
  '';
in {
  kernel = "${kernel}/bzImage";
  initrd = "${pkgs.makeInitrd { compressor = "cat"; contents = [ { object = first; symlink = "/init"; } ]; }}/initrd";
  # A computer can only observe what is in here, whatever else is built on this machine.
  programs = pkgs.runCommand "programs.erofs" { nativeBuildInputs = [ pkgs.erofs-utils ]; __structuredAttrs = true; unsafeDiscardReferences.out = true; } ''
    mkdir store; xargs cp -a --reflink=auto -t store <${pkgs.closureInfo { rootPaths = [ tools boot ]; }}/store-paths
    mkfs.erofs --quiet --all-root -T0 -U 00000000-0000-0000-0000-000000000001 -Enoinline_data $out store
  '';
}
