# What every computer boots: a kernel, a first stage that finds the programs, and one read-only image of those programs.
{ pkgs, lib }:
let
  labGuestPkg = import ../../build-crate.nix {
    inherit pkgs lib;
    root = ../..;
    pname = "lab-guest";
    crateDirs = [ "rules" "primitives" "guest" ];
    buildInputs = [ pkgs.libbpf ];
  };
  guestKernel = pkgs.linuxPackages.kernel;
  # Hermetic CO-RE eBPF compilation from this exact kernel's BTF. Copies headers locally so no /nix/store paths leak into BTF/DWARF.
  traceBpf = pkgs.runCommand "trace.bpf.o" {
    nativeBuildInputs = [ pkgs.bpftools pkgs.llvmPackages.clang-unwrapped ];
  } ''
    vmlinux=${guestKernel.dev}/vmlinux
    [ -e "$vmlinux" ] || vmlinux=$(echo ${guestKernel.dev}/lib/modules/*/build/vmlinux)
    ${pkgs.bpftools}/bin/bpftool btf dump file "$vmlinux" format c > vmlinux.h
    cp -r ${lib.getDev pkgs.libbpf}/include/bpf ./bpf
    cp ${./trace.bpf.c} ./trace.bpf.c
    ${pkgs.llvmPackages.clang-unwrapped}/bin/clang -target bpf -O2 -g -D__TARGET_ARCH_x86 -I. -c trace.bpf.c -o $out
  '';
  traceBpfLib = pkgs.runCommand "trace-bpf-lib" { } ''
    mkdir -p $out/lib
    ln -s ${traceBpf} $out/lib/trace.bpf.o
  '';
  guestModelCliWrapper = pkgs.writeShellScriptBin "model" "exec ${labGuestPkg}/bin/lab-guest model \"$@\"";
  guestBoardCliWrapper = pkgs.writeShellScriptBin "board" "exec ${labGuestPkg}/bin/lab-guest board \"$@\"";
  guestToolsEnv = pkgs.buildEnv {
    name = "computer-tools";
    paths = [ guestModelCliWrapper guestBoardCliWrapper traceBpfLib ] ++ (with pkgs; [
      bashInteractive coreutils findutils gnugrep gnused gawk gnutar gzip xz zstd diffutils patch
      procps util-linux e2fsprogs iproute2 iputils which file less tree ripgrep fd jq git curl cacert
      (python3.withPackages (p: [ p.numpy p.scipy p.matplotlib ])) uv nodejs
      cargo rustc rustfmt clippy gcc gnumake pkg-config getent
    ]);
    ignoreCollisions = true;
  };
  guestKernelModules = pkgs.makeModulesClosure {
    kernel = pkgs.aggregateModules [ (guestKernel.modules or guestKernel) ];
    firmware = pkgs.runCommand "none" { } "mkdir -p $out/lib/firmware";
    rootModules = [ "virtio_pci" "virtio_blk" "virtio_net" "virtio_rng" "vmw_vsock_virtio_transport" "erofs" "ext4" ];
  };
  # Minimal initramfs switch_root shim: names lab-guest, guestToolsEnv and trace.bpf.o without embedding them in initrd.
  initramfsInit = pkgs.writeScript "init" ''
    #!${pkgs.busybox}/bin/sh
    export PATH=${pkgs.kmod}/bin:${pkgs.busybox}/bin
    mkdir -p /proc /sys /dev /root; mount -t proc proc /proc; mount -t sysfs sys /sys; mount -t devtmpfs dev /dev
    modprobe -a -d ${guestKernelModules} virtio_pci virtio_blk virtio_net virtio_rng vmw_vsock_virtio_transport erofs ext4
    mount -t tmpfs -o mode=755 root /root; mkdir -p /root/nix/store /root/proc /root/sys /root/dev
    mount -t erofs -o ro /dev/vda /root/nix/store
    for d in proc sys dev; do mount -o move /$d /root/$d; done
    exec switch_root /root ${builtins.unsafeDiscardStringContext labGuestPkg}/bin/lab-guest guest-init ${builtins.unsafeDiscardStringContext guestToolsEnv} ${builtins.unsafeDiscardStringContext traceBpf}
  '';
in {
  inherit traceBpf labGuestPkg;
  kernel = "${guestKernel}/bzImage";
  initrd = "${pkgs.makeInitrd { compressor = "cat"; contents = [ { object = initramfsInit; symlink = "/init"; } ]; }}/initrd";
  # A computer can only observe what is in here, whatever else is built on this machine.
  guestStoreImage = pkgs.runCommand "programs.erofs" {
    nativeBuildInputs = [ pkgs.erofs-utils ];
    __structuredAttrs = true;
    unsafeDiscardReferences.out = true;
  } ''
    mkdir store; xargs cp -a --reflink=auto -t store <${pkgs.closureInfo { rootPaths = [ guestToolsEnv labGuestPkg traceBpf ]; }}/store-paths
    mkfs.erofs --quiet --all-root -T0 -U 00000000-0000-0000-0000-000000000001 -Enoinline_data $out store
  '';
}
