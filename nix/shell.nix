# XRT and its amdxdna plugin, in a shell rather than in the system:
#
#   nix-shell nix/shell.nix
#
# XRT maps its buffers locked, so it also needs a memlock limit above the
# default 8 MiB, which no shell can lift on its own: see module.nix.
{ pkgs ? import <nixpkgs> { } }:
let
  npu = import ./packages.nix { inherit pkgs; };
in
pkgs.mkShell {
  packages = [ npu.xrt-combined ];
  XILINX_XRT = "${npu.xrt-combined}";
  shellHook = ''
    if [ "$(ulimit -l)" != unlimited ]; then
      echo "memlock is $(ulimit -l) KiB, too low for XRT; lift it for this shell with" >&2
      echo "  sudo prlimit --pid \$\$ --memlock=unlimited:unlimited" >&2
    fi
  '';
}
