# XRT and its amdxdna driver plugin, as a reference and for `xrt-smi` on
# Ryzen AI machines. The crate itself needs neither: it talks to the kernel
# driver directly.
#
# The derivations come from nix-amd-ai, pinned as a tarball and called against
# our own nixpkgs: they are plain `callPackage` functions, so no flakes are
# involved. To update, bump `rev` and refresh the hash with
#   nix-prefetch-url --unpack https://github.com/noamsto/nix-amd-ai/archive/<rev>.tar.gz
#
#   nix-build nix/packages.nix -A xrt-combined
{ pkgs ? import <nixpkgs> { } }:
let
  rev = "14265117e2dac833a001059637c0b3c8112bba0a";
  nix-amd-ai = builtins.fetchTarball {
    url = "https://github.com/noamsto/nix-amd-ai/archive/${rev}.tar.gz";
    sha256 = "1mk6hc7z0f9lrrfw7da070gd06889iz0x1y5iwxy5k0kbck53fiv";
  };
in
rec {
  xrt = pkgs.callPackage "${nix-amd-ai}/pkgs/xrt" { };
  xrt-plugin-amdxdna = pkgs.callPackage "${nix-amd-ai}/pkgs/xrt-plugin-amdxdna" { inherit xrt; };

  # Test kernels for `xrt-smi validate`, which looks for them under
  # $XILINX_XRT/share/xrt/amdxdna/bins. The commit is the one the plugin's
  # release pins in its tools/WHENCE.
  xrt-validate-archives =
    let
      vtd = name: sha256: pkgs.fetchurl {
        url = "https://github.com/Xilinx/VTD/raw/8ed67e05d2be88aa9841d9758c770a1127b75314/archive/${name}";
        inherit sha256;
      };
      strx = vtd "strx/xrt_smi_strx.a" "1qzkfx73g71vhjyzz8kmljvks49arh9qcf7j0nlk04qrvm81mlwy";
      phx = vtd "phx/xrt_smi_phx.a" "0rzhgqlq5hxvjnk5abmmpwr239nbm2317rsri830dnfrk5jqisaf";
    in
    pkgs.runCommand "xrt-validate-archives" { } ''
      mkdir -p $out/share/xrt/amdxdna/bins
      ln -s ${strx} $out/share/xrt/amdxdna/bins/xrt_smi_strx.a
      ln -s ${phx} $out/share/xrt/amdxdna/bins/xrt_smi_phx.a
    '';

  # XRT looks for driver plugins in the lib/ next to the libxrt_coreutil it
  # loaded, so the plugin is only found through a tree that holds both.
  xrt-combined =
    (pkgs.callPackage "${nix-amd-ai}/pkgs/xrt-combined" {
      inherit xrt xrt-plugin-amdxdna;
    }).overrideAttrs (old: {
      paths = old.paths ++ [ "${xrt-validate-archives}" ];
    });
}
