# Lifts the memlock limit for XRT, the one part of its setup that a shell
# (shell.nix) cannot do. In configuration.nix:
#
#   imports = [ ./hardware-configuration.nix /path/to/npu/nix/module.nix ];
#
# XRT maps its buffers locked, and the default limit of 8 MiB makes that fail
# ("mmap ... failed (err=-11)", "failed to allocate BO", "Lock limit
# exceeded"). AMD's instructions lift it for every user, as here. The crate
# itself maps buffers without locking them.
{ ... }:
{
  # Login sessions: consoles, SSH, the display manager, and the `systemd-user`
  # PAM stack that starts each user's manager.
  security.pam.loginLimits = [
    { domain = "*"; type = "-"; item = "memlock"; value = "unlimited"; }
  ];
  # The user's manager itself, in case PAM does not reach it,
  systemd.services."user@".serviceConfig.LimitMEMLOCK = "infinity";
  # and what it starts: terminals and apps of a systemd-managed desktop, which
  # take the manager's defaults rather than its own limit.
  systemd.user.settings.Manager.DefaultLimitMEMLOCK = "infinity";
}
