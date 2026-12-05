# Sandbox, second tier (only with RECALLKEEPER_SANDBOX_STRICT=1 or --strict at render time).
# The systemd 257 manual says ProtectProc= and ProtectControlGroups= are not supported
# in user units; test this tier in a trial unit before it goes live.
SystemCallFilter=@system-service
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectKernelLogs=yes
ProtectControlGroups=yes
ProtectClock=yes
ProtectHostname=yes
ProtectProc=invisible
# Not in the original list: a private /dev without GPIO, I2C, SPI, video or serial devices.
PrivateDevices=yes
