# Sandbox, first tier (scripts/systemd/sandbox.inc, rendered by scripts/install.sh).
# The file system is read-only and the home directories are an empty read-only tmpfs.
# The unit's own BindPaths= and BindReadOnlyPaths= lines bring back only what it needs.
PrivateUsers=yes
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ProtectHome=tmpfs
BindReadOnlyPaths=@REPO_ROOT@
@PYTHON_BIND@
InaccessiblePaths=-/run/docker.sock -/var/run/docker.sock
# Also hidden: the user's screen sessions (a shell outside the sandbox, maybe with sudo), the system
# D-Bus, CUPS admin, keyboards and logs (groups such as lpadmin, input and adm often include the user).
InaccessiblePaths=-/run/screen -/run/dbus/system_bus_socket -/run/cups -/dev/input -/var/log
# AF_UNIX: DNS through systemd-resolved, and logging to the journal.
RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX
RestrictNamespaces=yes
LockPersonality=yes
RestrictRealtime=yes
RestrictSUIDSGID=yes
SystemCallArchitectures=native
TasksMax=256
@SANDBOX_STRICT@
