"""Console entry points.

The site profile is read when the package is imported, so a profile that cannot be used
would otherwise end the program with a traceback. These wrappers turn that into one plain
sentence and exit code 2, the same way the CLI reports a missing database.

  recallkeeper       the full command line (serve, init, bot-add, ...)
  recallkeeper-mcp   the stdio server and nothing else, for a client's "command" setting
"""

from __future__ import annotations

import sys


def _load_cli():  # noqa: ANN202
    try:
        from recallkeeper_mcp import cli
    except ValueError as exc:  # site_profile.ProfileError
        print(f"recallkeeper: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    return cli


def main() -> None:
    _load_cli().main()


def main_stdio() -> None:
    """Start the stdio server. Arguments are ignored: a client passes none."""
    _load_cli()
    from recallkeeper_mcp.server import run_stdio_server

    run_stdio_server()


if __name__ == "__main__":
    main()
