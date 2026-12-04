"""Enable `python -m video_analytics.cli <subcommand>` execution (`[REQ-011-03]`)."""

from __future__ import annotations

from video_analytics.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
