"""Unified `cva` CLI entrypoint dispatching operational & ML subcommands (`[REQ-011-03]`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import os
import shutil
import sys

from video_analytics.common.config import load_lifecycle_config
from video_analytics.common.hardware import detect_host_hardware
from video_analytics.common.paths import get_repo_root
from video_analytics.storage.session import (
    build_engine,
    check_database_health,
    ensure_database_exists,
    ensure_sqlite_schema_and_views,
    resolve_database_url,
)

SUBCOMMANDS: tuple[tuple[str, str], ...] = (
    ("serve", "Start the web dashboard (--prod uses Waitress WSGI on port 5050)."),
    ("db-init", "Ensure PostgreSQL DB exists and optionally create local tables/views."),
    ("seed", "Idempotently seed RBAC roles, Campus6 classes, camera, models, and lines."),
    ("pipeline", "Run offline clip or RTSP detection -> tracking -> counting pipeline."),
    ("dataset", "Extract sampled frames, build anti-leakage splits, or profile Campus6."),
    ("train", "Fine-tune YOLOv8n/s/m in FP32 (Pascal) or AMP (Tensor-Core GPUs)."),
    ("evaluate", "Execute 4-Gate certification or record E1..E4 thesis benchmarks."),
    ("encrypt-secret", "Encrypt or verify salted AES-256-GCM ENC(v1$...) tokens."),
    ("configure-env", "Interactive zero-leak .env configurator (mode 0600)."),
    ("health", "Print workstation hardware, DB dialect, CVAT, and disk health JSON."),
)


def _format_root_help() -> str:
    lines = [
        "usage: cva <subcommand> [options]",
        "",
        "Campus Video Analytics Platform — Unified CLI",
        "",
        "subcommands:",
    ]
    for name, desc in SUBCOMMANDS:
        lines.append(f"  {name:<16} {desc}")
    lines.extend(
        [
            "",
            "Run `cva <subcommand> --help` for subcommand-specific options.",
        ]
    )
    return "\n".join(lines)


def _run_serve(rest: Sequence[str]) -> int:
    default_host = os.environ.get("FLASK_HOST", "").strip() or "127.0.0.1"
    parser = argparse.ArgumentParser(
        prog="cva serve",
        description="Start the Campus Video Analytics Flask or Waitress WSGI server.",
    )
    parser.add_argument("--host", default=default_host)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--prod",
        action="store_true",
        help="Serve via hardened Waitress WSGI (`CVA_ENV=production`).",
    )
    parser.add_argument("--database-url", default=None)
    args = parser.parse_args(list(rest))

    if args.port is not None:
        port = args.port
    else:
        raw_port = os.environ.get("FLASK_PORT", "").strip()
        if not raw_port:
            port = 5050
        else:
            try:
                port = int(raw_port)
            except ValueError:
                parser.error(f"Invalid FLASK_PORT={raw_port!r}; expected integer port 1..65535.")
    if not (1 <= port <= 65535):
        parser.error(f"Port must be between 1 and 65535, got {port}.")

    if args.prod:
        from video_analytics.dashboard.wsgi import main as wsgi_main

        wsgi_argv = [
            "--host",
            str(args.host),
            "--port",
            str(port),
            "--threads",
            str(args.threads),
            "--env",
            "production",
        ]
        if args.database_url:
            wsgi_argv.extend(["--database-url", str(args.database_url)])
        return wsgi_main(wsgi_argv)

    from video_analytics.dashboard.app import create_app

    overrides = {"DATABASE_URL": args.database_url} if args.database_url else None
    app = create_app(overrides)
    try:
        app.run(host=args.host, port=port, threaded=True, debug=False)
        return 0
    finally:
        container = app.extensions.get("service_container")
        if container is not None:
            container.shutdown()


def _run_db_init(rest: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="cva db-init",
        description="Ensure PostgreSQL target database exists and optionally create tables/views.",
    )
    parser.add_argument("--database-url", default=None)
    parser.add_argument(
        "--ensure-db",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ensure target PostgreSQL database exists first (default: True).",
    )
    parser.add_argument("--create-tables", action="store_true")
    args = parser.parse_args(list(rest))

    created = ensure_database_exists(args.database_url) if args.ensure_db else False
    engine = build_engine(args.database_url)
    try:
        if args.create_tables:
            ensure_sqlite_schema_and_views(engine)
        print(
            json.dumps(
                {
                    "dialect": engine.dialect.name,
                    "created_database": created,
                    "created_tables": bool(args.create_tables),
                },
                indent=2,
            )
        )
    finally:
        engine.dispose()
    return 0


def _run_health(rest: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="cva health",
        description="Print workstation hardware, DB dialect, CVAT, and disk health JSON.",
    )
    parser.add_argument("--database-url", default=None)
    args = parser.parse_args(list(rest))

    repo_root = get_repo_root()
    hw = detect_host_hardware().to_dict()
    lc = load_lifecycle_config(repo_root / "configs" / "lifecycle.yaml")
    total_b, _used_b, free_b = shutil.disk_usage(repo_root)
    resolved_url = resolve_database_url(args.database_url)
    dialect = resolved_url.split(":", 1)[0].split("+", 1)[0]
    db_reachable = False
    try:
        probe_eng = build_engine(args.database_url)
        try:
            db_reachable = check_database_health(probe_eng)
        finally:
            probe_eng.dispose()
    except Exception:
        db_reachable = False

    payload = {
        "gpu_target": hw["gpu_name"],
        "gpu_name": hw["gpu_name"],
        "precision_mode": hw["precision_summary"],
        "hardware": hw,
        "db_dialect": dialect,
        "db_reachable": db_reachable,
        "cvat": {
            "enabled": bool(lc.annotation_cvat.cvat_url),
            "base_url": lc.annotation_cvat.cvat_url,
            "test_skip_prelabel": bool(lc.annotation_cvat.test_skip_prelabel),
        },
        "disk_free_gb": round(free_b / (1024**3), 2),
        "disk_total_gb": round(total_b / (1024**3), 2),
    }
    print(json.dumps(payload, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch `cva <subcommand>` to the owning domain runner."""
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if not raw_args or raw_args[0] in {"-h", "--help"}:
        print(_format_root_help())
        raise SystemExit(0)

    cmd, rest = raw_args[0], raw_args[1:]
    if cmd == "serve":
        return _run_serve(rest)
    if cmd == "db-init":
        return _run_db_init(rest)
    if cmd == "seed":
        from video_analytics.storage.seeding import main as seed_main

        return seed_main(rest)
    if cmd == "pipeline":
        from video_analytics.pipeline.runner import main as pipeline_main

        return pipeline_main(rest)
    if cmd == "dataset":
        from video_analytics.dataset.preparation import main as dataset_main

        return dataset_main(rest)
    if cmd == "train":
        from video_analytics.training.runner import main as train_main

        return train_main(rest)
    if cmd == "evaluate":
        from video_analytics.evaluation.runner import main as eval_main

        return eval_main(rest)
    if cmd == "encrypt-secret":
        from video_analytics.common.security import main as sec_main

        return sec_main(list(rest))
    if cmd == "configure-env":
        from video_analytics.common.env_setup import main as env_main

        return env_main(rest)
    if cmd == "health":
        return _run_health(rest)

    print(f"Unknown cva subcommand: {cmd!r}\n\n{_format_root_help()}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
