"""Cross-process PID & GPU training file-lock utilities (`[REQ-MLC-04]`)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
import os
from pathlib import Path
from typing import Any


def is_pid_running(pid: int | None) -> bool:
    """Return True when OS process ``pid`` is still active (``STILL_ACTIVE`` on Windows)."""
    if pid is None or int(pid) <= 0:
        return False
    pid_int = int(pid)
    if os.name == "nt":
        import ctypes

        process_query_limited_info = 0x1000
        still_active = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(process_query_limited_info, False, pid_int)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return int(exit_code.value) == still_active
            return False
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid_int, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


@contextmanager
def acquire_gpu_training_lock(
    lock_path: Path, *, metadata: dict[str, Any] | None = None
) -> Iterator[None]:
    """Acquire an exclusive atomic lock file on disk, reclaiming dead-PID stale locks."""
    lock_file = Path(lock_path)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {"pid": os.getpid(), **(metadata or {})}
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY

    for _attempt in range(2):
        try:
            fd = os.open(str(lock_file), flags)
            try:
                os.write(fd, json.dumps(payload).encode("utf-8"))
            finally:
                os.close(fd)
            break
        except FileExistsError as exc:
            existing: dict[str, Any] = {}
            try:
                existing = json.loads(lock_file.read_text(encoding="utf-8"))
            except Exception:
                existing = {}
            holder_pid = existing.get("pid")
            holder_int = int(holder_pid) if holder_pid is not None else None
            if holder_int is not None and is_pid_running(holder_int):
                raise RuntimeError(
                    f"GPU training file lock active at {lock_file} "
                    f"(pid={holder_int}, job_id={existing.get('job_id')})."
                ) from exc
            try:
                lock_file.unlink()
            except FileNotFoundError:
                pass
    else:
        raise RuntimeError(f"Failed to acquire GPU training file lock at {lock_file}.")

    try:
        yield
    finally:
        try:
            current = json.loads(lock_file.read_text(encoding="utf-8"))
            if int(current.get("pid", -1)) == os.getpid():
                lock_file.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            try:
                lock_file.unlink()
            except OSError:
                pass
