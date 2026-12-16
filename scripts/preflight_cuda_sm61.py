"""NVIDIA GTX 1080 Pascal (`sm_61`) CUDA & NVML Preflight Smoke Check (`[REQ-018.1-07]`).

Verifies on a GPU workstation before starting training or E1–E4 benchmarks:
  1. PyTorch imports and detects at least one CUDA device (`torch.cuda.is_available()`).
  2. Device compute capability (`sm_61` for Pascal GTX 1080) is supported by the installed
     PyTorch wheel (`torch.cuda.get_arch_list()`) — catching `cu128+` wheels that dropped `sm_61`.
  3. An actual FP32 CUDA tensor matmul executes and synchronizes cleanly with the exact
     numerical result (`64.0` for `ones(64, 64) @ ones(64, 64)`).
  4. Optional NVML GPU utilization & VRAM telemetry probe (`pynvml` / `nvidia-ml-py`).

Exits with code `0` on pass, or code `1` with actionable `cu121`/`cu126` remediation on
CPU-only or kernel-incompatible hosts.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from video_analytics.common.hardware import sample_gpu_utilization_nvml


_ARCH_ENTRY_RE = re.compile(r"^(sm|compute)_(\d+)(\d)$")


def _parse_arch_entry(entry: str) -> tuple[str, int, int] | None:
    m = _ARCH_ENTRY_RE.match(str(entry).strip().lower())
    if not m:
        return None
    return m.group(1), int(m.group(2)), int(m.group(3))


def is_arch_supported_by_list(
    dev_major: int, dev_minor: int, arch_list: Sequence[str]
) -> bool:
    """Return True if CUDA SASS (`sm_XY`, same major & minor <= dev) or PTX (`compute_XY <= dev`) supports the GPU.

    Official Linux PyTorch `cu121`/`cu126` wheels typically compile `sm_60` (Pascal base SASS)
    rather than literal `sm_61`; under NVIDIA CUDA minor-version binary compatibility, `sm_60`
    SASS executes natively on GTX 1080 (`sm_61`), whereas `cu128+` drops all `sm_6x`/`compute_6x`.
    """
    for entry in arch_list:
        parsed = _parse_arch_entry(entry)
        if parsed is None:
            continue
        kind, maj, min_v = parsed
        if kind == "sm" and maj == dev_major and min_v <= dev_minor:
            return True
        if kind == "compute" and (maj, min_v) <= (dev_major, dev_minor):
            return True
    return False


def _sm61_remediation() -> str:
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    return (
        f"Detected Python {py_ver}. For NVIDIA GTX 1080 (Pascal sm_61), avoid cu128+/torch>=2.8.0 "
        "and install a sm_61-compatible PyTorch wheel per requirements-gpu.txt: "
        'Python 3.10-3.12 -> `pip install "torch>=2.2.0,<2.6.0" "torchvision>=0.17.0,<0.21.0" '
        "--index-url https://download.pytorch.org/whl/cu121`; "
        'Python 3.13 -> `pip install "torch>=2.6.0,<2.8.0" "torchvision>=0.21.0,<0.23.0" '
        "--index-url https://download.pytorch.org/whl/cu126`."
    )


def run_cuda_sm61_preflight(
    *,
    device_index: int = 0,
    require_sm61: bool = False,
    torch_module: Any | None = None,
    nvml_sampler: Callable[[int], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Execute Pascal `sm_61` CUDA visibility, arch-list, FP32 matmul, and optional NVML checks."""
    report: dict[str, Any] = {
        "ok": False,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "torch_version": None,
        "cuda_version": None,
        "cuda_available": False,
        "device_index": int(device_index),
        "device_name": None,
        "compute_capability": None,
        "arch_tag": None,
        "vram_gb": None,
        "arch_list": [],
        "sm61_in_arch_list": None,
        "sm61_supported_by_arch_list": None,
        "arch_supported": None,
        "fp32_matmul_ok": False,
        "nvml_available": False,
        "nvml_telemetry": None,
        "error": None,
        "remediation": None,
    }

    torch_mod = torch_module
    if torch_mod is None:
        try:
            import torch as _torch  # noqa: PLC0415

            torch_mod = _torch
        except Exception as exc:
            report["error"] = f"PyTorch is not installed or failed to import: {exc}"
            report["remediation"] = _sm61_remediation()
            return report

    report["torch_version"] = str(getattr(torch_mod, "__version__", "") or "") or None
    version_ns = getattr(torch_mod, "version", None)
    report["cuda_version"] = (
        str(getattr(version_ns, "cuda", "") or "") or None
        if version_ns is not None
        else None
    )

    cuda_ns = getattr(torch_mod, "cuda", None)
    if (
        cuda_ns is None
        or int(device_index) < 0
        or not bool(cuda_ns.is_available())
        or int(cuda_ns.device_count()) <= int(device_index)
    ):
        report["cuda_available"] = False
        report["error"] = (
            f"CUDA GPU device {device_index} is not available "
            f"(torch={report['torch_version']}, cuda={report['cuda_version']})."
        )
        report["remediation"] = _sm61_remediation()
        return report

    report["cuda_available"] = True
    props = cuda_ns.get_device_properties(int(device_index))
    major, minor = int(props.major), int(props.minor)
    arch_tag = f"sm_{major}{minor}"
    report["device_name"] = str(props.name)
    report["compute_capability"] = f"{major}.{minor}"
    report["arch_tag"] = arch_tag
    report["vram_gb"] = round(float(props.total_memory) / (1024.0**3), 2)

    arch_list: list[str] = []
    get_arch_list = getattr(cuda_ns, "get_arch_list", None)
    if callable(get_arch_list):
        try:
            arch_list = [str(a) for a in get_arch_list()]
        except Exception:
            arch_list = []
    report["arch_list"] = arch_list
    if arch_list:
        report["sm61_in_arch_list"] = "sm_61" in arch_list
        sm61_compat = is_arch_supported_by_list(6, 1, arch_list)
        dev_compat = is_arch_supported_by_list(major, minor, arch_list)
        report["sm61_supported_by_arch_list"] = sm61_compat
        report["arch_supported"] = dev_compat
        if not dev_compat:
            report["error"] = (
                f"Installed PyTorch ({report['torch_version']}, CUDA {report['cuda_version']}) "
                f"does not include compatible SASS/PTX kernel support for host architecture {arch_tag} "
                f"(supported: {arch_list})."
            )
            report["remediation"] = _sm61_remediation()
            return report
        if require_sm61 and not sm61_compat:
            report["error"] = (
                f"Required Pascal sm_61-compatible target (sm_60/sm_61/compute_6x) is absent from "
                f"PyTorch arch_list ({arch_list})."
            )
            report["remediation"] = _sm61_remediation()
            return report

    if require_sm61 and arch_tag != "sm_61":
        report["error"] = (
            f"Expected Pascal sm_61 GPU (--require-sm61), but detected {report['device_name']} ({arch_tag})."
        )
        report["remediation"] = "Re-run without --require-sm61 on non-Pascal GPUs."
        return report

    # Real FP32 CUDA tensor matmul smoke check (GTX 1080 Pascal requires FP32, never FP16 Tensor Cores)
    try:
        dev_str = f"cuda:{int(device_index)}"
        a = torch_mod.ones((64, 64), dtype=torch_mod.float32, device=dev_str)
        b = torch_mod.ones((64, 64), dtype=torch_mod.float32, device=dev_str)
        c = torch_mod.matmul(a, b)
        sync_fn = getattr(cuda_ns, "synchronize", None)
        if callable(sync_fn):
            sync_fn(int(device_index))
        val = float(c[0, 0].item())
        if not math.isfinite(val) or abs(val - 64.0) > 1e-3:
            raise RuntimeError(f"Unexpected FP32 matmul output {val!r} (expected 64.0)")
        report["fp32_matmul_ok"] = True
    except Exception as exc:
        report["fp32_matmul_ok"] = False
        report["error"] = f"FP32 CUDA matmul smoke test failed on {arch_tag}: {exc}"
        report["remediation"] = _sm61_remediation()
        return report

    # Optional NVML telemetry probe (non-fatal if pynvml/nvidia-ml-py is unavailable)
    sampler_fn = nvml_sampler if nvml_sampler is not None else sample_gpu_utilization_nvml
    try:
        nvml_data = sampler_fn(int(device_index))
    except Exception:
        nvml_data = None
    report["nvml_available"] = nvml_data is not None
    report["nvml_telemetry"] = nvml_data
    report["ok"] = True
    return report


def main(
    argv: Sequence[str] | None = None,
    *,
    torch_module: Any | None = None,
    nvml_sampler: Callable[[int], dict[str, Any] | None] | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Verify PyTorch CUDA sm_61 (GTX 1080 Pascal) kernel support, FP32 matmul, and NVML telemetry."
    )
    parser.add_argument("--device-index", type=int, default=0, help="CUDA GPU index (default: 0).")
    parser.add_argument(
        "--require-sm61",
        action="store_true",
        help="Fail unless the active GPU and PyTorch wheel specifically match Pascal sm_61.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run_cuda_sm61_preflight(
        device_index=args.device_index,
        require_sm61=bool(args.require_sm61),
        torch_module=torch_module,
        nvml_sampler=nvml_sampler,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
