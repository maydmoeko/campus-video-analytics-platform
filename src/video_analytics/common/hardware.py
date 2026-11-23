"""Dynamic host GPU/CPU hardware detection and precision recommendation (`[REQ-006-HW]`).

Treats NVIDIA GeForce GTX 1080 (8 GB, Pascal GP104, CC 6.1) as the *minimum*
recommended GPU baseline while automatically detecting and adapting to whatever
host hardware is running:
  * CPU-only development laptops -> `device="cpu"`, `FP32` (`amp=False`, `half=False`)
  * Pascal / pre-Volta CUDA GPUs (`CC < 7.0`, e.g., GTX 1080) -> `device="cuda:0"`,
    strict `FP32` (`amp=False`, `half=False`) since Tensor Cores are absent
  * Volta / Turing / Ampere / Ada / Hopper GPUs (`CC >= 7.0`, e.g., RTX 30xx/40xx) ->
    `device="cuda:0"`, Tensor-Core `FP16/AMP` capable with VRAM-scaled batch sizes
"""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
import os
import platform
import re
import subprocess
from typing import Any

MIN_GPU_BASELINE = "NVIDIA GeForce GTX 1080 (8 GB, Pascal GP104)"
_MIN_VRAM_GB = 7.5
_CACHED_PROFILE: HostHardwareProfile | None = None


@dataclass(frozen=True)
class HostHardwareProfile:
    """Snapshot of the active host machine's CPU, RAM, GPU, and recommended ML settings."""

    os_name: str
    cpu_name: str
    cpu_cores_logical: int
    ram_total_gb: float
    has_cuda: bool
    gpu_name: str
    gpu_short_name: str
    vram_gb: float | None
    compute_capability: tuple[int, int] | None
    cuda_version: str | None
    driver_version: str | None
    min_gpu_baseline: str
    meets_min_gpu_spec: bool
    supports_tensor_core_fp16: bool
    recommended_device: str
    recommended_amp: bool
    recommended_half: bool
    recommended_batch_size: int
    precision_badge: str
    precision_summary: str

    def to_dict(self) -> dict[str, Any]:
        cc_str = (
            f"{self.compute_capability[0]}.{self.compute_capability[1]}"
            if self.compute_capability is not None
            else None
        )
        return {
            "os_name": self.os_name,
            "cpu_name": self.cpu_name,
            "cpu_cores_logical": self.cpu_cores_logical,
            "ram_total_gb": self.ram_total_gb,
            "has_cuda": self.has_cuda,
            "gpu_name": self.gpu_name,
            "gpu_short_name": self.gpu_short_name,
            "vram_gb": self.vram_gb,
            "compute_capability": cc_str,
            "cuda_version": self.cuda_version,
            "driver_version": self.driver_version,
            "min_gpu_baseline": self.min_gpu_baseline,
            "meets_min_gpu_spec": self.meets_min_gpu_spec,
            "supports_tensor_core_fp16": self.supports_tensor_core_fp16,
            "recommended_device": self.recommended_device,
            "recommended_amp": self.recommended_amp,
            "recommended_half": self.recommended_half,
            "recommended_batch_size": self.recommended_batch_size,
            "precision_badge": self.precision_badge,
            "precision_summary": self.precision_summary,
        }


def _shorten_gpu_name(gpu_name: str | None) -> str:
    if not gpu_name:
        return "CPU"
    cleaned = re.sub(r"^NVIDIA\s+GeForce\s+", "", gpu_name, flags=re.IGNORECASE)
    cleaned = re.sub(r"^NVIDIA\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+Laptop\s+GPU$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*\([^)]*\)\s*", "", cleaned).strip()
    return cleaned[:22] or "GPU"


def build_hardware_profile(
    *,
    cpu_name: str,
    cpu_cores_logical: int,
    ram_total_gb: float,
    gpu_name: str | None,
    vram_gb: float | None,
    compute_capability: tuple[int, int] | None,
    cuda_version: str | None = None,
    driver_version: str | None = None,
    os_name: str | None = None,
) -> HostHardwareProfile:
    """Construct a validated `HostHardwareProfile` with precision and batch recommendations."""
    has_cuda = bool(gpu_name and gpu_name.strip())
    eff_vram = round(float(vram_gb), 2) if (has_cuda and vram_gb is not None) else None
    supports_tc = bool(
        has_cuda
        and compute_capability is not None
        and (int(compute_capability[0]), int(compute_capability[1])) >= (7, 0)
    )
    meets_min = bool(has_cuda and eff_vram is not None and eff_vram >= _MIN_VRAM_GB)

    if not has_cuda:
        rec_device = "cpu"
        rec_amp = False
        rec_half = False
        rec_batch = 4
        badge = "CPU"
        summary = f"CPU FP32 (Dev Mode · Min GPU: {MIN_GPU_BASELINE})"
        display_gpu = "CPU Only (No NVIDIA CUDA GPU detected)"
    elif supports_tc:
        assert compute_capability is not None
        rec_device = "cuda:0"
        rec_amp = True
        rec_half = True
        if eff_vram is not None and eff_vram >= 23.0:
            rec_batch = 32
        elif eff_vram is not None and eff_vram >= 11.5:
            rec_batch = 16
        elif eff_vram is not None and eff_vram >= _MIN_VRAM_GB:
            rec_batch = 8
        else:
            rec_batch = 4
        badge = "FP16/AMP"
        summary = f"FP16 / AMP (Tensor Core CC {compute_capability[0]}.{compute_capability[1]})"
        display_gpu = gpu_name.strip()
    else:
        rec_device = "cuda:0"
        rec_amp = False
        rec_half = False
        rec_batch = 8 if (eff_vram is not None and eff_vram >= _MIN_VRAM_GB) else 4
        badge = "FP32"
        cc_note = (
            f"CC {compute_capability[0]}.{compute_capability[1]}"
            if compute_capability is not None
            else "Pre-Volta"
        )
        summary = f"FP32 ({cc_note} Guard · amp=False, half=False)"
        display_gpu = gpu_name.strip()

    return HostHardwareProfile(
        os_name=os_name or f"{platform.system()} {platform.release()}".strip(),
        cpu_name=cpu_name.strip() or platform.machine() or "Unknown CPU",
        cpu_cores_logical=max(1, int(cpu_cores_logical)),
        ram_total_gb=round(max(0.5, float(ram_total_gb)), 2),
        has_cuda=has_cuda,
        gpu_name=display_gpu,
        gpu_short_name=_shorten_gpu_name(gpu_name),
        vram_gb=eff_vram,
        compute_capability=compute_capability if has_cuda else None,
        cuda_version=cuda_version if has_cuda else None,
        driver_version=driver_version if has_cuda else None,
        min_gpu_baseline=MIN_GPU_BASELINE,
        meets_min_gpu_spec=meets_min,
        supports_tensor_core_fp16=supports_tc,
        recommended_device=rec_device,
        recommended_amp=rec_amp,
        recommended_half=rec_half,
        recommended_batch_size=rec_batch,
        precision_badge=badge,
        precision_summary=summary,
    )


def _detect_ram_gb() -> float:
    """Read total physical RAM in GiB using stdlib OS APIs (zero extra dependencies)."""
    if os.name == "nt":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(float(stat.ullTotalPhys) / (1024.0**3), 2)
        except Exception:
            pass
    else:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return round((pages * page_size) / (1024.0**3), 2)
        except (AttributeError, OSError, ValueError):
            pass
    return 8.0


def _probe_cuda_gpu() -> tuple[str | None, float | None, tuple[int, int] | None, str | None, str | None]:
    """Probe NVIDIA GPU via `torch.cuda` first, falling back to read-only `nvidia-smi`."""
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(float(props.total_memory) / (1024.0**3), 2)
            cc = (int(props.major), int(props.minor))
            cuda_ver = getattr(torch.version, "cuda", None)
            return str(props.name), vram_gb, cc, str(cuda_ver) if cuda_ver else None, None
    except Exception:
        pass

    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 2:
                gpu_name = parts[0]
                vram_mb = float(parts[1])
                driver_ver = parts[2] if len(parts) >= 3 and parts[2] else None
                cc_tuple: tuple[int, int] | None = None
                if len(parts) >= 4 and "." in parts[3]:
                    maj, minor = parts[3].split(".", 1)
                    cc_tuple = (int(maj), int(minor))
                return gpu_name, round(vram_mb / 1024.0, 2), cc_tuple, None, driver_ver
    except Exception:
        pass

    return None, None, None, None, None


def detect_host_hardware(*, force_refresh: bool = False) -> HostHardwareProfile:
    """Detect and cache the active laptop/workstation CPU, RAM, GPU, and ML precision profile."""
    global _CACHED_PROFILE
    if _CACHED_PROFILE is not None and not force_refresh:
        return _CACHED_PROFILE

    cpu_name = platform.processor() or platform.machine() or "Unknown CPU"
    cpu_cores = os.cpu_count() or 1
    ram_gb = _detect_ram_gb()
    gpu_name, vram_gb, cc, cuda_ver, driver_ver = _probe_cuda_gpu()
    profile = build_hardware_profile(
        cpu_name=cpu_name,
        cpu_cores_logical=cpu_cores,
        ram_total_gb=ram_gb,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        compute_capability=cc,
        cuda_version=cuda_ver,
        driver_version=driver_ver,
    )
    _CACHED_PROFILE = profile
    return profile
