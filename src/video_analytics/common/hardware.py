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
    cpu_short_name: str
    cpu_cores_logical: int
    ram_total_gb: float
    ram_installed_gb: float
    has_cuda: bool
    gpu_name: str
    gpu_short_name: str
    vram_gb: float | None
    display_gpu_name: str | None
    display_vram_gb: float | None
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
            "cpu_short_name": self.cpu_short_name,
            "cpu_cores_logical": self.cpu_cores_logical,
            "ram_total_gb": self.ram_total_gb,
            "ram_installed_gb": self.ram_installed_gb,
            "has_cuda": self.has_cuda,
            "gpu_name": self.gpu_name,
            "gpu_short_name": self.gpu_short_name,
            "vram_gb": self.vram_gb,
            "display_gpu_name": self.display_gpu_name,
            "display_vram_gb": self.display_vram_gb,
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


def _shorten_cpu_name(cpu_name: str | None) -> str:
    raw = str(cpu_name or "").strip()
    if not raw:
        return "CPU"
    cleaned = re.sub(r"\s+with\s+Radeon.*$", "", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+@\s+[0-9.]+\s*GHz.*$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^(?:AMD|Intel\(R\)\s+Core\(TM\)|Intel\s+Core)\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\(R\)|\(TM\)|CPU\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:24] or "CPU"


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
    ram_installed_gb: float | None = None,
    display_gpu_name: str | None = None,
    display_vram_gb: float | None = None,
) -> HostHardwareProfile:
    """Construct a validated `HostHardwareProfile` with precision and batch recommendations."""
    has_cuda = bool(gpu_name and gpu_name.strip())
    eff_vram = round(float(vram_gb), 2) if (has_cuda and vram_gb is not None) else None
    usable_ram = round(max(0.5, float(ram_total_gb)), 2)
    installed_ram = (
        round(max(usable_ram, float(ram_installed_gb)), 2)
        if ram_installed_gb is not None and float(ram_installed_gb) > 0
        else usable_ram
    )
    clean_disp_gpu = (
        display_gpu_name.strip()
        if isinstance(display_gpu_name, str) and display_gpu_name.strip()
        else (gpu_name.strip() if has_cuda and gpu_name else None)
    )
    clean_disp_vram = (
        round(float(display_vram_gb), 2)
        if display_vram_gb is not None and float(display_vram_gb) > 0
        else eff_vram
    )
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
        if clean_disp_gpu:
            igpu_tag = (
                f"{clean_disp_gpu} ({clean_disp_vram:g} GB non-CUDA iGPU)"
                if clean_disp_vram
                else f"{clean_disp_gpu} (non-CUDA)"
            )
            summary = f"CPU FP32 · Display: {igpu_tag} · Min CUDA GPU: {MIN_GPU_BASELINE}"
            display_gpu = f"CPU Only · Display: {igpu_tag}"
        else:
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

    clean_cpu = cpu_name.strip() or platform.machine() or "Unknown CPU"
    return HostHardwareProfile(
        os_name=os_name or f"{platform.system()} {platform.release()}".strip(),
        cpu_name=clean_cpu,
        cpu_short_name=_shorten_cpu_name(clean_cpu),
        cpu_cores_logical=max(1, int(cpu_cores_logical)),
        ram_total_gb=usable_ram,
        ram_installed_gb=installed_ram,
        has_cuda=has_cuda,
        gpu_name=display_gpu,
        gpu_short_name=_shorten_gpu_name(gpu_name) if has_cuda else _shorten_cpu_name(clean_cpu),
        vram_gb=eff_vram,
        display_gpu_name=clean_disp_gpu,
        display_vram_gb=clean_disp_vram,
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


def _detect_friendly_cpu_name() -> str:
    """Read friendly CPU model name via OS registry/procfs without spawning subprocesses."""
    if os.name == "nt":
        try:
            import winreg  # noqa: PLC0415

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as k:
                val, _ = winreg.QueryValueEx(k, "ProcessorNameString")
                if isinstance(val, str) and val.strip():
                    return val.strip()
        except Exception:
            pass
    else:
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.lower().startswith("model name") and ":" in line:
                        name = line.split(":", 1)[1].strip()
                        if name:
                            return name
        except OSError:
            pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def _detect_ram_gb() -> tuple[float, float]:
    """Return `(usable_ram_gb, installed_ram_gb)` using stdlib OS APIs (zero subprocesses)."""
    usable_gb = 8.0
    installed_gb = 8.0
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
                usable_gb = round(float(stat.ullTotalPhys) / (1024.0**3), 2)
                installed_gb = usable_gb
        except Exception:
            pass
        try:
            kb = ctypes.c_ulonglong(0)
            if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb)) and kb.value > 0:
                installed_gb = max(usable_gb, round(float(kb.value) / (1024.0**2), 2))
        except Exception:
            pass
        return usable_gb, installed_gb
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            usable_gb = round((pages * page_size) / (1024.0**3), 2)
            installed_gb = usable_gb
    except (AttributeError, OSError, ValueError):
        pass
    return usable_gb, installed_gb


def _probe_display_gpu_windows() -> tuple[str | None, float | None]:
    """Read primary display adapter name and dedicated VRAM from Windows Registry (< 1 ms)."""
    if os.name != "nt":
        return None, None
    try:
        import winreg  # noqa: PLC0415

        cls_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        for idx in range(8):
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, f"{cls_key}\\{idx:04d}") as gk:
                    desc, _ = winreg.QueryValueEx(gk, "DriverDesc")
                    if not isinstance(desc, str) or not desc.strip():
                        continue
                    vram_b: int | None = None
                    for vkey in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                        try:
                            val, _ = winreg.QueryValueEx(gk, vkey)
                            if isinstance(val, int) and val > 0:
                                vram_b = val
                                break
                            if isinstance(val, (bytes, bytearray)) and len(val) in (4, 8):
                                parsed = int.from_bytes(val, "little")
                                if parsed > 0:
                                    vram_b = parsed
                                    break
                        except OSError:
                            continue
                    vram_gb = round(float(vram_b) / (1024.0**3), 2) if vram_b else None
                    return desc.strip(), vram_gb
            except OSError:
                continue
    except Exception:
        pass
    return None, None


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

    cpu_name = _detect_friendly_cpu_name()
    cpu_cores = os.cpu_count() or 1
    ram_usable_gb, ram_installed_gb = _detect_ram_gb()
    gpu_name, vram_gb, cc, cuda_ver, driver_ver = _probe_cuda_gpu()
    disp_gpu, disp_vram = (None, None) if gpu_name else _probe_display_gpu_windows()
    profile = build_hardware_profile(
        cpu_name=cpu_name,
        cpu_cores_logical=cpu_cores,
        ram_total_gb=ram_usable_gb,
        ram_installed_gb=ram_installed_gb,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        compute_capability=cc,
        cuda_version=cuda_ver,
        driver_version=driver_ver,
        display_gpu_name=disp_gpu,
        display_vram_gb=disp_vram,
    )
    _CACHED_PROFILE = profile
    return profile


def _import_nvml() -> Any | None:
    """Import `pynvml` lazily without failing on CPU-only or non-NVML hosts (`[REQ-018.1-05]`)."""
    try:
        import pynvml  # type: ignore[import-not-found]  # noqa: PLC0415

        return pynvml
    except Exception:
        return None


class NvmlTelemetrySampler:
    """Optional NVML GPU utilization & VRAM sampler for `E4` real-time benchmarks (`[REQ-018.1-05]`).

    Gracefully becomes a no-op when CUDA or `pynvml` / `nvidia-ml-py` is absent.
    """

    def __init__(self, device_index: int = 0) -> None:
        self.device_index = int(device_index)
        self._nvml: Any | None = None
        self._handle: Any | None = None
        self._initialized = False
        self._gpu_utils: list[float] = []
        self._vram_used_mb: list[float] = []
        self._vram_total_mb: float | None = None

    def __enter__(self) -> NvmlTelemetrySampler:
        nvml = _import_nvml()
        if nvml is None:
            return self
        try:
            nvml.nvmlInit()
            self._initialized = True
            self._handle = nvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._nvml = nvml
        except Exception:
            if self._initialized:
                try:
                    nvml.nvmlShutdown()
                except Exception:
                    pass
            self._initialized = False
            self._nvml = None
            self._handle = None
        return self

    def __exit__(self, *exc: object) -> None:
        if self._initialized and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        self._initialized = False
        self._nvml = None
        self._handle = None

    def sample(self) -> None:
        """Capture one GPU utilization and VRAM sample if NVML is active."""
        if self._nvml is None or self._handle is None:
            return
        try:
            util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
            mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
            self._gpu_utils.append(float(util.gpu))
            self._vram_used_mb.append(float(mem.used) / (1024.0**2))
            self._vram_total_mb = float(mem.total) / (1024.0**2)
        except Exception:
            return

    def summarize(self) -> dict[str, Any] | None:
        """Return aggregated NVML GPU utilization & VRAM stats, or `None` if unavailable."""
        if not self._gpu_utils:
            return None
        sorted_u = sorted(self._gpu_utils)
        p95_idx = min(len(sorted_u) - 1, int(round(0.95 * (len(sorted_u) - 1))))
        return {
            "backend": "nvml",
            "samples": len(self._gpu_utils),
            "gpu_util_mean_pct": round(sum(self._gpu_utils) / len(self._gpu_utils), 2),
            "gpu_util_p95_pct": round(sorted_u[p95_idx], 2),
            "gpu_util_max_pct": round(max(self._gpu_utils), 2),
            "vram_used_max_mb": round(max(self._vram_used_mb), 1) if self._vram_used_mb else None,
            "vram_total_mb": round(self._vram_total_mb, 1) if self._vram_total_mb is not None else None,
        }


def sample_gpu_utilization_nvml(device_index: int = 0) -> dict[str, Any] | None:
    """Capture a single NVML GPU utilization / VRAM snapshot, returning `None` if unavailable."""
    with NvmlTelemetrySampler(device_index=device_index) as sampler:
        sampler.sample()
        return sampler.summarize()
