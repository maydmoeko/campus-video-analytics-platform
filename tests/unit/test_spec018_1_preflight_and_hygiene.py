"""SPEC-018.1 Wave 3 TDD Unit Tests: Pascal `sm_61` Preflight, `ADR-0005` Purge Boundary & Doc Sync (`[REQ-018.1-07..08]`)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from sqlalchemy import select

from video_analytics.common.config import EXPECTED_CAMPUS_CLASSES
from video_analytics.storage.models import EvaluationRun, HardwareConfig, ModelVersion
from video_analytics.storage.repositories import AnalyticsRepository
from video_analytics.storage.seeding import seed_seminar2_defaults
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    ensure_sqlite_schema_and_views,
    session_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_SQL_IMPORTS = frozenset({"select", "delete", "update", "insert", "func", "text"})


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def __getitem__(self, item: Any) -> _FakeTensor:
        return _FakeTensor(np.asarray(self._arr[item]))

    def item(self) -> float:
        return float(self._arr.item())


def _make_fake_torch(
    *,
    cuda_available: bool = True,
    device_name: str = "NVIDIA GeForce GTX 1080",
    major: int = 6,
    minor: int = 1,
    total_memory_gb: float = 8.0,
    cuda_version: str = "12.1",
    torch_version: str = "2.5.1+cu121",
    arch_list: list[str] | None = None,
    matmul_error: Exception | None = None,
) -> Any:
    def _ones(shape: tuple[int, ...], *, dtype: Any = None, device: str = "cpu") -> _FakeTensor:
        return _FakeTensor(np.ones(shape, dtype=np.float32))

    def _matmul(a: _FakeTensor, b: _FakeTensor) -> _FakeTensor:
        if matmul_error is not None:
            raise matmul_error
        return _FakeTensor(a._arr @ b._arr)

    props = SimpleNamespace(
        name=device_name,
        major=major,
        minor=minor,
        total_memory=int(total_memory_gb * (1024**3)),
    )
    cuda_ns = SimpleNamespace(
        is_available=lambda: cuda_available,
        device_count=lambda: 1 if cuda_available else 0,
        get_device_properties=lambda idx=0: props,
        get_arch_list=lambda: list(
            arch_list if arch_list is not None else ["sm_50", "sm_60", "sm_61", "sm_70", "sm_75", "sm_86"]
        ),
        synchronize=lambda device=None: None,
    )
    return SimpleNamespace(
        __version__=torch_version,
        version=SimpleNamespace(cuda=cuda_version),
        float32="float32",
        cuda=cuda_ns,
        ones=_ones,
        matmul=_matmul,
    )


class TestSpec0181Wave3PreflightAndHygiene:
    """Verify `[REQ-018.1-07]` and `[REQ-018.1-08]`."""

    def test_req_018_1_07_requirements_gpu_sm61_pins_and_preflight_smoke_check(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """`[REQ-018.1-07]` requirements-gpu.txt pins sm_61 cu121/cu126 profiles and scripts/preflight_cuda_sm61.py validates sm_61 + FP32 matmul + NVML."""
        gpu_req = (REPO_ROOT / "requirements-gpu.txt").read_text(encoding="utf-8")
        assert "cu121" in gpu_req
        assert "cu126" in gpu_req
        assert "cu128" in gpu_req
        assert "sm_61" in gpu_req
        assert "<2.8.0" in gpu_req
        assert "preflight_cuda_sm61.py" in gpu_req

        from scripts.preflight_cuda_sm61 import main as preflight_main
        from scripts.preflight_cuda_sm61 import run_cuda_sm61_preflight

        # 1. Mocked GTX 1080 Pascal sm_61 with compatible cu121 wheel & NVML telemetry -> PASS
        fake_torch_ok = _make_fake_torch(
            cuda_available=True,
            device_name="NVIDIA GeForce GTX 1080",
            major=6,
            minor=1,
            cuda_version="12.1",
            torch_version="2.5.1+cu121",
            arch_list=["sm_50", "sm_60", "sm_61", "sm_75", "sm_86"],
        )
        res_ok = run_cuda_sm61_preflight(
            torch_module=fake_torch_ok,
            nvml_sampler=lambda idx=0: {
                "backend": "nvml",
                "samples": 1,
                "gpu_util_mean_pct": 12.0,
                "vram_used_max_mb": 420.0,
                "vram_total_mb": 8192.0,
            },
            require_sm61=True,
        )
        assert res_ok["ok"] is True
        assert res_ok["compute_capability"] == "6.1"
        assert res_ok["arch_tag"] == "sm_61"
        assert res_ok["fp32_matmul_ok"] is True
        assert res_ok["nvml_telemetry"]["vram_total_mb"] == pytest.approx(8192.0)

        # 2. Mocked GTX 1080 with cu128 wheel missing sm_61 in arch_list -> FAIL cleanly with remediation
        fake_torch_cu128 = _make_fake_torch(
            cuda_available=True,
            device_name="NVIDIA GeForce GTX 1080",
            major=6,
            minor=1,
            cuda_version="12.8",
            torch_version="2.8.0+cu128",
            arch_list=["sm_70", "sm_75", "sm_80", "sm_86", "sm_90"],
            matmul_error=RuntimeError("CUDA error: no kernel image is available for execution on the device"),
        )
        res_bad_arch = run_cuda_sm61_preflight(
            torch_module=fake_torch_cu128,
            nvml_sampler=lambda idx=0: None,
        )
        assert res_bad_arch["ok"] is False
        assert "sm_61" in res_bad_arch["error"]
        assert "cu121" in res_bad_arch["remediation"] and "cu126" in res_bad_arch["remediation"]

        # 3. Mocked CPU-only host -> FAIL cleanly (exit code 1)
        fake_torch_cpu = _make_fake_torch(cuda_available=False)
        res_cpu = run_cuda_sm61_preflight(
            torch_module=fake_torch_cpu,
            nvml_sampler=lambda idx=0: None,
        )
        assert res_cpu["ok"] is False
        assert "cuda" in res_cpu["error"].lower()

        # 4. Mocked kernel execution failure even if arch_list looked non-empty -> FAIL cleanly
        fake_torch_kern = _make_fake_torch(
            cuda_available=True,
            matmul_error=RuntimeError("no kernel image is available for execution on the device"),
        )
        res_kern = run_cuda_sm61_preflight(
            torch_module=fake_torch_kern,
            nvml_sampler=lambda idx=0: None,
        )
        assert res_kern["ok"] is False
        assert res_kern["fp32_matmul_ok"] is False

        # 5. CLI entrypoint returns 0 on pass and 1 on failure and emits valid JSON
        rc_ok = preflight_main([], torch_module=fake_torch_ok, nvml_sampler=lambda idx=0: None)
        assert rc_ok == 0
        parsed_ok = json.loads(capsys.readouterr().out)
        assert parsed_ok["ok"] is True

        rc_fail = preflight_main([], torch_module=fake_torch_cpu, nvml_sampler=lambda idx=0: None)
        assert rc_fail == 1
        parsed_fail = json.loads(capsys.readouterr().out)
        assert parsed_fail["ok"] is False

    def test_req_018_1_08_purge_script_adr0005_repository_boundary_and_doc_sync(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-018.1-08]` purge_invalid_eval_runs.py routes all DB access via AnalyticsRepository and docs are synced."""
        purge_file = REPO_ROOT / "scripts" / "purge_invalid_eval_runs.py"
        tree = ast.parse(purge_file.read_text(encoding="utf-8"), filename=str(purge_file))
        violations: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("sqlalchemy"):
                imported = {alias.name for alias in node.names}
                bad = imported & FORBIDDEN_SQL_IMPORTS
                if bad:
                    violations.append(f"line {node.lineno}: imports {sorted(bad)} from {node.module}")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    node.func.attr in {"execute", "scalars", "scalar", "query", "get", "delete", "flush"}
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "session"
                ):
                    violations.append(f"line {node.lineno}: direct session.{node.func.attr}() call")

        assert violations == [], f"ADR-0005 violation in purge_invalid_eval_runs.py: {violations}"

        # Functional end-to-end check on isolated SQLite DB via AnalyticsRepository-backed purge
        from scripts.purge_invalid_eval_runs import (
            find_invalid_evaluation_runs,
            purge_invalid_evaluation_runs,
        )

        db_url = f"sqlite:///{(tmp_path / 'purge_adr0005.db').as_posix()}"
        engine = build_engine(db_url)
        ensure_sqlite_schema_and_views(engine)
        factory = build_session_factory(engine)
        try:
            with session_scope(factory) as session:
                seed_seminar2_defaults(session, repo_root=REPO_ROOT)
                repo = AnalyticsRepository(session)
                det_m = repo.find_latest_detector_by_name("yolov8s")
                assert det_m is not None
                det_id = int(det_m.model_id)

                bad_hw = repo.get_or_create_hardware_config(
                    gpu="NVIDIA GeForce GTX 1080",
                    os="Darwin 25.0.0",
                    opencv_version="4.10.0",
                )
                zero_cm = {
                    "labels": [*EXPECTED_CAMPUS_CLASSES.values(), "background"],
                    "matrix": [[0] * 7 for _ in range(7)],
                }
                bad_run = repo.record_evaluation_run(
                    experiment_code="E1",
                    detector_model_id=det_id,
                    clip_ref="eval/bad.mp4",
                    config_id=bad_hw.config_id,
                    map_50=1.0,
                    confusion_matrix_json=zero_cm,
                )
                repo.add_evaluation_class_metrics(
                    bad_run.run_id, [{"class_id": 0, "precision": 1.0, "recall": 1.0}]
                )
                repo.add_count_validations(
                    bad_run.run_id,
                    [{"class_id": 0, "direction": "IN", "manual_ground_truth_count": 5, "system_output_count": 5}],
                )
                bad_id = int(bad_run.run_id)
                bad_hw_id = int(bad_hw.config_id)

            with session_scope(factory) as session:
                found = find_invalid_evaluation_runs(session)
                assert [c["run_id"] for c in found] == [bad_id]

            dry = purge_invalid_evaluation_runs(factory, apply=False)
            assert dry["deleted_runs"] == 0 and dry["candidate_count"] == 1

            applied = purge_invalid_evaluation_runs(factory, apply=True)
            assert applied["deleted_runs"] == 1
            assert applied["deleted_hardware_configs"] == 1

            with session_scope(factory) as session:
                assert session.get(EvaluationRun, bad_id) is None
                assert session.get(HardwareConfig, bad_hw_id) is None
        finally:
            engine.dispose()

        # Verify docs sync (`SPEC-018.1`, `docs/index.md`, `CHANGELOG.md`, `README.md`)
        spec_doc = (
            REPO_ROOT / "docs" / "specs" / "018-1-eval-scientific-correctness-and-runner-hardening.md"
        )
        assert spec_doc.is_file(), f"Missing {spec_doc}"
        spec_text = spec_doc.read_text(encoding="utf-8")
        for req_id in (
            "[REQ-018.1-01]",
            "[REQ-018.1-02]",
            "[REQ-018.1-03]",
            "[REQ-018.1-04]",
            "[REQ-018.1-05]",
            "[REQ-018.1-06]",
            "[REQ-018.1-07]",
            "[REQ-018.1-08]",
        ):
            assert req_id in spec_text

        docs_index = (REPO_ROOT / "docs" / "index.md").read_text(encoding="utf-8")
        assert "SPEC-018.1" in docs_index
        assert "018-1-eval-scientific-correctness-and-runner-hardening.md" in docs_index
        assert "SPEC-018" in docs_index

        changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        assert "SPEC-018.1" in changelog
        assert "SPEC-018" in changelog

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        assert "preflight_cuda_sm61.py" in readme
        assert "run_icca_experiments.py" in readme

    def test_req_018_1_07_linux_cu121_sm60_binary_compat_ptx_and_negative_device_guard(
        self,
    ) -> None:
        """`[REQ-018.1-07]` Linux cu121/cu126 wheels with sm_60 SASS (no literal sm_61) MUST pass on GTX 1080 sm_61; incompatible majors and negative device indices fail cleanly."""
        from scripts.preflight_cuda_sm61 import (
            is_arch_supported_by_list,
            run_cuda_sm61_preflight,
        )

        # Official Linux PyTorch cu121/cu126 arch_list compiles sm_60 (binary forward-compatible with sm_61)
        linux_cu126_arches = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]
        assert is_arch_supported_by_list(6, 1, linux_cu126_arches) is True
        assert is_arch_supported_by_list(6, 1, ["compute_60"]) is True
        assert is_arch_supported_by_list(6, 1, ["sm_50", "sm_70", "sm_80", "sm_120"]) is False
        assert is_arch_supported_by_list(8, 9, linux_cu126_arches) is True

        fake_linux_gtx1080 = _make_fake_torch(
            cuda_available=True,
            device_name="NVIDIA GeForce GTX 1080",
            major=6,
            minor=1,
            cuda_version="12.6",
            torch_version="2.6.0+cu126",
            arch_list=linux_cu126_arches,
        )
        res_linux = run_cuda_sm61_preflight(
            torch_module=fake_linux_gtx1080,
            nvml_sampler=lambda idx=0: None,
            require_sm61=True,
        )
        assert res_linux["ok"] is True
        assert res_linux["sm61_supported_by_arch_list"] is True
        assert res_linux["arch_supported"] is True
        assert res_linux["fp32_matmul_ok"] is True

        # Negative device index fails cleanly instead of raising IndexError/ValueError
        res_neg = run_cuda_sm61_preflight(
            device_index=-1,
            torch_module=fake_linux_gtx1080,
            nvml_sampler=lambda idx=0: None,
        )
        assert res_neg["ok"] is False
        assert "not available" in (res_neg["error"] or "").lower()
