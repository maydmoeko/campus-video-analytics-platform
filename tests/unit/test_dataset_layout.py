"""Unit tests for campus-video-analytics-platform structure, dataset layout, and thesis metrics.

Verifies:
- [REQ-CVA-02]: Git hygiene (.gitignore), removal of root test.py, and populated pyproject.toml.
- [REQ-CVA-03]: Dataset hierarchy (data/raw -> data/interim -> data/datasets/campus6), deduplicated
  RTSP clips (22 unique clips), COCO-aligned data.yaml, and tracking_gt directory.
- [REQ-CVA-04]: Thesis evaluation formulas (Slide 31: Counting Accuracy, ID Switch Rate, MOTA, IDF1),
  E1-E4 experiment configs (Slide 28), and leakage-free session/clip dataset splitting.
"""

from pathlib import Path
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


class TestPlatformStructureAndDataset(unittest.TestCase):
    """[REQ-CVA-02, REQ-CVA-03, REQ-CVA-04] Platform structure, dataset layout, and evaluation tests."""

    def test_git_hygiene_and_root_cleanup(self) -> None:
        """[REQ-CVA-02] Verify .gitignore, pyproject.toml, and removal of root test.py."""
        gitignore = REPO_ROOT / ".gitignore"
        self.assertTrue(gitignore.exists(), ".gitignore must exist in platform repo")
        content = gitignore.read_text(encoding="utf-8")
        for pattern in (".env", "*.pt", "runs/", "data/raw/", "data/interim/", "*.mp4"):
            self.assertIn(pattern, content)

        root_test_py = REPO_ROOT / "test.py"
        self.assertFalse(root_test_py.exists(), "Root test.py must be deleted")

        pyproject = REPO_ROOT / "pyproject.toml"
        self.assertTrue(pyproject.exists())
        self.assertGreater(pyproject.stat().st_size, 100, "pyproject.toml must be populated")

    def test_dataset_hierarchy_and_data_yaml(self) -> None:
        """[REQ-CVA-03] Verify clean-clone campus6 dataset layout and COCO class order."""
        self.assertFalse(
            (REPO_ROOT / "data" / "datasets" / "raw").exists(),
            "raw/ must not sit inside data/datasets/",
        )
        # Untracked local `data/raw/video_records/` clips are verified separately
        # via `prepare_dataset.check_local_raw_assets` so clean CI clones stay deterministic.

        campus6_dir = REPO_ROOT / "data" / "datasets" / "campus6"
        self.assertTrue((campus6_dir / "images").is_dir())
        self.assertTrue((campus6_dir / "labels").is_dir())
        self.assertTrue((campus6_dir / "splits" / "train.txt").is_file())
        self.assertTrue((campus6_dir / "splits" / "val.txt").is_file())
        self.assertTrue((campus6_dir / "splits" / "test.txt").is_file())
        self.assertTrue((REPO_ROOT / "data" / "tracking_gt").is_dir())

        data_yaml = (campus6_dir / "data.yaml").read_text(encoding="utf-8")
        self.assertIn("path: data/datasets/campus6", data_yaml)
        self.assertIn("train: splits/train.txt", data_yaml)
        self.assertIn("val: splits/val.txt", data_yaml)
        self.assertIn("test: splits/test.txt", data_yaml)
        self.assertIn("names: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}", data_yaml)

    def test_evaluation_metrics_and_experiments(self) -> None:
        """[REQ-CVA-04] Verify Slide 31 evaluation metrics and Slide 28 E1-E4 experiment configs."""
        from video_analytics.evaluation import (
            compute_counting_accuracy,
            compute_id_switch_rate,
            compute_idf1,
            compute_mota,
        )

        # Slide 31: Counting Accuracy = (1 - |GT - Count| / GT) * 100
        self.assertAlmostEqual(compute_counting_accuracy(gt_count=100, system_count=95), 95.0)
        self.assertAlmostEqual(compute_counting_accuracy(gt_count=100, system_count=105), 95.0)

        # Slide 31: ID Switch Rate = IDSW / GT tracks * 100
        self.assertAlmostEqual(compute_id_switch_rate(id_switches=2, gt_tracks=50), 4.0)

        # Slide 31: MOTA = (1 - (FP + FN + IDSW) / GT) * 100
        self.assertAlmostEqual(compute_mota(fp=10, fn=20, idsw=5, gt=200), 82.5)

        # Slide 31: IDF1 = 2 * IDTP / (2 * IDTP + IDFP + IDFN) * 100
        self.assertAlmostEqual(compute_idf1(idtp=80, idfp=10, idfn=30), 80.0)

        for exp_name in ("E1_model_scale", "E2_tracking", "E3_counting", "E4_realtime"):
            cfg = REPO_ROOT / "experiments" / exp_name / "config.yaml"
            self.assertTrue(cfg.is_file(), f"Missing experiment config: {cfg}")
            self.assertGreater(cfg.stat().st_size, 50)

    def test_session_split_prevents_leakage_and_restricts_web_images(self) -> None:
        """[REQ-CVA-03, REQ-CVA-04] Verify session/clip splitter prevents leakage and keeps web_ in train only."""
        from prepare_dataset import assign_splits_by_group

        frames = [
            "data/datasets/campus6/images/gateA_20220517_clip01_f000001.jpg",
            "data/datasets/campus6/images/gateA_20220517_clip01_f000026.jpg",
            "data/datasets/campus6/images/gateA_20220517_clip02_f000001.jpg",
            "data/datasets/campus6/images/gateA_20220517_clip03_f000001.jpg",
            "data/datasets/campus6/images/gateA_20220517_clip04_f000001.jpg",
            "data/datasets/campus6/images/gateA_20220517_clip05_f000001.jpg",
            "data/datasets/campus6/images/web_bicycle_0001.jpg",
            "data/datasets/campus6/images/web_truck_0002.jpg",
        ]
        splits = assign_splits_by_group(frames)

        # Web images must only appear in train
        for web_img in ("data/datasets/campus6/images/web_bicycle_0001.jpg", "data/datasets/campus6/images/web_truck_0002.jpg"):
            self.assertIn(web_img, splits["train"])
            self.assertNotIn(web_img, splits["val"])
            self.assertNotIn(web_img, splits["test"])

        # Frames from the same clip (clip01) must never be split across train/val/test
        clip01_frames = {f for f in frames if "clip01" in f}
        splits_containing_clip01 = [
            name for name, items in splits.items() if clip01_frames.intersection(items)
        ]
        self.assertEqual(len(splits_containing_clip01), 1, "All frames from clip01 must stay in a single split")

    def test_req_rep_02_clean_clone_gitignore_placeholders_and_ci_least_privilege(self) -> None:
        """`[REQ-REP-02]` Materialize empty campus6 dirs via .gitkeep while keeping all media/labels ignored and CI least-privileged."""
        gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        for expected in (
            "data/datasets/**/images/*",
            "!data/datasets/**/images/.gitkeep",
            "data/datasets/**/labels/*",
            "!data/datasets/**/labels/.gitkeep",
        ):
            self.assertIn(expected, gitignore_text)
        self.assertNotIn("data/datasets/**/images/\n", gitignore_text)
        self.assertNotIn("data/datasets/**/labels/\n", gitignore_text)

        self.assertTrue((REPO_ROOT / "data" / "datasets" / "campus6" / "images" / ".gitkeep").is_file())
        self.assertTrue((REPO_ROOT / "data" / "datasets" / "campus6" / "labels" / ".gitkeep").is_file())

        # Unignore only .gitkeep placeholders so clean clones create images/ and labels/ dirs
        for keep_rel in (
            "data/datasets/campus6/images/.gitkeep",
            "data/datasets/campus6/labels/.gitkeep",
        ):
            res = subprocess.run(
                ["git", "check-ignore", "-q", keep_rel],
                cwd=str(REPO_ROOT),
                check=False,
            )
            self.assertNotEqual(res.returncode, 0, f"Placeholder must not be gitignored: {keep_rel}")

        # Negative security invariant: actual campus frames, nested subdirs, and labels stay strictly ignored
        for ignored_rel in (
            "data/datasets/campus6/images/sample.jpg",
            "data/datasets/campus6/images/nested/frame.png",
            "data/datasets/campus6/labels/sample.txt",
        ):
            res = subprocess.run(
                ["git", "check-ignore", "-q", ignored_rel],
                cwd=str(REPO_ROOT),
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"Campus media/label file must remain ignored: {ignored_rel}")

        tracked = subprocess.check_output(
            ["git", "ls-files", "data/"],
            cwd=str(REPO_ROOT),
            text=True,
        ).splitlines()
        forbidden_suffixes = {".jpg", ".jpeg", ".png", ".mp4", ".mov", ".avi", ".mkv", ".pt", ".onnx", ".engine", ".db", ".sqlite3"}
        for rel in tracked:
            self.assertNotIn(Path(rel).suffix.lower(), forbidden_suffixes, f"Forbidden asset tracked in git: {rel}")

        import yaml  # noqa: PLC0415

        ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
        ci_cfg = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
        self.assertEqual(ci_cfg.get("permissions"), {"contents": "read"})
        self.assertIn("git ls-files", ci_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

