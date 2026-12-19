"""End-to-end integration & acceptance tests for Dataset Explorer Redesign (`[REQ-EXP-01]`..`[REQ-EXP-05]`).

Verifies:
  * `[REQ-EXP-01]`: Admin RBAC (`401` unauthenticated) and `GET /api/dataset/explorer/tree`
    folder-only response (`folders_only=1` default never emits `"kind": "file"` nodes across
    310+ labels, 310+ images, and 22+ videos; `folders_only=0` escape hatch; recursive counts).
  * `[REQ-EXP-02]`: `GET /api/dataset/explorer/inspect` pagination, out-of-range page clamping,
    `sort` (`name_asc`, `name_desc`, `size_desc`, `type_asc`) in both directories and
    `virtual://splits/*`, `parent_path` confinement, `breadcrumbs`, `thumb_url`, active `images/`
    slice hydration, and `400`/`404` error handling without leaking secrets/paths.
  * `[REQ-EXP-03]`: `GET /api/dataset/explorer/thumb` JPEG caching for images & videos, width
    clamping `[64, 640]`, `.svg` sandbox CSP + `nosniff`, and `400`/`404`/`422` statuses.
  * `[REQ-EXP-04]`: `GET /data/datasets` & `/dataset` SSR HTML & `explorer.css` contracts
    (Back/Forward/Up, breadcrumb + editable path form + error banner, List/Compact/Grid switcher,
    `.form-select` sort/per-page controls, WCAG a11y cleanliness, and zero regressions to
    `#panel-overview`, `#panel-versions`, `#panel-weather`, `#panel-workflow`).
  * `[REQ-EXP-05]`: `dashboard.js` syntax validity, Wave-3 test invariants, and behavioral Node VM
    verification of history (Back/Forward/Up), `localStorage` view persistence, editable path
    transactional error handling, and scoped keyboard navigation (`Arrow*`, `Enter`, `Backspace`,
    `Escape`, `Ctrl+L`).
"""

from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess
import textwrap

import cv2
import numpy as np
import pytest
from sqlalchemy import text

from seed_db import seed_seminar2_defaults
from tests.conftest import extract_csrf_token
from tests.integration.test_ux_spec017_wave1 import _assert_page_a11y_clean
from video_analytics.dashboard import create_app
from video_analytics.dashboard.auth import ensure_user
from video_analytics.storage.models import Base, COUNT_VALIDATIONS_VIEW_SQL
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    session_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _ExplorerDomParser(HTMLParser):
    """Collect element attributes, `<select>` classes, and section markers from SSR HTML."""

    def __init__(self) -> None:
        super().__init__()
        self.by_id: dict[str, tuple[str, dict[str, str]]] = {}
        self.selects: list[dict[str, str]] = []
        self.links_href: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        amap = {k.lower(): (v or "") for k, v in attrs}
        t = tag.lower()
        if amap.get("id"):
            self.by_id[amap["id"]] = (t, amap)
        if t == "select":
            self.selects.append(amap)
        if t == "link" and amap.get("href"):
            self.links_href.append(amap["href"])


def _write_clip(dst: Path, *, fps: float = 15.0, frames: int = 8) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (320, 180))
    assert writer.isOpened()
    try:
        for i in range(frames):
            img = np.full((180, 320, 3), 65 + i * 12, dtype=np.uint8)
            cv2.rectangle(img, (25 + i * 10, 45), (95 + i * 10, 125), (30, 180, 230), -1)
            writer.write(img)
    finally:
        writer.release()


def _login(client, username: str, password: str) -> str:
    page = client.get("/login")
    assert page.status_code == 200
    csrf = extract_csrf_token(page.get_data(as_text=True))
    resp = client.post(
        "/login",
        data={"username": username, "password": password, "csrf_token": csrf},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    return extract_csrf_token(resp.get_data(as_text=True))


def _iter_tree_nodes(nodes: list[dict]) -> list[dict]:
    out: list[dict] = []
    stack = list(nodes)
    while stack:
        node = stack.pop(0)
        out.append(node)
        children = node.get("children") or []
        if children:
            stack = list(children) + stack
    return out


@pytest.fixture()
def explorer_e2e_env(tmp_path: Path):
    ws = tmp_path / "ws"
    shutil.copytree(REPO_ROOT / "configs", ws / "configs")
    (ws / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data" / "README.md", ws / "data" / "README.md")
    (ws / ".env").write_text(
        "CAMERA_RTSP_PASSWORD=ExplorerE2ESecret!99\n", encoding="utf-8"
    )

    ds_dir = ws / "data" / "datasets" / "campus6"
    (ds_dir / "images").mkdir(parents=True, exist_ok=True)
    (ds_dir / "labels").mkdir(parents=True, exist_ok=True)
    (ds_dir / "splits").mkdir(parents=True, exist_ok=True)
    (ds_dir / "data.yaml").write_text(
        "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\n"
        "test: splits/test.txt\nnames: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
        encoding="utf-8",
    )

    # 312 images + 310 labels + SVG plot + corrupt image
    train_rows: list[str] = []
    val_rows: list[str] = []
    meta_frames: dict[str, dict] = {}
    for i in range(312):
        stem = f"gateA_20220517_c01_day_f{i:06d}"
        img_p = ds_dir / "images" / f"{stem}.jpg"
        arr = np.full((90, 160, 3), (i * 17) % 240, dtype=np.uint8)
        cv2.rectangle(arr, (20, 20), (80, 70), (20, 200, 100), -1)
        cv2.imwrite(str(img_p), arr, [int(cv2.IMWRITE_JPEG_QUALITY), 70 + (i % 25)])
        if i < 310:
            (ds_dir / "labels" / f"{stem}.txt").write_text(
                "2 0.500000 0.500000 0.250000 0.250000\n", encoding="utf-8"
            )
        rel = f"data/datasets/campus6/images/{stem}.jpg"
        if i < 150:
            train_rows.append(rel)
            meta_frames[f"{stem}.jpg"] = {"condition": "day", "label_source": "human", "reviewed": True}
        elif i < 200:
            val_rows.append(rel)
            meta_frames[f"{stem}.jpg"] = {"condition": "day", "label_source": "human", "reviewed": True}

    (ds_dir / "splits" / "train.txt").write_text("\n".join(train_rows) + "\n", encoding="utf-8")
    (ds_dir / "splits" / "val.txt").write_text("\n".join(val_rows) + "\n", encoding="utf-8")
    (ds_dir / "splits" / "test.txt").write_text("", encoding="utf-8")
    (ds_dir / "annotations_meta.json").write_text(
        json.dumps({"frames": meta_frames}), encoding="utf-8"
    )
    (ds_dir / "images" / "corrupt_frame.jpg").write_bytes(b"corrupt-jpeg-bytes")

    # 24 video clips under video_records/2022-05-17_pm/ + 1 corrupt clip
    vid_dir = ws / "data" / "datasets" / "video_records" / "2022-05-17_pm"
    long_clip_name = "vlc-record-2022-05-17-16h57m24s-rtsp___192.168.10.2_554_cam_realmonitor-.mp4"
    _write_clip(vid_dir / long_clip_name, fps=20.0, frames=12)
    for idx in range(1, 24):
        shutil.copy2(
            vid_dir / long_clip_name,
            vid_dir / f"vlc-record-2022-05-17-17h{idx:02d}m00s-cam.mp4",
        )
    (vid_dir / "corrupt_clip.mp4").write_bytes(b"")

    # Models + training SVG/PNG + tracking_gt + snapshots
    run_dir = ws / "models" / "training" / "run_01"
    run_dir.mkdir(parents=True, exist_ok=True)
    plot_img = np.full((480, 800, 3), 235, dtype=np.uint8)
    cv2.line(plot_img, (40, 420), (760, 80), (20, 120, 220), 4)
    cv2.imwrite(str(run_dir / "results.png"), plot_img)
    (run_dir / "architecture.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80">'
        '<rect width="120" height="80" fill="#0ea5e9"/></svg>',
        encoding="utf-8",
    )
    (ws / "models" / "weights").mkdir(parents=True, exist_ok=True)
    (ws / "models" / "weights" / "yolov8s.pt").write_bytes(b"weights-stub")
    (ws / "data" / "tracking_gt").mkdir(parents=True, exist_ok=True)
    (ws / "data" / "tracking_gt" / "seq01_gt.txt").write_text("1,1,10,20,30,40,1,2,1\n", encoding="utf-8")
    (ws / "data" / "datasets" / ".snapshots" / "snap001").mkdir(parents=True, exist_ok=True)

    db_url = f"sqlite:///{(tmp_path / 'explorer_e2e.db').as_posix()}"
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text(COUNT_VALIDATIONS_VIEW_SQL))
    factory = build_session_factory(engine)
    with session_scope(factory) as session:
        seed_seminar2_defaults(session, repo_root=ws)
        ensure_user(
            session,
            username="exp_admin",
            email="exp_admin@ucsy.local",
            password_plaintext="ExplorerAdmin!2026",
            role_name="Admin",
        )

    app = create_app(
        {
            "TESTING": True,
            "UI_PROFILE": "seminar2",
            "DATABASE_URL": db_url,
            "REPO_ROOT": str(ws),
        }
    )
    try:
        yield app, ws, f"data/datasets/video_records/2022-05-17_pm/{long_clip_name}"
    finally:
        app.extensions["service_container"].shutdown()
        engine.dispose()


class TestDatasetExplorerRedesignE2E:
    """Black-box integration & acceptance tests for `[REQ-EXP-01]`..`[REQ-EXP-05]`."""

    def test_req_exp_01_02_03_auth_gating_and_api_contracts(self, explorer_e2e_env) -> None:
        """`[REQ-EXP-01..03]` Unauthenticated 401 gating, folder-only tree, paginated/sorted inspect, and confined thumbnails."""
        app, ws, long_clip_rel = explorer_e2e_env

        # 1. Strict 401 unauthenticated RBAC gating across all Explorer API endpoints
        unauth = app.test_client()
        for ep in (
            "/api/dataset/explorer/tree",
            "/api/dataset/explorer/inspect?path=data/datasets/campus6",
            f"/api/dataset/explorer/thumb?path={long_clip_rel}",
            f"/api/dataset/explorer/media?path={long_clip_rel}",
        ):
            assert unauth.get(ep).status_code == 401, f"Expected 401 on {ep}"

        client = app.test_client()
        _login(client, "exp_admin", "ExplorerAdmin!2026")

        # 2. Folder-only tree by default (never renders 310+ labels or 24+ videos inline)
        tree_resp = client.get("/api/dataset/explorer/tree")
        assert tree_resp.status_code == 200
        tree_json = tree_resp.get_json()
        assert "ExplorerE2ESecret!99" not in str(tree_json)
        all_nodes = _iter_tree_nodes(tree_json["roots"])
        assert [n for n in all_nodes if n.get("kind") == "file"] == []

        ds_root = next(r for r in tree_json["roots"] if r["key"] == "dataset")
        lbl_node = next(c for c in ds_root["children"] if c["name"] == "labels")
        assert lbl_node["item_count"] == 310
        assert lbl_node["total_bytes"] > 0

        # folders_only=0 escape hatch still works
        legacy_resp = client.get("/api/dataset/explorer/tree?folders_only=0")
        assert legacy_resp.status_code == 200
        legacy_nodes = _iter_tree_nodes(legacy_resp.get_json()["roots"])
        assert any(n.get("kind") == "file" for n in legacy_nodes)

        # 3. Inspect large directories with pagination, clamping, sorting, breadcrumbs, parent_path, and hydration
        lbl_p2 = client.get(
            "/api/dataset/explorer/inspect?path=data/datasets/campus6/labels&page=999&per_page=48&sort=name_desc"
        )
        assert lbl_p2.status_code == 200
        lbl_json = lbl_p2.get_json()
        assert lbl_json["sort"] == "name_desc"
        assert lbl_json["total"] == 310
        assert lbl_json["total_pages"] == 7  # ceil(310 / 48)
        assert lbl_json["page"] == 7  # clamped
        assert len(lbl_json["items"]) == 310 - 6 * 48
        assert lbl_json["parent_path"] == "data/datasets/campus6"
        assert lbl_json["breadcrumbs"][-1] == {
            "label": "labels",
            "path": "data/datasets/campus6/labels",
            "clickable": True,
        }

        img_p1 = client.get(
            "/api/dataset/explorer/inspect?path=data/datasets/campus6/images&page=1&per_page=48&sort=name_asc"
        )
        assert img_p1.status_code == 200
        img_json = img_p1.get_json()
        assert img_json["total"] == 313  # 312 valid + 1 corrupt
        assert len(img_json["items"]) == 48
        assert all(it["thumb_url"].startswith("/api/dataset/explorer/thumb?path=") for it in img_json["items"])
        assert all("box_count" in it and "has_label_file" in it for it in img_json["items"])

        # Virtual split sort + page clamp + null parent_path
        vs_resp = client.get(
            "/api/dataset/explorer/inspect?virtual_split=train&page=999&per_page=48&sort=size_desc"
        )
        assert vs_resp.status_code == 200
        vs_json = vs_resp.get_json()
        assert vs_json["sort"] == "size_desc"
        assert vs_json["total"] == 150
        assert vs_json["total_pages"] == 4
        assert vs_json["page"] == 4
        assert vs_json["parent_path"] is None
        assert vs_json["breadcrumbs"][0]["clickable"] is False
        assert vs_json["breadcrumbs"][1] == {
            "label": "train/",
            "path": "virtual://splits/train",
            "clickable": True,
        }

        # Invalid & missing paths -> deterministic 400 / 404 without path/secret leaks
        for evil in (".env", "../.env", "configs/db.yaml", "src/video_analytics/cli.py"):
            bad = client.get(f"/api/dataset/explorer/inspect?path={evil}")
            assert bad.status_code == 400
            body = bad.get_data(as_text=True)
            assert "ExplorerE2ESecret!99" not in body
            assert str(ws) not in body

        missing = client.get("/api/dataset/explorer/inspect?path=data/datasets/campus6/images/missing_file.jpg")
        assert missing.status_code == 404
        assert str(ws) not in missing.get_data(as_text=True)

        # 4. Confined Explorer Thumbnails (image, video, SVG CSP+nosniff, 400/404/422)
        img_thumb = client.get("/api/dataset/explorer/thumb?path=models/training/run_01/results.png&w=2000")
        assert img_thumb.status_code == 200
        assert img_thumb.mimetype == "image/jpeg"
        assert img_thumb.data[:2] == b"\xff\xd8"
        assert "private" in (img_thumb.headers.get("Cache-Control") or "").lower()
        decoded_img = cv2.imdecode(np.frombuffer(img_thumb.data, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded_img is not None and decoded_img.shape[1] == 640

        vid_thumb = client.get(f"/api/dataset/explorer/thumb?path={long_clip_rel}&w=320")
        assert vid_thumb.status_code == 200
        assert vid_thumb.mimetype == "image/jpeg"
        assert vid_thumb.data[:2] == b"\xff\xd8"

        svg_thumb = client.get("/api/dataset/explorer/thumb?path=models/training/run_01/architecture.svg")
        assert svg_thumb.status_code == 200
        assert svg_thumb.mimetype == "image/svg+xml"
        assert "sandbox" in (svg_thumb.headers.get("Content-Security-Policy") or "").lower()
        assert (svg_thumb.headers.get("X-Content-Type-Options") or "").lower() == "nosniff"
        assert "private" in (svg_thumb.headers.get("Cache-Control") or "").lower()

        svg_media = client.get("/api/dataset/explorer/media?path=models/training/run_01/architecture.svg")
        assert svg_media.status_code == 200
        assert svg_media.mimetype == "image/svg+xml"
        assert "sandbox" in (svg_media.headers.get("Content-Security-Policy") or "").lower()
        assert (svg_media.headers.get("X-Content-Type-Options") or "").lower() == "nosniff"

        for bad_thumb in ("../.env", "configs/model.yaml", "data/datasets/campus6/data.yaml"):
            r_bad = client.get(f"/api/dataset/explorer/thumb?path={bad_thumb}")
            assert r_bad.status_code == 400
            assert str(ws) not in r_bad.get_data(as_text=True)

        r_miss = client.get("/api/dataset/explorer/thumb?path=data/datasets/campus6/images/does_not_exist.jpg")
        assert r_miss.status_code == 404

        for corrupt_rel in (
            "data/datasets/campus6/images/corrupt_frame.jpg",
            "data/datasets/video_records/2022-05-17_pm/corrupt_clip.mp4",
        ):
            r_corrupt = client.get(f"/api/dataset/explorer/thumb?path={corrupt_rel}")
            assert r_corrupt.status_code == 422, f"Expected 422 for corrupt media {corrupt_rel}, got {r_corrupt.status_code}"
            assert str(ws) not in r_corrupt.get_data(as_text=True)

    def test_req_exp_04_ssr_html_a11y_explorer_css_and_zero_other_tab_regressions(
        self, explorer_e2e_env
    ) -> None:
        """`[REQ-EXP-04]` Verify `/data/datasets` SSR controls, `explorer.css`, WCAG a11y, and zero regressions to other Dataset Studio tabs."""
        app, _ws, _clip = explorer_e2e_env
        client = app.test_client()
        _login(client, "exp_admin", "ExplorerAdmin!2026")

        for route in ("/data/datasets", "/dataset"):
            resp = client.get(route)
            assert resp.status_code == 200
            html = resp.get_data(as_text=True)
            _assert_page_a11y_clean(html, route)
            assert "cdn.jsdelivr.net" not in html

            parser = _ExplorerDomParser()
            parser.feed(html)

            # explorer.css loaded via extra_head
            assert any("/static/css/explorer.css" in href for href in parser.links_href), (
                f"Expected explorer.css link on {route}"
            )

            # Tab order & all 5 Dataset Studio tabs remain intact
            assert (
                html.index('id="panel-overview"')
                < html.index('id="panel-explorer"')
                < html.index('id="panel-versions"')
                < html.index('id="panel-weather"')
                < html.index('id="panel-workflow"')
            )
            assert '<div class="cva-underline-tabs" role="tablist"' in html

            # Other 4 Dataset Studio tabs untouched
            for preserved_id in (
                "m1ReadinessCockpit",
                "m1BlockerList",
                "m1LightingInventory",
                "db-datasets-card",
                "createDatasetForm",
                "version-registry",
                "three-cautions",
                "menus-reference",
            ):
                assert preserved_id in parser.by_id, f"Preserved tab element #{preserved_id} missing on {route}"
            assert "Anti-Leakage Weather Split Guarantee" in html

            # Required legacy + redesigned #panel-explorer DOM IDs & attributes
            for req_id in (
                "panel-explorer",
                "refreshDatasetExplorerBtn",
                "datasetExplorerSearchInput",
                "datasetExplorerTree",
                "datasetExplorerBreadcrumb",
                "datasetExplorerKindBadge",
                "datasetExplorerInspector",
                "expNavBackBtn",
                "expNavForwardBtn",
                "expNavUpBtn",
                "expPathEditToggleBtn",
                "expPathEditForm",
                "expPathInput",
                "expPathErrorBanner",
                "expViewListBtn",
                "expViewCompactBtn",
                "expViewGridBtn",
                "expDirFilterInput",
                "expDirFilterClearBtn",
                "expDirSortSelect",
                "expDirPerPageSelect",
            ):
                assert req_id in parser.by_id, f"Missing #{req_id} in #panel-explorer on {route}"

            # Back/Forward/Up start disabled; edit form & error banner start hidden (d-none)
            for nav_id in ("expNavBackBtn", "expNavForwardBtn", "expNavUpBtn"):
                _tag, attrs = parser.by_id[nav_id]
                assert "disabled" in attrs, f"#{nav_id} should start disabled"
            assert "d-none" in parser.by_id["expPathEditForm"][1].get("class", "").split()
            err_attrs = parser.by_id["expPathErrorBanner"][1]
            assert "d-none" in err_attrs.get("class", "").split()
            assert err_attrs.get("role") == "alert"

            # View mode buttons carry data-view-mode and aria-pressed
            for btn_id, mode in (
                ("expViewListBtn", "list"),
                ("expViewCompactBtn", "compact"),
                ("expViewGridBtn", "grid"),
            ):
                _tag, attrs = parser.by_id[btn_id]
                assert attrs.get("data-view-mode") == mode
                assert attrs.get("aria-pressed") in {"true", "false"}

            # Every <select> has .form-select (Wave-2/UI-05 invariant) & sort/per-page options exist
            for sel_attrs in parser.selects:
                assert "form-select" in (sel_attrs.get("class") or "").split()
            for opt_val in ("name_asc", "name_desc", "size_desc", "type_asc"):
                assert f'value="{opt_val}"' in html
            for per_val in ("24", "48", "96", "120"):
                assert f'value="{per_val}"' in html
            assert re.search(
                r'<select[^>]*id="expDirPerPageSelect"[^>]*>.*?<option[^>]*value="48"[^>]*selected',
                html,
                re.DOTALL,
            )

        # explorer.css served cleanly with light/dark theme tokens & overflow protection
        exp_css_resp = client.get("/static/css/explorer.css")
        assert exp_css_resp.status_code == 200
        exp_css = exp_css_resp.get_data(as_text=True)
        assert ".cva-exp-" in exp_css
        assert "--cva-" in exp_css
        assert "text-overflow: ellipsis" in exp_css

    def test_req_exp_05_dashboard_js_syntax_wave3_invariants_and_behavior(
        self, explorer_e2e_env
    ) -> None:
        """`[REQ-EXP-05]` Verify `dashboard.js` syntax, Wave-3 invariants, and runtime Back/Forward/Up/Path/View/Keyboard behavior."""
        app, _ws, _clip = explorer_e2e_env
        client = app.test_client()
        _login(client, "exp_admin", "ExplorerAdmin!2026")

        dash_js = client.get("/static/js/dashboard.js").get_data(as_text=True)
        exp_block = dash_js[dash_js.index("function initDatasetExplorer()"):]

        # Wave-3 structural invariants
        assert 'setAttribute("role", "treeitem")' in exp_block
        assert "aria-expanded" in exp_block
        assert 'qs.set("q"' in exp_block
        inspect_block = exp_block[
            exp_block.index("async function inspectNode") : exp_block.index("async function loadTree")
        ]
        assert "renderTree();" not in inspect_block

        # SPEC.md behavioral & security markers
        for token in (
            "AbortController",
            "AbortError",
            "cva-explorer-view-mode",
            "localStorage",
            "escHtml",
            "safeRelUrl",
            "expPathErrorBanner",
            "ArrowDown",
            "ArrowUp",
            "ArrowLeft",
            "ArrowRight",
            "Backspace",
            "Escape",
            "Enter",
        ):
            assert token in exp_block, f"Missing {token!r} in initDatasetExplorer()"

        node_bin = shutil.which("node")
        if not node_bin:
            pytest.skip("Node.js not installed in environment; structural JS assertions passed.")

        js_file = REPO_ROOT / "src" / "video_analytics" / "dashboard" / "static" / "js" / "dashboard.js"
        syntax_chk = subprocess.run(
            [node_bin, "--check", str(js_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert syntax_chk.returncode == 0, f"JS syntax error: {syntax_chk.stderr}"

        # Runtime behavioral test of initDatasetExplorer() in isolated Node VM with DOM + fetch mocks
        harness = textwrap.dedent(
            """
            const assert = require("assert");
            const fs = require("fs");
            const vm = require("vm");

            const src = fs.readFileSync(process.argv[1], "utf8");
            const escStart = src.indexOf("function escHtml(");
            const escEnd = src.indexOf("function fmtUtc(");
            const expStart = src.indexOf("function initDatasetExplorer()");
            const expEnd = src.indexOf('document.addEventListener("DOMContentLoaded"');
            assert(escStart >= 0 && escEnd > escStart && expStart > escEnd && expEnd > expStart);
            const snippet = src.slice(escStart, escEnd) + "\\n" + src.slice(expStart, expEnd) + "\\ninitDatasetExplorer();";

            class ClassList {
              constructor(el) { this.el = el; this._set = new Set(); }
              _syncFromAttr(val) { this._set = new Set(String(val || "").split(/\\s+/).filter(Boolean)); }
              _syncToAttr() { this.el.attrs["class"] = Array.from(this._set).join(" "); }
              add(...cls) { cls.forEach((c) => c && this._set.add(c)); this._syncToAttr(); }
              remove(...cls) { cls.forEach((c) => this._set.delete(c)); this._syncToAttr(); }
              toggle(c, force) {
                const has = this._set.has(c);
                const next = force === undefined ? !has : Boolean(force);
                if (next) this._set.add(c); else this._set.delete(c);
                this._syncToAttr();
                return next;
              }
              contains(c) { return this._set.has(c); }
            }

            const SELF_CLOSING = new Set(["input", "img", "br", "hr", "meta", "link"]);
            function decodeAttr(s) {
              return String(s).replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&");
            }

            class FakeElement {
              constructor(tagName) {
                this.tagName = String(tagName || "div").toUpperCase();
                this.attrs = {};
                this.dataset = {};
                this.style = {};
                this.children = [];
                this.parentNode = null;
                this.listeners = {};
                this.classList = new ClassList(this);
                this._text = "";
                this._value = "";
                this.disabled = false;
                this.scrollTop = 0;
                this.clientWidth = 900;
                this.naturalWidth = 640;
                this.naturalHeight = 360;
                this.complete = true;
                this.isContentEditable = false;
              }
              get offsetParent() { return this.classList.contains("d-none") ? null : rootDoc; }
              select() {}
              get id() { return this.attrs.id || ""; }
              set id(v) { this.attrs.id = String(v); }
              get className() { return this.attrs["class"] || ""; }
              set className(v) { this.classList._syncFromAttr(v); this.classList._syncToAttr(); }
              get value() { return this._value; }
              set value(v) { this._value = String(v == null ? "" : v); }
              get textContent() {
                if (this.children.length === 0) return this._text;
                return this._text + this.children.map((c) => c.textContent).join("");
              }
              set textContent(v) { this.children = []; this._text = String(v == null ? "" : v); }
              get innerHTML() { return this.textContent; }
              set innerHTML(html) {
                this.children = [];
                this._text = "";
                parseInto(String(html || ""), this);
              }
              setAttribute(k, v) {
                const key = String(k).toLowerCase();
                if (key === "disabled") this.disabled = true;
                if (key === "class") this.className = v;
                else if (key === "value") this.value = v;
                else this.attrs[key] = String(v);
                if (key.startsWith("data-")) {
                  const camel = key.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
                  this.dataset[camel] = String(v);
                }
              }
              getAttribute(k) {
                const key = String(k).toLowerCase();
                if (key === "class") return this.className;
                if (key === "value") return this.value;
                return Object.prototype.hasOwnProperty.call(this.attrs, key) ? this.attrs[key] : null;
              }
              hasAttribute(k) {
                const key = String(k).toLowerCase();
                if (key === "disabled") return Boolean(this.disabled);
                return Object.prototype.hasOwnProperty.call(this.attrs, key);
              }
              removeAttribute(k) {
                const key = String(k).toLowerCase();
                if (key === "disabled") this.disabled = false;
                delete this.attrs[key];
              }
              appendChild(ch) { ch.parentNode = this; this.children.push(ch); return ch; }
              replaceChild(newCh, oldCh) {
                const i = this.children.indexOf(oldCh);
                if (i >= 0) {
                  newCh.parentNode = this;
                  this.children[i] = newCh;
                  oldCh.parentNode = null;
                }
                return oldCh;
              }
              removeChild(ch) {
                const i = this.children.indexOf(ch);
                if (i >= 0) { this.children.splice(i, 1); ch.parentNode = null; }
              }
              addEventListener(type, fn) {
                (this.listeners[type] = this.listeners[type] || []).push(fn);
              }
              dispatchEvent(ev) {
                ev.target = ev.target || this;
                ev.currentTarget = this;
                ev.preventDefault = ev.preventDefault || (() => { ev.defaultPrevented = true; });
                ev.stopPropagation = ev.stopPropagation || (() => { ev._stopped = true; });
                let cur = this;
                while (cur) {
                  const list = cur.listeners[ev.type] || [];
                  for (const fn of list) fn.call(cur, ev);
                  if (ev._stopped) break;
                  cur = cur.parentNode;
                }
                if (!ev._stopped && docListeners[ev.type]) {
                  for (const fn of docListeners[ev.type]) fn.call(documentStub, ev);
                }
                return !ev.defaultPrevented;
              }
              click() {
                if (this.disabled) return;
                return this.dispatchEvent({ type: "click" });
              }
              focus() { documentStub.activeElement = this; }
              blur() { if (documentStub.activeElement === this) documentStub.activeElement = documentStub.body; }
              scrollIntoView() {}
              getBoundingClientRect() { return { top: 0, left: 0, width: 800, height: 600, bottom: 600, right: 800 }; }
              getContext() {
                return { clearRect() {}, strokeRect() {}, fillRect() {}, fillText() {} };
              }
              contains(other) {
                let c = other;
                while (c) { if (c === this) return true; c = c.parentNode; }
                return false;
              }
              matches(sel) {
                return sel.split(",").map((s) => s.trim()).some((part) => {
                  if (!part) return false;
                  if (part.startsWith("#")) return this.id === part.slice(1);
                  if (part.startsWith(".")) return this.classList.contains(part.slice(1));
                  const attrM = part.match(/^([a-z0-9]*)\\[([^=\\]]+)(?:="([^"]*)")?\\]$/i);
                  if (attrM) {
                    if (attrM[1] && this.tagName !== attrM[1].toUpperCase()) return false;
                    const val = this.getAttribute(attrM[2]);
                    return attrM[3] !== undefined ? val === attrM[3] : val !== null;
                  }
                  if (part.includes(".")) {
                    const [t, ...cls] = part.split(".");
                    if (t && this.tagName !== t.toUpperCase()) return false;
                    return cls.every((c) => this.classList.contains(c));
                  }
                  return this.tagName === part.toUpperCase();
                });
              }
              closest(sel) {
                let c = this;
                while (c) { if (c.matches(sel)) return c; c = c.parentNode; }
                return null;
              }
              querySelectorAll(sel) {
                const out = [];
                const parts = sel.trim().split(/\\s+/);
                const last = parts[parts.length - 1];
                const walk = (node) => {
                  for (const ch of node.children) {
                    if (ch.matches(last)) out.push(ch);
                    walk(ch);
                  }
                };
                walk(this);
                return out;
              }
              querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
            }

            function parseInto(html, root) {
              const stack = [root];
              const re = /<(\\/?)([a-zA-Z0-9-]+)([^>]*)>|([^<]+)/g;
              let m;
              while ((m = re.exec(html)) !== null) {
                if (m[4]) {
                  stack[stack.length - 1]._text += decodeAttr(m[4]);
                } else if (m[1]) {
                  if (stack.length > 1) stack.pop();
                } else {
                  const tag = m[2].toLowerCase();
                  const el = new FakeElement(tag);
                  const attrRe = /([a-zA-Z0-9:-]+)(?:\\s*=\\s*"([^"]*)"|\\s*=\\s*'([^']*)')?/g;
                  let am;
                  while ((am = attrRe.exec(m[3])) !== null) {
                    const ak = am[1].toLowerCase();
                    const av = am[2] !== undefined ? am[2] : (am[3] !== undefined ? am[3] : "");
                    el.setAttribute(ak, decodeAttr(av));
                  }
                  stack[stack.length - 1].appendChild(el);
                  if (!SELF_CLOSING.has(tag) && !m[3].trim().endsWith("/")) {
                    stack.push(el);
                  }
                }
              }
            }

            const docListeners = {};
            const winListeners = {};
            const rootDoc = new FakeElement("body");
            const documentStub = {
              body: rootDoc,
              documentElement: new FakeElement("html"),
              activeElement: rootDoc,
              createElement: (t) => new FakeElement(t),
              getElementById(id) {
                const walk = (n) => {
                  for (const ch of n.children) {
                    if (ch.id === id) return ch;
                    const found = walk(ch);
                    if (found) return found;
                  }
                  return null;
                };
                return walk(rootDoc);
              },
              querySelector: (sel) => rootDoc.querySelector(sel),
              querySelectorAll: (sel) => rootDoc.querySelectorAll(sel),
              addEventListener: (t, fn) => { (docListeners[t] = docListeners[t] || []).push(fn); },
            };

            rootDoc.innerHTML = `
              <section id="panel-explorer" role="tabpanel">
                <button type="button" id="refreshDatasetExplorerBtn">Refresh</button>
                <input id="datasetExplorerSearchInput" type="search" />
                <div id="datasetExplorerTree" role="tree"></div>
                <button type="button" id="expNavBackBtn" disabled></button>
                <button type="button" id="expNavForwardBtn" disabled></button>
                <button type="button" id="expNavUpBtn" disabled></button>
                <nav id="datasetExplorerBreadcrumb"></nav>
                <button type="button" id="expPathEditToggleBtn"></button>
                <form id="expPathEditForm" class="d-none">
                  <input id="expPathInput" type="text" />
                  <button type="submit" id="expPathGoBtn">Go</button>
                  <button type="button" id="expPathCancelBtn">Cancel</button>
                </form>
                <div id="expPathErrorBanner" class="d-none" role="alert"></div>
                <span id="datasetExplorerKindBadge">Explorer</span>
                <div class="cva-exp-toolbar d-none">
                  <button type="button" id="expViewListBtn" data-view-mode="list" aria-pressed="true">List</button>
                  <button type="button" id="expViewCompactBtn" data-view-mode="compact" aria-pressed="false">Compact</button>
                  <button type="button" id="expViewGridBtn" data-view-mode="grid" aria-pressed="false">Grid</button>
                  <input id="expDirFilterInput" type="search" />
                  <button type="button" id="expDirFilterClearBtn">Clear</button>
                  <select id="expDirSortSelect" class="form-select"><option value="name_asc">Name</option><option value="size_desc">Size</option></select>
                  <select id="expDirPerPageSelect" class="form-select"><option value="24">24</option><option value="48" selected>48</option></select>
                </div>
                <div id="datasetExplorerInspector"></div>
              </section>
            `;
            documentStub.getElementById("expDirSortSelect").value = "name_asc";
            documentStub.getElementById("expDirPerPageSelect").value = "48";

            const storageMap = new Map();
            const localStorageStub = {
              getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
              setItem: (k, v) => storageMap.set(String(k), String(v)),
              removeItem: (k) => storageMap.delete(k),
            };

            const fetchLog = [];
            async function fetchStub(url) {
              fetchLog.push(url);
              if (url.startsWith("/api/dataset/explorer/tree")) {
                return {
                  ok: true,
                  status: 200,
                  json: async () => ({
                    active_dataset_path: "data/datasets/campus6",
                    roots: [
                      {
                        key: "raw",
                        label: "Raw Video Recordings",
                        path: "data/datasets/video_records",
                        kind: "directory_group",
                        item_count: 24,
                        total_bytes: 24000,
                        children: [
                          {
                            name: "2022-05-17_pm",
                            path: "data/datasets/video_records/2022-05-17_pm",
                            kind: "directory",
                            item_count: 24,
                            total_bytes: 24000,
                            children: [],
                          },
                        ],
                      },
                    ],
                  }),
                };
              }
              const parsed = new URL("http://localhost" + url);
              const path = parsed.searchParams.get("path") || "";
              if (path === ".env" || path.includes("invalid")) {
                return {
                  ok: false,
                  status: 400,
                  json: async () => ({ error: "Invalid or disallowed Dataset Explorer path." }),
                };
              }
              if (path === "data/datasets/video_records/2022-05-17_pm") {
                return {
                  ok: true,
                  status: 200,
                  json: async () => ({
                    kind: "directory",
                    preview_kind: "directory",
                    name: "2022-05-17_pm",
                    path,
                    parent_path: "data/datasets/video_records",
                    breadcrumbs: [
                      { label: "data", path: null, clickable: false },
                      { label: "datasets", path: null, clickable: false },
                      { label: "video_records", path: "data/datasets/video_records", clickable: true },
                      { label: "2022-05-17_pm", path, clickable: true },
                    ],
                    total: 2,
                    total_items: 2,
                    page: 1,
                    per_page: 48,
                    total_pages: 1,
                    sort: parsed.searchParams.get("sort") || "name_asc",
                    items: [
                      {
                        name: "clip_01.mp4",
                        path: "data/datasets/video_records/2022-05-17_pm/clip_01.mp4",
                        kind: "file",
                        preview_kind: "video",
                        size_bytes: 1024,
                        thumb_url: "/api/dataset/explorer/thumb?path=data/datasets/video_records/2022-05-17_pm/clip_01.mp4",
                      },
                      {
                        name: "clip_02.mp4",
                        path: "data/datasets/video_records/2022-05-17_pm/clip_02.mp4",
                        kind: "file",
                        preview_kind: "video",
                        size_bytes: 2048,
                        thumb_url: "/api/dataset/explorer/thumb?path=data/datasets/video_records/2022-05-17_pm/clip_02.mp4",
                      },
                    ],
                  }),
                };
              }
              if (path === "data/datasets/video_records") {
                return {
                  ok: true,
                  status: 200,
                  json: async () => ({
                    kind: "directory",
                    preview_kind: "directory",
                    name: "video_records",
                    path,
                    parent_path: null,
                    breadcrumbs: [{ label: "video_records", path, clickable: true }],
                    total: 1,
                    total_items: 1,
                    page: 1,
                    per_page: 48,
                    total_pages: 1,
                    sort: "name_asc",
                    items: [
                      {
                        name: "2022-05-17_pm",
                        path: "data/datasets/video_records/2022-05-17_pm",
                        kind: "directory",
                        preview_kind: "directory",
                        item_count: 24,
                        size_bytes: 0,
                      },
                    ],
                  }),
                };
              }
              if (path.endsWith(".mp4")) {
                return {
                  ok: true,
                  status: 200,
                  json: async () => ({
                    kind: "file",
                    preview_kind: "video",
                    name: path.split("/").pop(),
                    path,
                    parent_path: "data/datasets/video_records/2022-05-17_pm",
                    breadcrumbs: [
                      { label: "2022-05-17_pm", path: "data/datasets/video_records/2022-05-17_pm", clickable: true },
                      { label: path.split("/").pop(), path, clickable: true },
                    ],
                    size_bytes: 1024,
                    video_meta: { width: 640, height: 360, fps: 20, duration_s: 2.0, frame_count: 40 },
                    media_url: "/api/dataset/explorer/media?path=" + encodeURIComponent(path),
                  }),
                };
              }
              return { ok: false, status: 404, json: async () => ({ error: "Not found" }) };
            }

            const tick = () => new Promise((r) => setTimeout(r, 15));

            (async () => {
              const ctx = vm.createContext({
                document: documentStub,
                window: {
                  addEventListener: (t, fn) => { (winListeners[t] = winListeners[t] || []).push(fn); },
                  dispatchEvent: () => {},
                  location: { hash: "#panel-explorer" },
                  getComputedStyle: () => ({ gridTemplateColumns: "1fr 1fr" }),
                },
                localStorage: localStorageStub,
                fetch: fetchStub,
                URLSearchParams,
                AbortController,
                cvaToast: () => {},
                setTimeout,
                clearTimeout,
                requestAnimationFrame: (cb) => cb(),
              });
              ctx.window.localStorage = localStorageStub;

              vm.runInContext(snippet, ctx);
              await tick();

              // 1. Tree loaded with zero inline files
              const treeNodes = documentStub.getElementById("datasetExplorerTree").querySelectorAll('[role="treeitem"]');
              assert(treeNodes.length >= 2, "Expected treeitem buttons");

              // 2. View mode switcher persists in localStorage
              const gridBtn = documentStub.getElementById("expViewGridBtn");
              gridBtn.click();
              assert.strictEqual(localStorageStub.getItem("cva-explorer-view-mode"), "grid");
              assert.strictEqual(gridBtn.getAttribute("aria-pressed"), "true");

              // 3. Navigate into 2022-05-17_pm folder
              const pmBtn = treeNodes.find((b) => b.getAttribute("data-node-path") === "data/datasets/video_records/2022-05-17_pm");
              assert(pmBtn, "Expected 2022-05-17_pm tree node");
              pmBtn.click();
              await tick();

              const backBtn = documentStub.getElementById("expNavBackBtn");
              const fwdBtn = documentStub.getElementById("expNavForwardBtn");
              const upBtn = documentStub.getElementById("expNavUpBtn");
              assert.strictEqual(backBtn.disabled, true);
              assert.strictEqual(fwdBtn.disabled, true);
              assert.strictEqual(upBtn.disabled, false);

              // 4. Open clip_01.mp4 -> pushes history, enables Back
              const items = documentStub.getElementById("datasetExplorerInspector").querySelectorAll("[data-item-path]");
              assert(items.length === 2, "Expected 2 items in directory");
              items[0].click();
              await tick();
              assert.strictEqual(backBtn.disabled, false);
              assert.strictEqual(fwdBtn.disabled, true);

              // 5. Backspace or Back returns to folder and enables Forward
              backBtn.click();
              await tick();
              assert.strictEqual(backBtn.disabled, true);
              assert.strictEqual(fwdBtn.disabled, false);

              // 6. Forward returns to clip_01.mp4
              fwdBtn.click();
              await tick();
              assert.strictEqual(backBtn.disabled, false);
              assert.strictEqual(fwdBtn.disabled, true);

              // 7. Up navigates to parent_path (video_records)
              upBtn.click();
              await tick();
              assert(documentStub.getElementById("datasetExplorerKindBadge").textContent.includes("DIR"));

              // 8. Editable path invalid entry -> transactional error banner, preserves active state & history
              const editBtn = documentStub.getElementById("expPathEditToggleBtn");
              const editForm = documentStub.getElementById("expPathEditForm");
              const pathInput = documentStub.getElementById("expPathInput");
              const errBanner = documentStub.getElementById("expPathErrorBanner");
              editBtn.click();
              assert(!editForm.classList.contains("d-none"), "Path edit form should open");
              pathInput.value = ".env";
              editForm.dispatchEvent({ type: "submit" });
              await tick();
              assert(!errBanner.classList.contains("d-none"), "Error banner must appear on invalid path");
              assert(!editForm.classList.contains("d-none"), "Edit form must stay open on invalid path");
              // Inspector still holds directory items (non-destructive)
              assert(documentStub.getElementById("datasetExplorerInspector").querySelectorAll("[data-item-path]").length >= 1);

              // 9. Escape closes edit form
              pathInput.dispatchEvent({ type: "keydown", key: "Escape" });
              assert(editForm.classList.contains("d-none"), "Escape must close path edit form");

              // 10. Ctrl+L opens path edit form when focus is not in input
              const panelEl = documentStub.getElementById("panel-explorer");
              documentStub.activeElement = panelEl;
              panelEl.dispatchEvent({ type: "keydown", key: "l", ctrlKey: true });
              assert(!editForm.classList.contains("d-none"), "Ctrl+L must open path edit form");
              pathInput.dispatchEvent({ type: "keydown", key: "Escape" });

              // 11. List view thumb fallback (cva-exp-row-thumb -> cva-exp-row-icon) & keyboard nav (ArrowDown -> Enter -> Backspace focus restore)
              pmBtn.click();
              await tick();
              documentStub.getElementById("expViewListBtn").click();
              const browserList = documentStub.getElementById("expBrowserList");
              assert(browserList, "Expected #expBrowserList in directory view");
              const rowThumb = browserList.querySelector(".cva-exp-row-thumb");
              assert(rowThumb, "Expected .cva-exp-row-thumb in List view");
              const beforeThumbs = browserList.querySelectorAll(".cva-exp-row-thumb").length;
              rowThumb.dispatchEvent({ type: "error" });
              assert.strictEqual(rowThumb.parentNode, null, "Errored row thumb must be detached");
              assert.strictEqual(
                browserList.querySelectorAll(".cva-exp-row-thumb").length,
                beforeThumbs - 1,
                "Errored row thumb must be replaced",
              );
              assert(browserList.querySelector(".cva-exp-row-icon"), "Errored row thumb must swap to .cva-exp-row-icon");

              const listItems = browserList.querySelectorAll("[data-item-path]");
              assert(listItems.length >= 2, "Expected >= 2 browser list items");
              listItems[0].focus();
              listItems[0].dispatchEvent({ type: "keydown", key: "ArrowDown" });
              assert.strictEqual(documentStub.activeElement, listItems[1], "ArrowDown must advance focus to next item");
              listItems[1].dispatchEvent({ type: "keydown", key: "Enter" });
              await tick();
              assert(documentStub.getElementById("datasetExplorerKindBadge").textContent.includes("VIDEO"));
              panelEl.dispatchEvent({ type: "keydown", key: "Backspace" });
              await tick();
              assert(documentStub.getElementById("datasetExplorerKindBadge").textContent.includes("DIR"));
              assert.strictEqual(
                documentStub.activeElement && documentStub.activeElement.getAttribute("data-item-path"),
                "data/datasets/video_records/2022-05-17_pm/clip_02.mp4",
                "Backspace must restore keyboard focus to the selected .js-exp-item"
              );

              console.log("NODE_EXPLORER_BEHAVIOR_OK");
            })().catch((err) => {
              console.error(err);
              process.exit(1);
            });
            """
        )

        proc = subprocess.run(
            [node_bin, "-e", harness, str(js_file)],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        assert proc.returncode == 0, f"Node behavioral check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert "NODE_EXPLORER_BEHAVIOR_OK" in proc.stdout
