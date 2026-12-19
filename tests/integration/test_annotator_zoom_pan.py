"""TDD integration tests for Figma-style cursor-centered zoom & frame panning (`[REQ-ZNP-01]` – `[REQ-ZNP-04]`).

Covers:
  * `[REQ-ZNP-01]`: Hand tool button (`#panToolToggleBtn`) + `hand` SVG icon on `/data/annotation`,
    `MAX_ZOOM = 8`, `MIN_BOX_NORM = 0.004`, cursor-centered zoom math & `window.CVAAnnotatorViewport`
    test seam, zero-delta wheel guard, screen-proportional `hitTol` (without `Math.max(1, pt.scale)`),
    and transform-based label pill inverse scaling (`ctx.scale(invZ, invZ)`).
  * `[REQ-ZNP-02]`: Wheel panning contracts (`Shift + wheel` handling both `deltaX` and `deltaY`,
    vertical wheel pan when `zoomLevel > 1`, clamped pan bounds, pass-through at `100%` zoom).
  * `[REQ-ZNP-03]`: `.cva-action-pill.active` WCAG AA contrast tokens (`var(--cva-cta-bg)` /
    `var(--cva-cta-fg)`), Hand mode toggle (`#panToolToggleBtn`, `H`, `Space` hold + `window.blur`
    + `ev.repeat` `preventDefault`), `#cvaConfirmBackdrop` / `.cva-select-menu` modal guard, mode
    separation (pan never draws or mutates undo/dirty), and backend `POST /api/annotate/save`
    persistence of fine-grained zoomed boxes (`w, h >= 0.004`) + Undo/Redo viewport preservation.
  * `[REQ-ZNP-04]`: `applySelectFrame` (including `idx < 0` / out-of-range early return) resets
    `zoomLevel = 1`, `panX = 0`, `panY = 0`, `dragState = null`, `"100%"`, and `img.onload` clamps pan.
"""

from __future__ import annotations

import re

import pytest

from tests.integration.test_ux_spec017_wave1 import (
    _StrictA11yParser,
    _assert_page_a11y_clean,
    _login_admin,
    wave1_app,  # noqa: F401
)
from tests.integration.test_ux_spec017_wave3 import (
    _contrast_ratio,
    _extract_css_block,
    _extract_var,
)


def _extract_js_section(js: str, start_anchor: str, end_anchor: str) -> str:
    start_idx = js.index(start_anchor)
    end_idx = js.index(end_anchor, start_idx + len(start_anchor))
    return js[start_idx:end_idx]


class TestAnnotatorZoomPan:
    """Pure-Python TDD verification for `/data/annotation` zoom & pan (`[REQ-ZNP-01]` – `[REQ-ZNP-04]`)."""

    def test_req_znp_01_hand_tool_html_a11y_zoom_bounds_and_cursor_math(
        self, wave1_app
    ) -> None:
        """`[REQ-ZNP-01]` Hand tool button + icon a11y, MAX_ZOOM=8, MIN_BOX_NORM=0.004, cursor-centered zoom math, hitTol, and inverse-scaled labels."""
        app, _ws, _clip = wave1_app
        client = app.test_client()
        _login_admin(client)

        for route in ("/data/annotation", "/annotate"):
            resp = client.get(route)
            assert resp.status_code == 200
            html = resp.get_data(as_text=True)
            _assert_page_a11y_clean(html, route)

            parser = _StrictA11yParser()
            parser.feed(html)
            pan_btns = [
                (attrs, text)
                for attrs, text in parser.buttons
                if attrs.get("id") == "panToolToggleBtn"
            ]
            assert len(pan_btns) == 1, f"Expected #panToolToggleBtn on {route}"
            pan_attrs, pan_text = pan_btns[0]
            assert pan_attrs.get("type") == "button"
            assert pan_attrs.get("aria-pressed") == "false"
            assert "cva-action-pill" in (pan_attrs.get("class") or "").split()
            assert "hand" in (pan_attrs.get("aria-label") or "").lower()
            assert "hand" in pan_text.lower()

            # `#panToolToggleBtn` must render the dedicated `hand` SVG icon, never the fallback circle
            pan_match = re.search(
                r'<button[^>]*id="panToolToggleBtn"[^>]*>(.*?)</button>',
                html,
                re.DOTALL,
            )
            assert pan_match is not None
            assert "<svg" in pan_match.group(1)
            assert '<circle cx="12" cy="12" r="8"/>' not in pan_match.group(1)

        ann_js = client.get("/static/js/annotator.js").get_data(as_text=True)

        # Constants & fine-grained zoom precision floor
        assert "MAX_ZOOM = 8" in ann_js
        assert "MIN_ZOOM = 1" in ann_js
        assert "MIN_BOX_NORM = 0.004" in ann_js
        assert "TOOLBAR_ZOOM_STEP = 0.5" in ann_js
        assert "WHEEL_ZOOM_STEP = 0.25" in ann_js

        # Deterministic pure-math test seam for viewport calculations
        assert "CVAAnnotatorViewport" in ann_js
        for fn_name in ("clampPan", "zoomAtPoint", "pointerToWorld", "worldNormToCanvas"):
            assert fn_name in ann_js, f"Missing viewport helper {fn_name!r} in annotator.js"

        # Cursor-centered zoom math in setZoomLevel / zoomAtPoint
        assert "anchorRawX" in ann_js and "anchorRawY" in ann_js
        assert "Math.max(MIN_ZOOM, Math.min(MAX_ZOOM" in ann_js
        assert "zoomOutBtn.disabled" in ann_js
        assert "zoomInBtn.disabled" in ann_js

        # Zero-delta wheel guard so horizontal/zero Ctrl+wheel never zooms out
        wheel_block = _extract_js_section(
            ann_js,
            'canvas.addEventListener("wheel"',
            'canvas.addEventListener("pointerup"',
        )
        assert "ev.deltaY === 0" in wheel_block or "!ev.deltaY" in wheel_block

        # Screen-proportional handle hit tolerance (must NOT clamp pt.scale to >= 1)
        assert "Math.max(1, pt.scale)" not in ann_js
        assert "HANDLE_HIT_PX * touchBoost * pt.scale" in ann_js
        assert "HANDLE_HIT_PX * pt.scale" in ann_js

        # Transform-based inverse scaling for label pill so font stays crisp at 4x-8x zoom
        render_block = _extract_js_section(
            ann_js,
            "function renderCanvasEditor()",
            "function pointerToCanvasPx(",
        )
        assert "1 / zoomLevel" in render_block
        assert "ctx.scale(invZ, invZ)" in render_block
        assert 'ctx.font = "600 12px sans-serif"' in render_block

        # Preserve existing SPEC-017 Wave 1 slice boundary (`finishPointerDrag` -> `pointerup`)
        assert ann_js.index("function finishPointerDrag") < ann_js.index(
            'canvas.addEventListener("pointerup"'
        )

    def test_req_znp_02_figma_wheel_panning_and_bounds(self, wave1_app) -> None:
        """`[REQ-ZNP-02]` Wheel panning supports Shift+wheel (deltaX & deltaY), vertical pan when zoomed, clamped bounds, and 100% pass-through."""
        app, _ws, _clip = wave1_app
        client = app.test_client()
        _login_admin(client)

        ann_js = client.get("/static/js/annotator.js").get_data(as_text=True)
        wheel_block = _extract_js_section(
            ann_js,
            'canvas.addEventListener("wheel"',
            'canvas.addEventListener("pointerup"',
        )
        assert "{ passive: false }" in wheel_block

        # Cursor-centered Ctrl/Cmd + wheel zoom
        assert "ev.ctrlKey || ev.metaKey" in wheel_block
        assert "pointerToCanvasPx(ev)" in wheel_block
        assert "pt.rawX, pt.rawY" in wheel_block

        # Zoomed-in wheel panning: preventDefault only inside zoomed branch, normalize deltaMode, Shift+wheel both axes
        assert "zoomLevel > 1" in wheel_block
        assert "ev.deltaMode" in wheel_block
        assert "ev.shiftKey" in wheel_block
        assert "ev.deltaX" in wheel_block and "ev.deltaY" in wheel_block
        assert "Math.abs(dx) >= Math.abs(dy) ? dx : dy" in wheel_block
        assert "clampPan()" in wheel_block
        assert "renderCanvasEditor()" in wheel_block

        # Pass-through invariant: wheel handler returns before preventDefault when not Ctrl/Cmd and zoomLevel <= 1
        ctrl_idx = wheel_block.index("ev.ctrlKey || ev.metaKey")
        zoom_idx = wheel_block.index("zoomLevel > 1")
        assert wheel_block.count("ev.preventDefault()") == 2
        assert ctrl_idx < wheel_block.index("ev.preventDefault()") < zoom_idx

        # Pan clamp bounds [-W*(z-1), 0] x [-H*(z-1), 0]
        clamp_block = _extract_js_section(
            ann_js,
            "function clampPan(",
            "function setZoomLevel(",
        )
        assert "zoomLevel - 1" in clamp_block
        assert "Math.max(-max" in clamp_block and "Math.min(0" in clamp_block

    def test_req_znp_03_hand_draw_mode_separation_css_and_save_precision(
        self, wave1_app
    ) -> None:
        """`[REQ-ZNP-03]` .cva-action-pill.active contrast tokens, H/Space/button Hand mode, modal guards, pan/draw separation, and fine-box save + Undo/Redo."""
        app, _ws, clip_rel = wave1_app
        client = app.test_client()
        csrf = _login_admin(client)

        css = client.get("/static/css/theme.css").get_data(as_text=True)
        assert ".cva-action-pill.active" in css
        active_pill_block = _extract_css_block(css, ".cva-action-pill.active")
        assert "var(--cva-cta-bg)" in active_pill_block
        assert "var(--cva-cta-fg)" in active_pill_block

        for theme_sel in ('[data-bs-theme="light"]', '[data-bs-theme="dark"]'):
            block = _extract_css_block(css, theme_sel)
            ratio = _contrast_ratio(
                _extract_var(block, "--cva-cta-fg"),
                _extract_var(block, "--cva-cta-bg"),
            )
            assert ratio >= 4.5, f"{theme_sel} CTA contrast {ratio:.2f}:1 < 4.5:1"

        ann_js = client.get("/static/js/annotator.js").get_data(as_text=True)

        # Tool mode toggle + aria-pressed sync + Space hold + window.blur
        assert 'let toolMode = "draw"' in ann_js
        assert "function isHandModeActive()" in ann_js
        assert "function setToolMode(" in ann_js
        assert 'setAttribute("aria-pressed"' in ann_js
        assert 'ev.key.toLowerCase() === "h"' in ann_js
        assert 'window.addEventListener("blur"' in ann_js

        # Modal / select-menu / form-input shortcut guard
        assert "cvaConfirmBackdrop" in ann_js
        assert ".cva-select-menu" in ann_js
        assert "isContentEditable" in ann_js

        # Space hold works even at 100% zoom and prevents repeat scroll
        keydown_block = _extract_js_section(
            ann_js,
            'document.addEventListener("keydown"',
            'const extractForm = document.getElementById("extractFramesForm")',
        )
        assert 'ev.code === "Space"' in keydown_block
        assert "ev.code === \"Space\" && zoomLevel > 1" not in keydown_block
        assert "spacePanActive = true" in keydown_block
        assert "ev.preventDefault()" in keydown_block

        # Mode separation in pointerdown & pointermove: Hand mode pans and never mutates boxes/undo/dirty
        pdown_block = _extract_js_section(
            ann_js,
            'canvas.addEventListener("pointerdown"',
            'canvas.addEventListener("pointermove"',
        )
        pan_check_idx = pdown_block.index("isHandModeActive()")
        handle_check_idx = pdown_block.index("hitTestHandle(")
        box_check_idx = pdown_block.index("hitTestBoxIndex(")
        assert pan_check_idx < handle_check_idx < box_check_idx
        pan_branch = pdown_block[pan_check_idx:handle_check_idx]
        assert 'mode: "pan"' in pan_branch
        assert 'canvas.style.cursor = "grabbing"' in pan_branch
        assert "pushUndoSnapshot" not in pan_branch
        assert "markDirty" not in pan_branch

        # Fine-grained zoomed bounding-box floor (0.004) in draw & resize & cloneBoxes
        assert "Math.max(MIN_BOX_NORM" in ann_js
        assert ">= MIN_BOX_NORM" in ann_js
        assert "0.01" not in _extract_js_section(
            ann_js,
            "function rectNormToBox(",
            "function formatShortFrameLabel(",
        )

        # Undo/Redo must preserve zoom/pan state while re-rendering
        undo_block = _extract_js_section(
            ann_js,
            "function undoCanvasEdit()",
            "function clampPan(",
        )
        assert "zoomLevel = 1" not in undo_block
        assert "panX = 0" not in undo_block
        assert "renderCanvasEditor()" in undo_block

        # Backend persistence for fine-grained zoomed box (w=0.0045, h=0.0048 >= MIN_BOX_NORM)
        ext_resp = client.post(
            "/api/annotate/extract",
            json={"video_path": clip_rel, "sample_fps": 2.0, "condition": "day"},
            headers={"X-CSRF-Token": csrf},
        )
        assert ext_resp.status_code == 200
        image_name = ext_resp.get_json()["extracted_images"][0]

        fine_box = {"class_id": 0, "xc": 0.4215, "yc": 0.6125, "w": 0.0045, "h": 0.0048}
        save_resp = client.post(
            "/api/annotate/save",
            json={
                "image_name": image_name,
                "boxes": [fine_box],
                "condition": "day",
                "is_hard_negative": False,
            },
            headers={"X-CSRF-Token": csrf},
        )
        assert save_resp.status_code == 200
        saved_boxes = save_resp.get_json()["boxes"]
        assert len(saved_boxes) == 1
        assert saved_boxes[0]["w"] == pytest.approx(0.0045, abs=1e-4)
        assert saved_boxes[0]["h"] == pytest.approx(0.0048, abs=1e-4)

        frames_resp = client.get("/api/annotate/frames")
        assert frames_resp.status_code == 200
        matched = [f for f in frames_resp.get_json()["frames"] if f["image_name"] == image_name]
        assert len(matched) == 1
        assert len(matched[0]["boxes"]) == 1
        assert matched[0]["boxes"][0]["w"] == pytest.approx(0.0045, abs=1e-4)

    def test_req_znp_04_frame_switching_resets_viewport_and_img_onload_clamps(
        self, wave1_app
    ) -> None:
        """`[REQ-ZNP-04]` Frame switching (Save & Next, arrows, frame list, refresh, invalid idx) resets zoom/pan/dragState and img.onload clamps pan."""
        app, _ws, _clip = wave1_app
        client = app.test_client()
        _login_admin(client)

        ann_js = client.get("/static/js/annotator.js").get_data(as_text=True)

        apply_block = _extract_js_section(
            ann_js,
            "function applySelectFrame(idx)",
            "function selectFrame(idx, opts)",
        )
        # Early-return branch (idx < 0 || idx >= frames.length) and active branch must both reset dragState & viewport
        early_branch, active_branch = apply_block.split("activeFrameIdx = idx;", 1)
        assert "dragState = null" in early_branch
        assert "zoomLevel = 1" in early_branch or "resetViewportState(" in early_branch or "setZoomLevel(1)" in early_branch
        assert "dragState = null" in active_branch
        assert (
            ("zoomLevel = 1" in active_branch and "panX = 0" in active_branch and "panY = 0" in active_branch)
            or "resetViewportState(" in active_branch
        )

        # img.onload must clampPan() after updating canvas dimensions and before rendering
        onload_idx = active_branch.index("img.onload")
        onload_block = active_branch[onload_idx:]
        assert onload_block.index("clampPan()") < onload_block.index("renderCanvasEditor()")

        # Navigation actions all route through stepFrame / selectFrame / applySelectFrame
        save_block = _extract_js_section(
            ann_js,
            "async function saveCurrentFrame(opts)",
            "function renderFrameList()",
        )
        assert "if (options.advanceNext)" in save_block and "stepFrame(1)" in save_block
        assert "stepFrame(-1)" in ann_js and "stepFrame(1)" in ann_js
        assert "selectFrame(idx)" in ann_js
        assert "applySelectFrame(idx)" in ann_js
