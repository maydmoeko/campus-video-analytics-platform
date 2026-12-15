"""TDD integration tests for SPEC-017 Wave 3 (`[REQ-017-07]` & `[REQ-017-08]`).

Covers:
  * `[REQ-017-07]`: Mathematical WCAG 2.1 AA contrast verification (>=4.5:1) on light/dark tokens,
    global `:focus-visible` & `.cva-search-box:focus-within`, Skip-to-Content link, `aria-current="page"`,
    accessible Chart.js canvas attributes, and touch-target sizing.
  * `[REQ-017-08]`: WAI-ARIA Tabs (roving tabindex, arrow keys, `<div role="tablist">`, aligned DOM panel order),
    ARIA Tree (`role="treeitem"`, `aria-expanded`, preserved expand state without full rebuild on click, `?q=` search),
    Vault keyboard accessibility, and responsive mobile drawer with backdrop, Escape close, and dynamic topbar offset.
"""

from __future__ import annotations

from pathlib import Path
import re

import pytest

from tests.integration.test_ux_spec017_wave1 import _assert_page_a11y_clean, _login_admin
from tests.integration.test_ux_spec017_wave2 import wave2_app  # noqa: F401


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.strip().lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def _rel_lum(hex_color: str) -> float:
    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = _hex_to_rgb(hex_color)
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def _contrast_ratio(fg: str, bg: str) -> float:
    l1, l2 = _rel_lum(fg), _rel_lum(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _extract_css_block(css: str, header_prefix: str) -> str:
    idx = css.index(header_prefix)
    open_b = css.index("{", idx)
    close_b = css.index("}", open_b)
    return css[open_b + 1 : close_b]


def _extract_var(block: str, name: str) -> str:
    m = re.search(rf"{re.escape(name)}\s*:\s*(#[0-9a-fA-F]{{6}})", block)
    assert m is not None, f"Missing hex token {name}"
    return m.group(1)


class TestSpec017Wave3:
    """TDD verification for SPEC-017 Wave 3 (`[REQ-017-07]` & `[REQ-017-08]`)."""

    def test_req_017_07_wcag_aa_contrast_focus_rings_touch_targets_and_skip_link(
        self, wave2_app
    ) -> None:
        """`[REQ-017-07]` Verify >=4.5:1 WCAG AA contrast, global focus-visible, skip link, aria-current, and chart ARIA."""
        app, _ws = wave2_app
        client = app.test_client()
        _login_admin(client)

        css = client.get("/static/css/theme.css").get_data(as_text=True)
        light_block = _extract_css_block(css, '[data-bs-theme="light"]')
        dark_block = _extract_css_block(css, '[data-bs-theme="dark"]')

        peach_ratio = _contrast_ratio(_extract_var(light_block, "--cva-peach-fg"), _extract_var(light_block, "--cva-peach-bg"))
        mint_ratio = _contrast_ratio(_extract_var(light_block, "--cva-mint-fg"), _extract_var(light_block, "--cva-mint-bg"))
        muted_ratio = _contrast_ratio(_extract_var(light_block, "--cva-muted"), _extract_var(light_block, "--cva-shell-bg"))
        danger_dark_ratio = _contrast_ratio(_extract_var(dark_block, "--cva-danger-fg"), _extract_var(dark_block, "--cva-surface"))

        assert peach_ratio >= 4.5, f"Light peach contrast {peach_ratio:.2f}:1 < 4.5:1"
        assert mint_ratio >= 4.5, f"Light mint contrast {mint_ratio:.2f}:1 < 4.5:1"
        assert muted_ratio >= 4.5, f"Light muted on shell contrast {muted_ratio:.2f}:1 < 4.5:1"
        assert danger_dark_ratio >= 4.5, f"Dark danger contrast {danger_dark_ratio:.2f}:1 < 4.5:1"

        # Focus-visible and search box focus-within
        assert ":focus-visible" in css
        assert ".cva-search-box:focus-within" in css
        assert ".cva-skip-link" in css
        assert "min-height: 44px" in css

        # Skip-to-content and aria-current="page" on rendered pages
        ds_html = client.get("/dataset").get_data(as_text=True)
        _assert_page_a11y_clean(ds_html, "/dataset")
        assert 'href="#cvaWorkspace"' in ds_html
        assert 'aria-current="page"' in ds_html

        reports_html = client.get("/reports").get_data(as_text=True)
        _assert_page_a11y_clean(reports_html, "/reports")
        assert 'id="hourlyTrafficChart"' in reports_html
        assert 'role="img"' in reports_html
        assert 'aria-label="Hourly campus traffic' in reports_html

    def test_req_017_08_aria_tabs_tree_vault_keyboard_and_mobile_drawer(
        self, wave2_app
    ) -> None:
        """`[REQ-017-08]` Verify WAI-ARIA Tabs & Tree, Vault keyboard accessibility, and responsive mobile drawer."""
        app, _ws = wave2_app
        client = app.test_client()
        _login_admin(client)

        ds_html = client.get("/dataset").get_data(as_text=True)
        _assert_page_a11y_clean(ds_html, "/dataset")
        assert '<nav class="cva-underline-tabs" role="tablist"' not in ds_html
        assert '<div class="cva-underline-tabs" role="tablist"' in ds_html
        assert 'tabindex="0"' in ds_html and 'tabindex="-1"' in ds_html
        # DOM panel order must match visual tab order: overview -> explorer -> versions -> weather -> workflow
        assert ds_html.index('id="panel-overview"') < ds_html.index('id="panel-explorer"') < ds_html.index('id="panel-versions"')
        assert 'id="cvaSidebarBackdrop"' in ds_html

        vault_html = client.get("/vault").get_data(as_text=True)
        _assert_page_a11y_clean(vault_html, "/vault")
        assert 'id="vaultUploadInput"' in vault_html
        assert 'class="visually-hidden"' in vault_html
        assert 'aria-labelledby="vaultModalTitle"' in vault_html
        assert 'id="vaultFeedback" class="small cva-muted mb-2" role="status" aria-live="polite"' in vault_html
        assert 'aria-pressed="true"' in vault_html

        vault_js = client.get("/static/js/vault.js").get_data(as_text=True)
        assert 'role="button"' in vault_js and 'tabindex="0"' in vault_js
        assert "keydown" in vault_js

        dash_js = client.get("/static/js/dashboard.js").get_data(as_text=True)
        # Tabs arrow key navigation
        tabs_block = dash_js[dash_js.index("function bindWorkspaceTabs()"):dash_js.index("function bindMobileSidebarDrawer()")]
        assert "ArrowRight" in tabs_block and "ArrowLeft" in tabs_block
        assert "tabIndex" in tabs_block

        # Mobile drawer backdrop, Escape close, dynamic topbar height
        drawer_block = dash_js[dash_js.index("function bindMobileSidebarDrawer()"):dash_js.index("function initCustomSelects()")]
        assert "cvaSidebarBackdrop" in drawer_block
        assert "Escape" in drawer_block
        assert "getBoundingClientRect" in drawer_block

        # Dataset Explorer ARIA treeitem, preserved expanded folders, ?q= dir search, no renderTree() inside inspectNode()
        exp_block = dash_js[dash_js.index("function initDatasetExplorer()"):]
        assert 'role", "treeitem"' in exp_block or "role = \"treeitem\"" in exp_block or 'setAttribute("role", "treeitem")' in exp_block
        assert "aria-expanded" in exp_block
        assert 'qs.set("q"' in exp_block
        inspect_block = exp_block[exp_block.index("async function inspectNode"):exp_block.index("async function loadTree")]
        assert "renderTree();" not in inspect_block
