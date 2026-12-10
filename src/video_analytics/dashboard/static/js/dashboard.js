/* Bright-White Minimalist + Dual Dark Theme, '/' Sidebar Filter, Live Poller & Soft Pastel Charts */
(function () {
  "use strict";

  const THEME_STORAGE_KEY = "cva-theme";

  function getActiveTheme() {
    return document.documentElement.getAttribute("data-bs-theme") === "dark" ? "dark" : "light";
  }

  function applyTheme(theme, persist) {
    const normalized = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-bs-theme", normalized);
    if (persist) {
      try {
        localStorage.setItem(THEME_STORAGE_KEY, normalized);
      } catch (_err) {
        /* ignore storage quota errors */
      }
    }
    const btn = document.getElementById("themeToggleBtn");
    if (btn) {
      btn.textContent = normalized === "dark" ? "Light mode" : "Dark mode";
      btn.setAttribute("aria-label", "Switch to " + (normalized === "dark" ? "light" : "dark") + " mode");
    }
    window.dispatchEvent(new CustomEvent("cva:themechange", { detail: { theme: normalized } }));
  }

  function getCsrfToken() {
    const meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute("content") : "";
  }

  function escHtml(val) {
    return String(val == null ? "" : val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtUtc(isoStr) {
    return String(isoStr || "").replace("T", " ").slice(0, 19);
  }

  async function postJson(url, payload) {
    const resp = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-CSRF-Token": getCsrfToken(),
      },
      body: JSON.stringify(payload || {}),
    });
    const data = await resp.json().catch(() => ({}));
    return { ok: resp.ok, status: resp.status, data };
  }

  function bindThemeToggle() {
    applyTheme(getActiveTheme(), false);
    const btn = document.getElementById("themeToggleBtn");
    if (!btn) return;
    btn.addEventListener("click", function () {
      const next = getActiveTheme() === "dark" ? "light" : "dark";
      applyTheme(next, true);
    });
  }

  function bindSidebarSearch() {
    const searchInput = document.getElementById("sidebarSearchInput");
    if (!searchInput) return;

    const navItems = Array.from(document.querySelectorAll("#cvaSidebar [data-nav-item]"));

    document.addEventListener("keydown", function (ev) {
      if (ev.key !== "/" || ev.ctrlKey || ev.metaKey || ev.altKey) return;
      const tag = (document.activeElement && document.activeElement.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      ev.preventDefault();
      searchInput.focus();
    });

    searchInput.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape") {
        searchInput.value = "";
        navItems.forEach((el) => {
          el.style.display = "";
        });
        searchInput.blur();
      }
    });

    searchInput.addEventListener("input", function () {
      const q = searchInput.value.trim().toLowerCase();
      navItems.forEach((el) => {
        const text = (el.getAttribute("data-nav-keywords") || el.textContent || "").toLowerCase();
        el.style.display = !q || text.includes(q) ? "" : "none";
      });
    });
  }

  function computeContainViewport(cw, ch, vw, vh) {
    const safeCw = Math.max(1, Number(cw) || 1);
    const safeCh = Math.max(1, Number(ch) || 1);
    const safeVw = Math.max(1, Number(vw) || 1280);
    const safeVh = Math.max(1, Number(vh) || 720);
    const scale = Math.min(safeCw / safeVw, safeCh / safeVh);
    const drawnW = safeVw * scale;
    const drawnH = safeVh * scale;
    const offsetX = (safeCw - drawnW) * 0.5;
    const offsetY = (safeCh - drawnH) * 0.5;
    return { scale, offsetX, offsetY, drawnW, drawnH, vw: safeVw, vh: safeVh };
  }

  function startLivePolling() {
    const liveRoot = document.getElementById("liveTelemetryRoot");
    if (!liveRoot) return;

    const initEl = document.getElementById("liveMonitorInitialData");
    const initData = initEl ? JSON.parse(initEl.textContent || "{}") : {};

    const pauseBtn = document.getElementById("toggleStreamPauseBtn");
    const fsBtn = document.getElementById("toggleFullscreenBtn");
    const streamImg = document.getElementById("liveStreamImg");
    const pausedOverlay = document.getElementById("streamPausedOverlay");
    const lineCanvas = document.getElementById("countingLineCanvas");
    const lineEditorBar = document.getElementById("countingLineEditorBar");
    const toggleLineBtn = document.getElementById("toggleLineEditorBtn");
    const closeLineBtn = document.getElementById("closeLineEditorBtn");
    const toggleAddCamBtn = document.getElementById("toggleAddCameraBtn");
    const addCamPanel = document.getElementById("addMonitorCameraPanel");
    const regCamForm = document.getElementById("registerMonitorCameraForm");
    const optionGrid = document.getElementById("liveOptionCamerasGrid");
    const srcInput = document.getElementById("videoSourceInput");
    const camIdInput = document.getElementById("selectedCameraIdInput");
    const streamMsg = document.getElementById("streamActionFeedback");

    let previewPaused = false;
    let isRunning = String((initData.stats || {}).status || "").toLowerCase() === "running";
    let monitorSources = Array.isArray(initData.sources) ? initData.sources : [];
    let selectedSourceUri = initData.active_source_uri || "";
    let selectedCameraId = (initData.stats || {}).camera_id || null;
    const initMatchedSrc = monitorSources.find(
      (s) => s.source_uri === selectedSourceUri && (!selectedCameraId || s.camera_id === selectedCameraId)
    ) || monitorSources.find((s) => s.source_uri === selectedSourceUri) || null;
    let selectedSourceId = initMatchedSrc ? initMatchedSrc.source_id : "";
    let sourceKindFilter = "all";
    let optionBankIdx = 0;

    let trackFilter = "all";
    let eventsPage = 1;
    let eventsTotalPages = 1;
    let latestStats = initData.stats || {};

    const initLineWrap = initData.initial_line || {};
    const initLine = initLineWrap.line || {
      frame_width: 1280,
      frame_height: 720,
      in_direction: "negative",
      coordinates: [{ x: 150, y: 420 }, { x: 1130, y: 420 }],
    };
    const initTargetFw = Number(initLineWrap.source_frame_width || initLine.frame_width || 1280);
    const initTargetFh = Number(initLineWrap.source_frame_height || initLine.frame_height || 720);
    const initRawFw = Number(initLine.frame_width || initTargetFw);
    const initRawFh = Number(initLine.frame_height || initTargetFh);
    const initSx = initRawFw > 0 ? initTargetFw / initRawFw : 1;
    const initSy = initRawFh > 0 ? initTargetFh / initRawFh : 1;
    let lineEditing = false;
    let lineDrag = null;
    let lineState = {
      scope: initLineWrap.scope || "camera",
      hasClipOverride: Boolean(initLineWrap.has_clip_override),
      frameWidth: initTargetFw,
      frameHeight: initTargetFh,
      inDirection: initLine.in_direction || "negative",
      a: {
        x: Math.round(Number((initLine.coordinates && initLine.coordinates[0] && initLine.coordinates[0].x) ?? 150) * initSx),
        y: Math.round(Number((initLine.coordinates && initLine.coordinates[0] && initLine.coordinates[0].y) ?? 420) * initSy),
      },
      b: {
        x: Math.round(Number((initLine.coordinates && initLine.coordinates[1] && initLine.coordinates[1].x) ?? 1130) * initSx),
        y: Math.round(Number((initLine.coordinates && initLine.coordinates[1] && initLine.coordinates[1].y) ?? 420) * initSy),
      },
    };

    function reconnectLiveMjpeg() {
      if (!streamImg) return;
      previewPaused = false;
      if (pausedOverlay) pausedOverlay.classList.add("d-none");
      if (pauseBtn) pauseBtn.textContent = "Pause";
      const baseSrc = streamImg.getAttribute("data-stream-src") || "/video_feed";
      streamImg.src = baseSrc + (baseSrc.includes("?") ? "&" : "?") + "_t=" + Date.now();
    }

    liveRoot._reconnectLiveMjpeg = reconnectLiveMjpeg;

    if (pauseBtn && streamImg) {
      pauseBtn.addEventListener("click", function () {
        previewPaused = !previewPaused;
        if (previewPaused) {
          streamImg.removeAttribute("src");
          if (pausedOverlay) pausedOverlay.classList.remove("d-none");
          pauseBtn.textContent = "Resume";
        } else {
          reconnectLiveMjpeg();
        }
      });
    }

    if (fsBtn) {
      fsBtn.addEventListener("click", function () {
        const stage = document.getElementById("liveStreamStage") || streamImg;
        if (!stage) return;
        const fsEl = document.fullscreenElement || document.webkitFullscreenElement;
        if (fsEl) {
          if (document.exitFullscreen) document.exitFullscreen().catch(() => {});
          else if (document.webkitExitFullscreen) document.webkitExitFullscreen();
        } else if (stage.requestFullscreen) {
          stage.requestFullscreen().catch(() => {});
        } else if (stage.webkitRequestFullscreen) {
          stage.webkitRequestFullscreen();
        }
      });
    }

    function getIntrinsicVideoDims() {
      const nw = streamImg && streamImg.naturalWidth > 0 ? streamImg.naturalWidth : 0;
      const nh = streamImg && streamImg.naturalHeight > 0 ? streamImg.naturalHeight : 0;
      if (isRunning && nw > 0 && nh > 0) {
        return { vw: nw, vh: nh };
      }
      return {
        vw: lineState.frameWidth || nw || 1280,
        vh: lineState.frameHeight || nh || 720,
      };
    }

    function getStageContainViewport() {
      const cRect = lineCanvas.getBoundingClientRect();
      const cw = Math.max(1, cRect.width || 640);
      const ch = Math.max(1, cRect.height || 360);
      if (streamImg) {
        const iRect = streamImg.getBoundingClientRect();
        if (iRect.width > 1 && iRect.height > 1) {
          const inner = computeContainViewport(
            iRect.width,
            iRect.height,
            lineState.frameWidth,
            lineState.frameHeight
          );
          return {
            scale: inner.scale,
            offsetX: iRect.left - cRect.left + inner.offsetX,
            offsetY: iRect.top - cRect.top + inner.offsetY,
            drawnW: inner.drawnW,
            drawnH: inner.drawnH,
            vw: inner.vw,
            vh: inner.vh,
            cw: cw,
            ch: ch,
          };
        }
      }
      const vp = computeContainViewport(cw, ch, lineState.frameWidth, lineState.frameHeight);
      return Object.assign({ cw: cw, ch: ch }, vp);
    }

    function syncLineInputsFromState() {
      const x1 = document.getElementById("lineX1Input");
      const y1 = document.getElementById("lineY1Input");
      const x2 = document.getElementById("lineX2Input");
      const y2 = document.getElementById("lineY2Input");
      const scSel = document.getElementById("lineScopeSelect");
      const dirEl = document.getElementById("lineDirReadout");
      const dimsBadge = document.getElementById("lineVideoDimsBadge");
      const clrBtn = document.getElementById("clearClipOverrideBtn");
      if (x1) x1.value = String(Math.round(lineState.a.x));
      if (y1) y1.value = String(Math.round(lineState.a.y));
      if (x2) x2.value = String(Math.round(lineState.b.x));
      if (y2) y2.value = String(Math.round(lineState.b.y));
      if (scSel) {
        const isClipSrc = selectedSourceUri && !selectedSourceUri.toLowerCase().startsWith("rtsp://");
        Array.from(scSel.options).forEach((opt) => {
          if (opt.value === "clip") opt.disabled = !isClipSrc;
        });
        scSel.value = isClipSrc ? lineState.scope : "camera";
      }
      if (dirEl) dirEl.textContent = lineState.inDirection;
      if (dimsBadge) dimsBadge.textContent = lineState.frameWidth + "×" + lineState.frameHeight + " px";
      if (clrBtn) clrBtn.classList.toggle("d-none", !lineState.hasClipOverride);
    }

    function renderCountingLineOverlay() {
      if (!lineCanvas) return;
      if (!lineEditing) {
        lineCanvas.classList.add("d-none");
        lineCanvas.classList.remove("is-editing");
        return;
      }
      lineCanvas.classList.remove("d-none");
      lineCanvas.classList.add("is-editing");

      const vp = getStageContainViewport();
      const cw = Math.max(1, Math.round(vp.cw));
      const ch = Math.max(1, Math.round(vp.ch));
      if (lineCanvas.width !== cw || lineCanvas.height !== ch) {
        lineCanvas.width = cw;
        lineCanvas.height = ch;
      }
      const cctx = lineCanvas.getContext("2d");
      cctx.clearRect(0, 0, cw, ch);
      const ax = vp.offsetX + lineState.a.x * vp.scale;
      const ay = vp.offsetY + lineState.a.y * vp.scale;
      const bx = vp.offsetX + lineState.b.x * vp.scale;
      const by = vp.offsetY + lineState.b.y * vp.scale;

      // Subtle viewport boundary guide
      cctx.save();
      cctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
      cctx.lineWidth = 1;
      cctx.strokeRect(vp.offsetX, vp.offsetY, vp.drawnW, vp.drawnH);

      // Gate counting line segment A -> B
      cctx.strokeStyle = "#10b981";
      cctx.lineWidth = 3.5;
      cctx.beginPath();
      cctx.moveTo(ax, ay);
      cctx.lineTo(bx, by);
      cctx.stroke();

      // Perpendicular IN direction arrow at midpoint
      const mx = (ax + bx) * 0.5;
      const my = (ay + by) * 0.5;
      const dx = bx - ax;
      const dy = by - ay;
      const len = Math.max(1e-6, Math.hypot(dx, dy));
      // Cross-product (B - A) x (P - A) > 0 corresponds to (-dy, dx) in screen coords
      const sign = lineState.inDirection === "positive" ? 1 : -1;
      const nx = (-dy / len) * sign;
      const ny = (dx / len) * sign;
      const arrowLen = 28;
      const tipX = mx + nx * arrowLen;
      const tipY = my + ny * arrowLen;

      cctx.strokeStyle = "#facc15";
      cctx.fillStyle = "#facc15";
      cctx.lineWidth = 2.5;
      cctx.beginPath();
      cctx.moveTo(mx, my);
      cctx.lineTo(tipX, tipY);
      cctx.stroke();

      const ang = Math.atan2(tipY - my, tipX - mx);
      cctx.beginPath();
      cctx.moveTo(tipX, tipY);
      cctx.lineTo(tipX - 9 * Math.cos(ang - 0.45), tipY - 9 * Math.sin(ang - 0.45));
      cctx.lineTo(tipX - 9 * Math.cos(ang + 0.45), tipY - 9 * Math.sin(ang + 0.45));
      cctx.closePath();
      cctx.fill();

      cctx.font = "700 12px sans-serif";
      cctx.fillText("IN", tipX + 6, tipY + 4);

      // Midpoint drag handle
      cctx.fillStyle = "#0f172a";
      cctx.strokeStyle = "#10b981";
      cctx.lineWidth = 2;
      cctx.beginPath();
      cctx.arc(mx, my, 6, 0, Math.PI * 2);
      cctx.fill();
      cctx.stroke();

      // Endpoints A and B with live (X, Y) pixel coordinates
      [
        { label: "A", cx: ax, cy: ay, vx: Math.round(lineState.a.x), vy: Math.round(lineState.a.y) },
        { label: "B", cx: bx, cy: by, vx: Math.round(lineState.b.x), vy: Math.round(lineState.b.y) },
      ].forEach((pt) => {
        cctx.fillStyle = "#ffffff";
        cctx.strokeStyle = "#10b981";
        cctx.lineWidth = 3;
        cctx.beginPath();
        cctx.arc(pt.cx, pt.cy, 8, 0, Math.PI * 2);
        cctx.fill();
        cctx.stroke();

        const tag = pt.label + " (" + pt.vx + ", " + pt.vy + ")";
        const tw = cctx.measureText(tag).width + 12;
        const tx = Math.max(4, Math.min(cw - tw - 4, pt.cx - tw * 0.5));
        const ty = Math.max(20, pt.cy - 14);
        cctx.fillStyle = "rgba(15, 23, 42, 0.88)";
        cctx.fillRect(tx, ty - 14, tw, 18);
        cctx.fillStyle = "#f8fafc";
        cctx.font = "600 11px sans-serif";
        cctx.fillText(tag, tx + 6, ty - 1);
      });
      cctx.restore();
    }

    async function loadCountingLineForSource(sourceUri, cameraId, sourceFrameW, sourceFrameH) {
      const qs = new URLSearchParams();
      if (sourceUri) qs.set("source_uri", sourceUri);
      if (cameraId) qs.set("camera_id", String(cameraId));
      try {
        const resp = await fetch("/api/pipeline/lines?" + qs.toString(), {
          headers: { Accept: "application/json" },
        });
        if (!resp.ok) return;
        const payload = await resp.json();
        const ln = payload.line || {};
        const targetFw = Number(sourceFrameW || payload.source_frame_width || ln.frame_width || 1280);
        const targetFh = Number(sourceFrameH || payload.source_frame_height || ln.frame_height || 720);
        const rawFw = Number(ln.frame_width || targetFw);
        const rawFh = Number(ln.frame_height || targetFh);
        const sx = rawFw > 0 ? targetFw / rawFw : 1;
        const sy = rawFh > 0 ? targetFh / rawFh : 1;
        const coords = Array.isArray(ln.coordinates) && ln.coordinates.length === 2
          ? ln.coordinates
          : [{ x: 150, y: 420 }, { x: 1130, y: 420 }];
        lineState = {
          scope: payload.has_clip_override ? "clip" : "camera",
          hasClipOverride: Boolean(payload.has_clip_override),
          frameWidth: targetFw,
          frameHeight: targetFh,
          inDirection: ln.in_direction || "negative",
          a: { x: Math.round(Number(coords[0].x) * sx), y: Math.round(Number(coords[0].y) * sy) },
          b: { x: Math.round(Number(coords[1].x) * sx), y: Math.round(Number(coords[1].y) * sy) },
        };
        syncLineInputsFromState();
        renderCountingLineOverlay();
      } catch (_e) {}
    }

    function setLineEditorOpen(open) {
      lineEditing = Boolean(open);
      if (lineEditorBar) lineEditorBar.classList.toggle("d-none", !lineEditing);
      if (lineEditing) {
        const dims = getIntrinsicVideoDims();
        if (
          dims.vw > 0 &&
          dims.vh > 0 &&
          (dims.vw !== lineState.frameWidth || dims.vh !== lineState.frameHeight)
        ) {
          const sx = dims.vw / Math.max(1, lineState.frameWidth);
          const sy = dims.vh / Math.max(1, lineState.frameHeight);
          lineState.a = { x: Math.round(lineState.a.x * sx), y: Math.round(lineState.a.y * sy) };
          lineState.b = { x: Math.round(lineState.b.x * sx), y: Math.round(lineState.b.y * sy) };
          lineState.frameWidth = dims.vw;
          lineState.frameHeight = dims.vh;
        }
        syncLineInputsFromState();
      }
      renderCountingLineOverlay();
    }

    if (toggleLineBtn) {
      toggleLineBtn.addEventListener("click", function () {
        setLineEditorOpen(!lineEditing);
      });
    }
    if (closeLineBtn) {
      closeLineBtn.addEventListener("click", function () {
        setLineEditorOpen(false);
      });
    }
    window.addEventListener("resize", function () {
      if (lineEditing) renderCountingLineOverlay();
    });
    document.addEventListener("fullscreenchange", function () {
      if (lineEditing) renderCountingLineOverlay();
    });
    document.addEventListener("webkitfullscreenchange", function () {
      if (lineEditing) renderCountingLineOverlay();
    });

    if (lineCanvas) {
      function canvasEventToVideoXY(ev) {
        const rect = lineCanvas.getBoundingClientRect();
        const cx = ev.clientX - rect.left;
        const cy = ev.clientY - rect.top;
        const vp = getStageContainViewport();
        const vx = Math.max(0, Math.min(vp.vw, Math.round((cx - vp.offsetX) / vp.scale)));
        const vy = Math.max(0, Math.min(vp.vh, Math.round((cy - vp.offsetY) / vp.scale)));
        const ax = vp.offsetX + lineState.a.x * vp.scale;
        const ay = vp.offsetY + lineState.a.y * vp.scale;
        const bx = vp.offsetX + lineState.b.x * vp.scale;
        const by = vp.offsetY + lineState.b.y * vp.scale;
        return { cx, cy, vx, vy, ax, ay, bx, by, vp };
      }

      function distToSegment(px, py, x1, y1, x2, y2) {
        const dx = x2 - x1;
        const dy = y2 - y1;
        const l2 = dx * dx + dy * dy;
        if (l2 <= 1e-6) return Math.hypot(px - x1, py - y1);
        const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / l2));
        return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
      }

      lineCanvas.addEventListener("pointerdown", function (ev) {
        if (!lineEditing) return;
        if (ev.button !== undefined && ev.button !== 0) return;
        ev.preventDefault();
        try {
          lineCanvas.setPointerCapture(ev.pointerId);
        } catch (_e) {}
        const info = canvasEventToVideoXY(ev);
        if (Math.hypot(info.cx - info.ax, info.cy - info.ay) <= 18) {
          lineDrag = { pointerId: ev.pointerId, mode: "a" };
        } else if (Math.hypot(info.cx - info.bx, info.cy - info.by) <= 18) {
          lineDrag = { pointerId: ev.pointerId, mode: "b" };
        } else if (distToSegment(info.cx, info.cy, info.ax, info.ay, info.bx, info.by) <= 14) {
          lineDrag = {
            pointerId: ev.pointerId,
            mode: "move",
            startVx: info.vx,
            startVy: info.vy,
            origA: Object.assign({}, lineState.a),
            origB: Object.assign({}, lineState.b),
          };
        } else {
          lineState.a = { x: info.vx, y: info.vy };
          lineState.b = { x: Math.min(lineState.frameWidth, info.vx + 10), y: info.vy };
          lineDrag = { pointerId: ev.pointerId, mode: "b" };
          syncLineInputsFromState();
          renderCountingLineOverlay();
        }
      });

      lineCanvas.addEventListener("pointermove", function (ev) {
        if (!lineDrag || ev.pointerId !== lineDrag.pointerId) return;
        const info = canvasEventToVideoXY(ev);
        if (lineDrag.mode === "a") {
          lineState.a = { x: info.vx, y: info.vy };
        } else if (lineDrag.mode === "b") {
          lineState.b = { x: info.vx, y: info.vy };
        } else if (lineDrag.mode === "move") {
          let dx = info.vx - lineDrag.startVx;
          let dy = info.vy - lineDrag.startVy;
          const minX = Math.min(lineDrag.origA.x, lineDrag.origB.x);
          const maxX = Math.max(lineDrag.origA.x, lineDrag.origB.x);
          const minY = Math.min(lineDrag.origA.y, lineDrag.origB.y);
          const maxY = Math.max(lineDrag.origA.y, lineDrag.origB.y);
          dx = Math.max(-minX, Math.min(lineState.frameWidth - maxX, dx));
          dy = Math.max(-minY, Math.min(lineState.frameHeight - maxY, dy));
          lineState.a = { x: Math.round(lineDrag.origA.x + dx), y: Math.round(lineDrag.origA.y + dy) };
          lineState.b = { x: Math.round(lineDrag.origB.x + dx), y: Math.round(lineDrag.origB.y + dy) };
        }
        syncLineInputsFromState();
        renderCountingLineOverlay();
      });

      function endLineDrag(ev) {
        if (!lineDrag || ev.pointerId !== lineDrag.pointerId) return;
        try {
          lineCanvas.releasePointerCapture(ev.pointerId);
        } catch (_e) {}
        lineDrag = null;
      }
      lineCanvas.addEventListener("pointerup", endLineDrag);
      lineCanvas.addEventListener("pointercancel", endLineDrag);
    }

    ["lineX1Input", "lineY1Input", "lineX2Input", "lineY2Input"].forEach((id) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.addEventListener("input", function () {
        lineState.a.x = Math.max(0, Math.min(lineState.frameWidth, Number(document.getElementById("lineX1Input").value) || 0));
        lineState.a.y = Math.max(0, Math.min(lineState.frameHeight, Number(document.getElementById("lineY1Input").value) || 0));
        lineState.b.x = Math.max(0, Math.min(lineState.frameWidth, Number(document.getElementById("lineX2Input").value) || 0));
        lineState.b.y = Math.max(0, Math.min(lineState.frameHeight, Number(document.getElementById("lineY2Input").value) || 0));
        renderCountingLineOverlay();
      });
    });

    const lineScopeSel = document.getElementById("lineScopeSelect");
    if (lineScopeSel) {
      lineScopeSel.addEventListener("change", function () {
        lineState.scope = lineScopeSel.value === "clip" ? "clip" : "camera";
      });
    }

    const flipDirBtn = document.getElementById("flipLineDirBtn");
    if (flipDirBtn) {
      flipDirBtn.addEventListener("click", function () {
        lineState.inDirection = lineState.inDirection === "positive" ? "negative" : "positive";
        syncLineInputsFromState();
        renderCountingLineOverlay();
      });
    }

    const saveLineBtn = document.getElementById("saveCountingLineBtn");
    if (saveLineBtn) {
      saveLineBtn.addEventListener("click", async function () {
        const scSel = document.getElementById("lineScopeSelect");
        const scope = scSel ? scSel.value : "camera";
        const res = await postJson("/api/pipeline/lines", {
          scope: scope,
          source_uri: selectedSourceUri || (srcInput ? srcInput.value.trim() : ""),
          camera_id: selectedCameraId,
          frame_width: lineState.frameWidth,
          frame_height: lineState.frameHeight,
          in_direction: lineState.inDirection,
          line_coordinates: [
            { x: Math.round(lineState.a.x), y: Math.round(lineState.a.y) },
            { x: Math.round(lineState.b.x), y: Math.round(lineState.b.y) },
          ],
        });
        if (streamMsg) {
          streamMsg.style.color = res.ok ? "" : "#dc2626";
          streamMsg.textContent = res.ok
            ? "Saved " + (res.data.scope === "clip" ? "Per-Clip Override" : "Camera Default") + " counting line (" + res.data.frame_width + "×" + res.data.frame_height + ")."
            : "Line error: " + (res.data.error || res.status);
        }
        if (res.ok) {
          lineState.hasClipOverride = Boolean(res.data.has_clip_override);
          lineState.scope = res.data.scope || scope;
          syncLineInputsFromState();
          renderCountingLineOverlay();
        }
      });
    }

    const clearOvrBtn = document.getElementById("clearClipOverrideBtn");
    if (clearOvrBtn) {
      clearOvrBtn.addEventListener("click", async function () {
        const res = await postJson("/api/pipeline/lines", {
          scope: "clip",
          source_uri: selectedSourceUri || (srcInput ? srcInput.value.trim() : ""),
          camera_id: selectedCameraId,
          clear_override: true,
        });
        if (res.ok) {
          await loadCountingLineForSource(selectedSourceUri, selectedCameraId);
          if (streamMsg) {
            streamMsg.style.color = "";
            streamMsg.textContent = "Cleared clip counting-line override; reverted to camera default.";
          }
        }
      });
    }

    // Option Camera 1..7 Matrix & + Add Camera Registration
    function getFilteredSources() {
      return monitorSources.filter((s) => sourceKindFilter === "all" || s.kind === sourceKindFilter);
    }

    async function selectMonitorSource(srcItem) {
      if (!srcItem) return;
      selectedSourceId = srcItem.source_id || "";
      selectedSourceUri = srcItem.source_uri || "";
      selectedCameraId = srcItem.camera_id || null;
      if (srcInput) srcInput.value = selectedSourceUri;
      if (camIdInput) camIdInput.value = selectedCameraId ? String(selectedCameraId) : "";
      const camBadge = document.getElementById("liveActiveCameraBadge");
      if (camBadge && srcItem.camera_name) camBadge.textContent = srcItem.camera_name;
      const mainOverlay = document.getElementById("mainCameraOverlayLabel");
      if (mainOverlay) mainOverlay.textContent = "Main Camera · " + (srcItem.label || srcItem.camera_name || "Live");
      const hudSrc = document.getElementById("hudActiveSource");
      if (hudSrc && !isRunning) {
        hudSrc.textContent = selectedSourceUri;
        hudSrc.title = selectedSourceUri;
      }
      if (!isRunning && streamImg && srcItem.preview_url) {
        streamImg.src = srcItem.preview_url;
      }
      await loadCountingLineForSource(
        selectedSourceUri,
        selectedCameraId,
        srcItem.frame_width,
        srcItem.frame_height
      );
      renderOptionCameraTiles();
    }

    function renderOptionCameraTiles() {
      if (!optionGrid) return;
      const countEl = document.getElementById("sourceCountAll");
      if (countEl) countEl.textContent = String(monitorSources.length);
      const filtered = getFilteredSources();
      const others = filtered.filter((s) =>
        selectedSourceId ? s.source_id !== selectedSourceId : s.source_uri !== selectedSourceUri
      );
      const listForSlots = others.length ? others : filtered;
      const totalBanks = Math.max(1, Math.ceil(listForSlots.length / 7));
      if (optionBankIdx >= totalBanks) optionBankIdx = totalBanks - 1;
      if (optionBankIdx < 0) optionBankIdx = 0;

      const bankReadout = document.getElementById("optCamBankReadout");
      const prevBankBtn = document.getElementById("optCamPrevBankBtn");
      const nextBankBtn = document.getElementById("optCamNextBankBtn");
      if (bankReadout) bankReadout.textContent = "Bank " + (optionBankIdx + 1) + " / " + totalBanks;
      if (prevBankBtn) prevBankBtn.disabled = optionBankIdx <= 0;
      if (nextBankBtn) nextBankBtn.disabled = optionBankIdx >= totalBanks - 1;

      const bankSlice = listForSlots.slice(optionBankIdx * 7, optionBankIdx * 7 + 7);
      optionGrid.innerHTML = "";
      for (let slot = 1; slot <= 7; slot++) {
        const item = bankSlice[slot - 1] || null;
        const btn = document.createElement("button");
        btn.type = "button";
        const isTileSelected = Boolean(
          item && (selectedSourceId ? item.source_id === selectedSourceId : item.source_uri === selectedSourceUri)
        );
        btn.className = "cva-option-camera-tile" + (isTileSelected ? " is-selected" : "");
        btn.setAttribute("data-slot", String(slot));
        btn.setAttribute("data-source-uri", item ? String(item.source_uri || "") : "");
        btn.setAttribute("data-camera-id", item && item.camera_id ? String(item.camera_id) : "");
        btn.setAttribute(
          "aria-label",
          "Option Camera " + slot + (item ? ": " + item.label : " (Standby)")
        );
        if (item) {
          btn.innerHTML =
            '<img class="cva-option-camera-thumb" src="' + escHtml(item.preview_url) + '" alt="' + escHtml(item.label) + '" loading="lazy">' +
            '<span class="cva-option-camera-badge">' + escHtml(String(item.kind || "clip").toUpperCase()) + "</span>" +
            '<span class="cva-option-camera-caption">' +
            "<strong>Option Camera " + slot + "</strong>" +
            '<span class="text-truncate">' + escHtml(item.label) + "</span>" +
            "</span>";
          btn.addEventListener("click", () => selectMonitorSource(item));
        } else {
          btn.innerHTML =
            '<div class="cva-option-camera-empty">' +
            "<strong>Option Camera " + slot + "</strong>" +
            '<span class="small cva-muted">Standby Slot</span>' +
            "</div>";
          if (addCamPanel) {
            btn.addEventListener("click", function () {
              addCamPanel.classList.remove("d-none");
            });
          }
        }
        optionGrid.appendChild(btn);
      }
    }

    document.querySelectorAll(".js-source-kind-filter").forEach((btn) => {
      btn.addEventListener("click", function () {
        sourceKindFilter = btn.getAttribute("data-source-kind") || "all";
        optionBankIdx = 0;
        document.querySelectorAll(".js-source-kind-filter").forEach((b) => b.classList.toggle("active", b === btn));
        renderOptionCameraTiles();
      });
    });

    const prevBankBtn = document.getElementById("optCamPrevBankBtn");
    const nextBankBtn = document.getElementById("optCamNextBankBtn");
    if (prevBankBtn) {
      prevBankBtn.addEventListener("click", function () {
        if (optionBankIdx > 0) {
          optionBankIdx -= 1;
          renderOptionCameraTiles();
        }
      });
    }
    if (nextBankBtn) {
      nextBankBtn.addEventListener("click", function () {
        optionBankIdx += 1;
        renderOptionCameraTiles();
      });
    }

    if (toggleAddCamBtn && addCamPanel) {
      toggleAddCamBtn.addEventListener("click", function () {
        addCamPanel.classList.toggle("d-none");
      });
    }

    if (regCamForm) {
      regCamForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        const sType = document.getElementById("newCamTypeSelect").value || "rtsp";
        const rawUri = document.getElementById("newCamUriInput").value.trim();
        const payload = {
          name: document.getElementById("newCamNameInput").value.trim(),
          location: document.getElementById("newCamLocationInput").value.trim(),
          source_type: sType,
          rtsp_url: sType === "rtsp" ? rawUri : null,
          clip_path: sType === "file" ? rawUri : null,
        };
        const res = await postJson("/api/monitor/cameras", payload);
        if (streamMsg) {
          streamMsg.style.color = res.ok ? "" : "#dc2626";
          streamMsg.textContent = res.ok
            ? "Registered camera '" + res.data.camera.name + "'."
            : "Camera error: " + (res.data.error || res.status);
        }
        if (res.ok) {
          regCamForm.reset();
          if (addCamPanel) addCamPanel.classList.add("d-none");
          const sResp = await fetch("/api/monitor/sources", { headers: { Accept: "application/json" } });
          if (sResp.ok) {
            const sJson = await sResp.json();
            monitorSources = Array.isArray(sJson.sources) ? sJson.sources : monitorSources;
            renderOptionCameraTiles();
          }
        }
      });
    }

    if (srcInput) {
      srcInput.addEventListener("change", function () {
        const val = srcInput.value.trim();
        if (!val) return;
        const matched = monitorSources.find((s) => s.source_uri === val);
        if (matched) {
          selectMonitorSource(matched);
          return;
        }
        selectedSourceId = "";
        selectedSourceUri = val;
        if (!isRunning && streamImg && !val.toLowerCase().startsWith("rtsp://")) {
          streamImg.src = "/api/monitor/source-preview?source=" + encodeURIComponent(val);
        }
        loadCountingLineForSource(val, selectedCameraId);
        renderOptionCameraTiles();
      });
    }

    if (!isRunning && selectedSourceUri) {
      const initSrcItem = monitorSources.find((s) => s.source_uri === selectedSourceUri);
      if (initSrcItem) {
        if (streamImg && initSrcItem.preview_url) {
          streamImg.src = initSrcItem.preview_url;
        }
        const mainOverlay = document.getElementById("mainCameraOverlayLabel");
        if (mainOverlay && initSrcItem.label) {
          mainOverlay.textContent = "Main Camera · " + initSrcItem.label;
        }
      }
    }

    renderOptionCameraTiles();

    // Right-Rail Paginated All / In / Out / Inside Tracking & Counting Feed
    const evPrevBtn = document.getElementById("liveEventsPrevBtn");
    const evNextBtn = document.getElementById("liveEventsNextBtn");
    const evPageReadout = document.getElementById("liveEventsPageReadout");
    const evCardTitle = document.getElementById("liveEventsCardTitle");

    function renderInsideTracksPage() {
      const tbody = document.getElementById("recentEventsBody");
      if (!tbody) return;
      const liveTracks = Array.isArray(latestStats.active_tracks) ? latestStats.active_tracks : [];
      const rows = liveTracks.map((t) => ({
        id: t.tracker_track_id,
        cls: t.class_name,
        state: "TRACK",
        gate: "Conf " + Math.round(Number(t.confidence || 0) * 100) + "%",
        ts: "f" + (t.frame_index || 0),
      }));

      const maxInside = Math.max(0, Number(latestStats.active_inside ?? 0));
      if (!rows.length && maxInside > 0 && Array.isArray(latestStats.recent_events)) {
        const seenTrack = new Set();
        for (const ev of latestStats.recent_events) {
          if (isRunning && latestStats.run_id && ev.pipeline_run_id && ev.pipeline_run_id !== latestStats.run_id) {
            continue;
          }
          const runKey = String(ev.pipeline_run_id || 0) + ":" + String(ev.tracker_track_id);
          if (seenTrack.has(runKey)) continue;
          seenTrack.add(runKey);
          if (ev.direction === "IN") {
            rows.push({
              id: ev.tracker_track_id,
              cls: ev.class_name,
              state: "INSIDE",
              gate: ev.line_name,
              ts: fmtUtc(ev.event_timestamp).slice(11, 19),
            });
            if (rows.length >= maxInside) break;
          }
        }
      }

      eventsTotalPages = Math.max(1, Math.ceil(rows.length / 8));
      if (eventsPage > eventsTotalPages) eventsPage = eventsTotalPages;
      if (evPageReadout) evPageReadout.textContent = eventsPage + " / " + eventsTotalPages;
      if (evPrevBtn) evPrevBtn.disabled = eventsPage <= 1;
      if (evNextBtn) evNextBtn.disabled = eventsPage >= eventsTotalPages;

      const slice = rows.slice((eventsPage - 1) * 8, eventsPage * 8);
      if (!slice.length) {
        tbody.innerHTML = '<tr><td colspan="5" class="text-center cva-muted py-3">No active Inside tracks right now.</td></tr>';
        return;
      }
      tbody.innerHTML = slice
        .map(
          (r) =>
            "<tr>" +
            "<td>#" + escHtml(r.id) + "</td>" +
            '<td class="text-capitalize">' + escHtml(r.cls) + "</td>" +
            '<td><span class="cva-soft-badge cva-icon-lavender">' + escHtml(r.state) + "</span></td>" +
            "<td>" + escHtml(r.gate) + "</td>" +
            '<td class="cva-muted small">' + escHtml(r.ts) + "</td>" +
            "</tr>"
        )
        .join("");
    }

    async function refreshRightRailFeed() {
      if (evCardTitle) {
        evCardTitle.textContent =
          trackFilter === "INSIDE"
            ? "Active Inside Tracks"
            : trackFilter === "all"
            ? "Tracking & Counting Events"
            : "Crossings (" + trackFilter + ")";
      }
      if (trackFilter === "INSIDE") {
        renderInsideTracksPage();
        return;
      }
      const params = new URLSearchParams();
      params.set("page", String(eventsPage));
      params.set("per_page", "8");
      if (trackFilter === "IN" || trackFilter === "OUT") {
        params.set("direction", trackFilter);
      }
      if (selectedCameraId) {
        params.set("camera_id", String(selectedCameraId));
      }
      try {
        const resp = await fetch("/api/events?" + params.toString(), {
          headers: { Accept: "application/json" },
        });
        if (!resp.ok) return;
        const payload = await resp.json();
        eventsTotalPages = Math.max(1, Number(payload.total_pages || 1));
        eventsPage = Math.min(eventsPage, eventsTotalPages);
        if (evPageReadout) evPageReadout.textContent = eventsPage + " / " + eventsTotalPages;
        if (evPrevBtn) evPrevBtn.disabled = eventsPage <= 1;
        if (evNextBtn) evNextBtn.disabled = eventsPage >= eventsTotalPages;

        const tbody = document.getElementById("recentEventsBody");
        if (!tbody) return;
        const rows = Array.isArray(payload.events) ? payload.events : [];
        if (!rows.length) {
          tbody.innerHTML = '<tr><td colspan="5" class="text-center cva-muted py-3">No crossing events recorded yet.</td></tr>';
          return;
        }
        tbody.innerHTML = rows
          .map((ev) => {
            const dirSafe = ev.direction === "IN" ? "IN" : "OUT";
            const pill = dirSafe === "IN" ? "cva-pill-in" : "cva-pill-out";
            const ts = fmtUtc(ev.event_timestamp).slice(11, 19);
            return (
              "<tr>" +
              "<td>#" + escHtml(ev.tracker_track_id) + "</td>" +
              '<td class="text-capitalize">' + escHtml(ev.class_name) + "</td>" +
              '<td><span class="' + pill + '">' + dirSafe + "</span></td>" +
              "<td>" + escHtml(ev.line_name) + "</td>" +
              '<td class="cva-muted small">' + escHtml(ts) + "</td>" +
              "</tr>"
            );
          })
          .join("");
      } catch (_e) {}
    }

    document.querySelectorAll("[data-track-filter]").forEach((btn) => {
      btn.addEventListener("click", function () {
        trackFilter = btn.getAttribute("data-track-filter") || "all";
        eventsPage = 1;
        document.querySelectorAll("[data-track-filter]").forEach((b) => b.classList.toggle("active", b === btn));
        refreshRightRailFeed();
      });
    });
    if (evPrevBtn) {
      evPrevBtn.addEventListener("click", function () {
        if (eventsPage > 1) {
          eventsPage -= 1;
          refreshRightRailFeed();
        }
      });
    }
    if (evNextBtn) {
      evNextBtn.addEventListener("click", function () {
        if (eventsPage < eventsTotalPages) {
          eventsPage += 1;
          refreshRightRailFeed();
        }
      });
    }

    let pollTimer = null;

    function applyStatusBadge(statusRaw) {
      const badge = document.getElementById("streamStatusBadge");
      if (!badge) return;
      const st = String(statusRaw || "idle").toUpperCase();
      badge.textContent = st;
      badge.classList.remove("cva-icon-mint", "cva-icon-sky", "cva-icon-peach", "cva-icon-lavender");
      if (st === "RUNNING") badge.classList.add("cva-icon-mint");
      else if (st === "FAILED") badge.classList.add("cva-icon-peach");
      else if (st === "STOPPED" || st === "COMPLETED") badge.classList.add("cva-icon-lavender");
      else badge.classList.add("cva-icon-sky");
    }

    async function refreshStats() {
      if (document.hidden) return;
      try {
        const resp = await fetch("/api/stats?include_hourly=0", {
          headers: { Accept: "application/json" },
        });
        if (!resp.ok) return;
        const s = await resp.json();
        const wasRunning = isRunning;
        latestStats = s;
        isRunning = String(s.status || "").toLowerCase() === "running";
        if (!wasRunning && isRunning && !previewPaused) {
          reconnectLiveMjpeg();
        }

        const setTxt = (id, val) => {
          const el = document.getElementById(id);
          if (el) el.textContent = String(val);
        };
        setTxt("kpiTotalIn", s.total_in);
        setTxt("kpiTotalOut", s.total_out);
        setTxt("kpiActiveInside", s.active_inside);
        setTxt("kpiFps", Number(s.fps || 0).toFixed(1));
        setTxt("kpiLatency", Number(s.inference_ms || 0).toFixed(1) + " ms");
        setTxt("hudActiveTracks", s.active_tracks_count ?? 0);
        setTxt("hudFrameIndex", s.frame_index ?? 0);

        const camTotEl = document.getElementById("kpiCameraTotalsSummary");
        if (camTotEl && s.camera_total_in !== undefined) {
          camTotEl.textContent = "Cam Total: " + s.camera_total_in + " IN · " + s.camera_total_out + " OUT";
        }

        const errBanner = document.getElementById("livePipelineErrorBanner");
        const errText = document.getElementById("livePipelineErrorText");
        if (errBanner && errText) {
          if (s.last_error) {
            errText.textContent = s.last_error;
            errBanner.classList.remove("d-none");
          } else {
            errText.textContent = "";
            errBanner.classList.add("d-none");
          }
        }

        const srcEl = document.getElementById("hudActiveSource");
        if (srcEl && (isRunning || s.source_uri)) {
          const srcTxt = s.source_uri || selectedSourceUri || "Standby";
          srcEl.textContent = srcTxt;
          srcEl.title = srcTxt;
        }
        applyStatusBadge(s.status);

        if (s.counts_by_class) {
          const grand = (Number(s.total_in) || 0) + (Number(s.total_out) || 0);
          Object.entries(s.counts_by_class).forEach(([clsName, dirs]) => {
            const cIn = dirs.IN || 0;
            const cOut = dirs.OUT || 0;
            const cTot = cIn + cOut;
            setTxt("cls-in-" + clsName, cIn);
            setTxt("cls-out-" + clsName, cOut);
            setTxt("cls-tot-" + clsName, cTot);
            const bar = document.getElementById("cls-bar-" + clsName);
            if (bar) {
              bar.style.width = (grand > 0 ? ((cTot / grand) * 100).toFixed(1) : "0") + "%";
            }
          });
        }

        await refreshRightRailFeed();
      } catch (_err) {
        /* keep UI resilient on transient poll errors */
      }
    }

    function scheduleNext() {
      clearTimeout(pollTimer);
      if (document.hidden) return;
      const delayMs = isRunning ? 1500 : 5000;
      pollTimer = setTimeout(async function () {
        await refreshStats();
        scheduleNext();
      }, delayMs);
    }

    document.addEventListener("visibilitychange", function () {
      if (document.hidden) {
        clearTimeout(pollTimer);
      } else {
        refreshStats().then(scheduleNext);
      }
    });

    refreshRightRailFeed();
    scheduleNext();
  }

  function initEventsExplorer() {
    const form = document.getElementById("eventsFilterForm");
    const initEl = document.getElementById("eventsInitialData");
    const tbody = document.getElementById("eventsTableBody");
    if (!form || !initEl || !tbody) return;

    let state = JSON.parse(initEl.textContent || "{}");
    let currentPage = state.page || 1;
    let refreshTimer = null;

    const clsSel = document.getElementById("evClassFilter");
    const dirSel = document.getElementById("evDirFilter");
    const rngSel = document.getElementById("evRangeFilter");
    const qInput = document.getElementById("evSearchInput");
    const autoCheck = document.getElementById("evAutoRefreshCheck");
    const resetBtn = document.getElementById("evResetFiltersBtn");
    const csvLink = document.getElementById("eventsExportCsvLink");
    const prevBtn = document.getElementById("eventsPrevBtn");
    const nextBtn = document.getElementById("eventsNextBtn");
    const pageReadout = document.getElementById("eventsPageReadout");
    const rangeInfo = document.getElementById("eventsRangeInfo");

    function buildFilterParams(includePaging) {
      const params = new URLSearchParams();
      if (clsSel && clsSel.value) params.set("class_name", clsSel.value);
      if (dirSel && dirSel.value) params.set("direction", dirSel.value);
      if (rngSel && rngSel.value && rngSel.value !== "all") params.set("range", rngSel.value);
      if (qInput && qInput.value.trim()) params.set("q", qInput.value.trim());
      if (includePaging) {
        params.set("page", String(currentPage));
        params.set("per_page", "25");
      }
      return params;
    }

    function syncCsvHref() {
      if (!csvLink) return;
      const qs = buildFilterParams(false).toString();
      csvLink.href = "/api/reports/export.csv" + (qs ? "?" + qs : "");
    }

    function renderEvents(data) {
      const setTxt = (id, v) => {
        const el = document.getElementById(id);
        if (el) el.textContent = String(v);
      };
      setTxt("evSummaryTotal", data.total ?? 0);
      setTxt("evSummaryIn", data.in_count ?? 0);
      setTxt("evSummaryOut", data.out_count ?? 0);
      if (pageReadout) pageReadout.textContent = (data.page || 1) + " / " + (data.total_pages || 1);
      if (rangeInfo) rangeInfo.textContent = (data.total ?? 0) + " matching event(s)";
      if (prevBtn) prevBtn.disabled = (data.page || 1) <= 1;
      if (nextBtn) nextBtn.disabled = (data.page || 1) >= (data.total_pages || 1);

      const rows = data.events || [];
      if (!rows.length) {
        tbody.innerHTML = '<tr><td colspan="8" class="text-center cva-muted py-4">No crossing events match the active filters.</td></tr>';
        return;
      }
      tbody.innerHTML = rows
        .map((ev) => {
          const dirSafe = ev.direction === "IN" ? "IN" : "OUT";
          const badgeCls = dirSafe === "IN" ? "cva-icon-mint" : "cva-icon-peach";
          const conf = ev.confidence_score != null ? Math.round(Number(ev.confidence_score) * 100) + "%" : "—";
          return (
            "<tr>" +
            "<td>#" + escHtml(ev.event_id) + "</td>" +
            '<td class="cva-muted">#' + escHtml(ev.tracker_track_id) + "</td>" +
            '<td class="cva-muted small">' + escHtml(fmtUtc(ev.event_timestamp)) + " UTC</td>" +
            "<td>" + escHtml(ev.camera_name) + "</td>" +
            '<td class="text-capitalize fw-semibold">' + escHtml(ev.class_name) + "</td>" +
            '<td><span class="cva-soft-badge ' + badgeCls + '">' + dirSafe + "</span></td>" +
            '<td class="cva-muted">' + escHtml(ev.line_name) + "</td>" +
            '<td class="text-end cva-muted small">' + escHtml(conf) + "</td>" +
            "</tr>"
          );
        })
        .join("");
    }

    async function fetchEvents(page) {
      currentPage = page || 1;
      syncCsvHref();
      const resp = await fetch("/api/events?" + buildFilterParams(true).toString(), {
        headers: { Accept: "application/json" },
      });
      if (!resp.ok) return;
      state = await resp.json();
      currentPage = state.page || 1;
      renderEvents(state);
    }

    form.addEventListener("submit", function (ev) {
      ev.preventDefault();
      fetchEvents(1);
    });
    [clsSel, dirSel, rngSel].forEach((sel) => {
      if (sel) sel.addEventListener("change", () => fetchEvents(1));
    });
    if (resetBtn) {
      resetBtn.addEventListener("click", function () {
        if (clsSel) clsSel.value = "";
        if (dirSel) dirSel.value = "";
        if (rngSel) rngSel.value = "all";
        if (qInput) qInput.value = "";
        fetchEvents(1);
      });
    }
    if (prevBtn) prevBtn.addEventListener("click", () => currentPage > 1 && fetchEvents(currentPage - 1));
    if (nextBtn) nextBtn.addEventListener("click", () => currentPage < (state.total_pages || 1) && fetchEvents(currentPage + 1));

    if (autoCheck) {
      autoCheck.addEventListener("change", function () {
        clearInterval(refreshTimer);
        if (autoCheck.checked) {
          refreshTimer = setInterval(() => {
            if (!document.hidden) fetchEvents(currentPage);
          }, 5000);
        }
      });
    }

    syncCsvHref();
    renderEvents(state);
  }

  function initReportsCharts() {
    const hourlyCanvas = document.getElementById("hourlyTrafficChart");
    const classCanvas = document.getElementById("classBreakdownChart");
    if (!hourlyCanvas || !classCanvas || typeof window.Chart === "undefined") return;

    const rawDataEl = document.getElementById("reportsInitialData");
    if (!rawDataEl) return;
    let stats = JSON.parse(rawDataEl.textContent || "{}");

    function chartColors() {
      const style = getComputedStyle(document.documentElement);
      return {
        text: style.getPropertyValue("--cva-text").trim() || "#0f172a",
        muted: style.getPropertyValue("--cva-muted").trim() || "#64748b",
        grid: style.getPropertyValue("--cva-chart-grid").trim() || "rgba(15,23,42,0.06)",
      };
    }

    const c = chartColors();
    const hourlyChart = new window.Chart(hourlyCanvas, {
      type: "bar",
      data: {
        labels: ["No Data"],
        datasets: [
          {
            label: "IN (Entries)",
            data: [0],
            backgroundColor: "#6ee7b7",
            borderColor: "#10b981",
            borderWidth: 1,
            borderRadius: 6,
          },
          {
            label: "OUT (Exits)",
            data: [0],
            backgroundColor: "#93c5fd",
            borderColor: "#3b82f6",
            borderWidth: 1,
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        plugins: { legend: { labels: { color: c.text } } },
        scales: {
          x: { ticks: { color: c.muted }, grid: { color: c.grid } },
          y: { beginAtZero: true, ticks: { color: c.muted, precision: 0 }, grid: { color: c.grid } },
        },
      },
    });

    const classChart = new window.Chart(classCanvas, {
      type: "doughnut",
      data: {
        labels: [],
        datasets: [
          {
            data: [],
            backgroundColor: ["#6ee7b7", "#93c5fd", "#fdba74", "#c4b5fd", "#fde68a", "#fbcfe8"],
            borderWidth: 0,
          },
        ],
      },
      options: {
        responsive: true,
        cutout: "66%",
        plugins: { legend: { position: "bottom", labels: { color: c.text } } },
      },
    });

    function renderReportState(data) {
      const setTxt = (id, v) => {
        const el = document.getElementById(id);
        if (el) el.textContent = String(v);
      };
      const tot = Number(data.total_crossings || 0);
      setTxt("repTotalCrossings", tot);
      setTxt("repInOutSub", (data.total_in || 0) + " IN · " + (data.total_out || 0) + " OUT");
      setTxt("repPeakHour", data.peak_hour ? String(data.peak_hour.hour_utc || "").slice(11, 16) : "—");
      setTxt("repPeakVol", data.peak_hour ? data.peak_hour.total + " crossings" : "No hourly activity");
      setTxt("repNetInside", data.active_inside || 0);
      setTxt("repDominantClass", data.dominant_class ? data.dominant_class.name : "—");
      setTxt("repDominantShare", data.dominant_class ? Number(data.dominant_class.share_pct).toFixed(1) + "% share" : "No crossings yet");

      const emptyEl = document.getElementById("reportsEmptyState");
      if (emptyEl) emptyEl.classList.toggle("d-none", tot > 0);

      const hourly = data.hourly_counts || [];
      const labels = hourly.map((h) => (h.hour_utc || "").slice(11, 16) || h.hour_utc);
      hourlyChart.data.labels = labels.length ? labels : ["No Data"];
      hourlyChart.data.datasets[0].data = labels.length ? hourly.map((h) => h.IN || 0) : [0];
      hourlyChart.data.datasets[1].data = labels.length ? hourly.map((h) => h.OUT || 0) : [0];
      hourlyChart.update();

      const byClass = data.counts_by_class || {};
      const clsNames = Object.keys(byClass);
      const clsTotals = clsNames.map((k) => (byClass[k].IN || 0) + (byClass[k].OUT || 0));
      classChart.data.labels = tot > 0 ? clsNames : ["No Crossings"];
      classChart.data.datasets[0].data = tot > 0 ? clsTotals : [1];
      classChart.data.datasets[0].backgroundColor =
        tot > 0
          ? ["#6ee7b7", "#93c5fd", "#fdba74", "#c4b5fd", "#fde68a", "#fbcfe8"]
          : ["#cbd5e1"];
      classChart.update();

      const tbody = document.getElementById("reportsClassTableBody");
      if (tbody) {
        tbody.innerHTML = clsNames
          .map((cname) => {
            const cIn = byClass[cname].IN || 0;
            const cOut = byClass[cname].OUT || 0;
            const cTot = cIn + cOut;
            const pct = tot > 0 ? ((cTot / tot) * 100).toFixed(1) : "0.0";
            return (
              "<tr>" +
              '<td class="text-capitalize fw-semibold">' + escHtml(cname) + "</td>" +
              '<td class="text-end">' + escHtml(cIn) + "</td>" +
              '<td class="text-end">' + escHtml(cOut) + "</td>" +
              '<td class="text-end fw-semibold">' + escHtml(cTot) + "</td>" +
              '<td><div class="d-flex align-items-center gap-2">' +
              '<div class="cva-bar-track"><div class="cva-bar-fill" style="width:' + pct + '%;"></div></div>' +
              '<span class="cva-muted small" style="min-width:42px;">' + pct + "%</span>" +
              "</div></td>" +
              "</tr>"
            );
          })
          .join("");
      }
    }

    const rangeSel = document.getElementById("reportsRangeSelect");
    const csvLink = document.getElementById("reportsExportCsvLink");
    if (rangeSel) {
      rangeSel.addEventListener("change", async function () {
        const rng = rangeSel.value || "all";
        if (csvLink) {
          csvLink.href = rng === "all" ? "/api/reports/export.csv" : "/api/reports/export.csv?range=" + encodeURIComponent(rng);
        }
        const resp = await fetch("/api/reports/summary?range=" + encodeURIComponent(rng), {
          headers: { Accept: "application/json" },
        });
        if (!resp.ok) return;
        stats = await resp.json();
        renderReportState(stats);
      });
    }

    const printBtn = document.getElementById("reportsPrintBtn");
    if (printBtn) {
      printBtn.addEventListener("click", () => window.print());
    }

    renderReportState(stats);

    window.addEventListener("cva:themechange", function () {
      const next = chartColors();
      hourlyChart.options.plugins.legend.labels.color = next.text;
      hourlyChart.options.scales.x.ticks.color = next.muted;
      hourlyChart.options.scales.x.grid.color = next.grid;
      hourlyChart.options.scales.y.ticks.color = next.muted;
      hourlyChart.options.scales.y.grid.color = next.grid;
      hourlyChart.update();

      classChart.options.plugins.legend.labels.color = next.text;
      classChart.update();
    });
  }

  function bindPipelineForms() {
    const streamForm = document.getElementById("startStreamForm");
    const streamMsg = document.getElementById("streamActionFeedback");
    const srcInput = document.getElementById("videoSourceInput");
    const camIdInput = document.getElementById("selectedCameraIdInput");

    if (streamForm) {
      streamForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        const payload = {
          video_source: srcInput ? srcInput.value.trim() : "",
        };
        if (camIdInput && camIdInput.value) {
          payload.camera_id = parseInt(camIdInput.value, 10);
        }
        const res = await postJson("/api/pipeline/start", payload);
        if (streamMsg) {
          streamMsg.style.color = res.ok ? "" : "#dc2626";
          streamMsg.textContent = res.ok
            ? "Live: " + res.data.source_uri
            : "Error: " + (res.data.error || res.status);
        }
        if (res.ok) {
          const liveRoot = document.getElementById("liveTelemetryRoot");
          if (liveRoot && typeof liveRoot._reconnectLiveMjpeg === "function") {
            liveRoot._reconnectLiveMjpeg();
          }
        }
      });
    }

    const stopBtn = document.getElementById("stopStreamBtn");
    if (stopBtn) {
      stopBtn.addEventListener("click", async function () {
        const res = await postJson("/api/pipeline/stop", {});
        if (streamMsg) {
          streamMsg.textContent = res.ok ? "Stream stop requested." : "Error stopping stream.";
        }
      });
    }

    const settingsForm = document.getElementById("settingsForm");
    const settingsMsg = document.getElementById("settingsFeedback");
    if (settingsForm) {
      settingsForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        const payload = {
          conf_threshold: parseFloat(document.getElementById("confInput").value),
          iou_threshold: parseFloat(document.getElementById("iouInput").value),
          half: false,
          in_direction: document.getElementById("inDirSelect").value,
          line_coordinates: [
            {
              x: parseInt(document.getElementById("x1Input").value, 10),
              y: parseInt(document.getElementById("y1Input").value, 10),
            },
            {
              x: parseInt(document.getElementById("x2Input").value, 10),
              y: parseInt(document.getElementById("y2Input").value, 10),
            },
          ],
        };
        const res = await postJson("/api/settings", payload);
        if (settingsMsg) {
          settingsMsg.textContent = res.ok
            ? "Saved FP32 detector & counting line settings."
            : "Error: " + (res.data.error || res.status);
        }
      });
    }

    const trainForm = document.getElementById("trainForm");
    const trainMsg = document.getElementById("trainFeedback");
    if (trainForm) {
      trainForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        const profEl = document.getElementById("trainProfileSelect");
        const precEl = document.getElementById("trainPrecisionSelect");
        const dsEl = document.getElementById("trainDatasetSelect");
        const imgszEl = document.getElementById("trainImgszInput");
        const seedEl = document.getElementById("trainSeedInput");
        const rectEl = document.getElementById("trainRectCheck");
        const payload = {
          scale: document.getElementById("trainScaleSelect").value,
          profile: profEl ? profEl.value : "campus_lighting",
          precision: precEl ? precEl.value : "auto",
          epochs: parseInt(document.getElementById("trainEpochsInput").value, 10),
          batch: parseInt(document.getElementById("trainBatchInput").value, 10),
          imgsz: imgszEl ? parseInt(imgszEl.value, 10) : 640,
          seed: seedEl ? parseInt(seedEl.value, 10) : 42,
          rect: rectEl ? rectEl.checked : true,
          dry_run: document.getElementById("trainDryRunCheck").checked,
        };
        if (dsEl && dsEl.value) {
          payload.dataset_id = parseInt(dsEl.value, 10);
        }
        const res = await postJson("/api/train", payload);
        if (trainMsg) {
          trainMsg.textContent = res.ok
            ? "Job #" + (res.data.job_id || "—") + " (" + res.data.status + "): " + payload.scale + " · " + payload.precision.toUpperCase()
            : "Error (" + res.status + "): " + (res.data.error || "Busy");
        }
        if (res.ok && (res.data.status === "started" || res.data.status === "running")) {
          const badge = document.getElementById("trainStatusBadge");
          if (badge) {
            badge.textContent = "RUNNING";
            badge.setAttribute("data-training-status", "running");
          }
          startTrainingJobPolling();
        }
      });
    }

    const createDsForm = document.getElementById("createDatasetForm");
    const dsFeedback = document.getElementById("datasetActionFeedback");
    if (createDsForm) {
      createDsForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        const res = await postJson("/api/datasets", {
          name: document.getElementById("dsNameInput").value.trim(),
          version: document.getElementById("dsVersionInput").value.trim(),
          data_yaml_path: "data/datasets/campus6/data.yaml",
        });
        if (dsFeedback) {
          dsFeedback.textContent = res.ok
            ? "Draft Dataset #" + res.data.dataset_id + " created."
            : "Error: " + (res.data.error || res.status);
        }
        if (res.ok) setTimeout(() => window.location.reload(), 400);
      });
    }

    document.querySelectorAll(".js-freeze-dataset").forEach(function (btn) {
      btn.addEventListener("click", async function () {
        const dsId = btn.getAttribute("data-dataset-id");
        const snapChk = document.getElementById("freezeSnapshotCheck");
        const res = await postJson("/api/datasets/" + dsId + "/freeze", {
          snapshot_on_freeze: snapChk ? Boolean(snapChk.checked) : false,
        });
        if (dsFeedback) {
          dsFeedback.style.color = res.ok ? "" : "#dc2626";
          dsFeedback.textContent = res.ok
            ? "Frozen #" + dsId + " SHA-256=" + (res.data.manifest_sha256 || "").slice(0, 12) + (res.data.snapshot_dir ? " · Snapshot: " + res.data.snapshot_dir : "")
            : "Freeze blocked: " + (res.data.error || res.status);
        }
        if (res.ok) setTimeout(() => window.location.reload(), 500);
      });
    });

    const regSessForm = document.getElementById("registerSessionForm");
    const sessFeedback = document.getElementById("sessionFeedback");
    const clipPicker = document.getElementById("sessionClipSelect");
    if (clipPicker) {
      clipPicker.addEventListener("change", function () {
        const opt = clipPicker.selectedOptions && clipPicker.selectedOptions[0];
        const pathVal = clipPicker.value || "";
        const clipInput = document.getElementById("sessionClipInput");
        const codeInput = document.getElementById("sessionCodeInput");
        const blockInput = document.getElementById("sessionBlockInput");
        if (clipInput && pathVal) clipInput.value = pathVal;
        if (opt && codeInput && !codeInput.value.trim()) {
          const suggested = opt.getAttribute("data-session-code") || "";
          if (suggested) codeInput.value = suggested;
        }
        if (opt && blockInput) {
          const blk = opt.getAttribute("data-time-block") || "";
          if (blk) blockInput.value = blk;
        }
      });
    }

    const scanClipsBtn = document.getElementById("scanRawClipsBtn");
    const scanFeedback = document.getElementById("scanRawFeedback");
    if (scanClipsBtn) {
      scanClipsBtn.addEventListener("click", async function () {
        scanClipsBtn.disabled = true;
        if (scanFeedback) scanFeedback.textContent = "Scanning data/raw/ and probing video clips...";
        try {
          const res = await postJson("/api/data/sessions/scan", {});
          if (scanFeedback) {
            scanFeedback.textContent = res.ok
              ? "Registered " + res.data.registered_clips + " clip(s) across " + res.data.sessions_touched + " session(s) (" + res.data.skipped_clips + " already indexed)."
              : "Scan error: " + (res.data.error || res.status);
          }
          if (res.ok && res.data.registered_clips > 0) {
            setTimeout(() => window.location.reload(), 500);
          }
        } finally {
          scanClipsBtn.disabled = false;
        }
      });
    }

    const rebuildSplitsBtn = document.getElementById("datasetRebuildSplitsBtn");
    const dsGlobalFeedback = document.getElementById("datasetGlobalFeedback");
    if (rebuildSplitsBtn) {
      rebuildSplitsBtn.addEventListener("click", async function () {
        rebuildSplitsBtn.disabled = true;
        if (dsGlobalFeedback) dsGlobalFeedback.textContent = "Rebuilding session-isolated splits and refreshing health profile...";
        try {
          const res = await postJson("/api/annotate/finalize", {});
          if (dsGlobalFeedback) {
            dsGlobalFeedback.textContent = res.ok
              ? "Rebuilt splits and refreshed dataset profile."
              : "Error: " + (res.data.error || res.status);
          }
          if (res.ok) setTimeout(() => window.location.reload(), 450);
        } finally {
          rebuildSplitsBtn.disabled = false;
        }
      });
    }

    if (regSessForm) {
      regSessForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        const res = await postJson("/api/data/sessions", {
          session_code: document.getElementById("sessionCodeInput").value.trim(),
          clip_path: document.getElementById("sessionClipInput").value.trim() || null,
          time_block: document.getElementById("sessionBlockInput").value.trim() || null,
          condition_tag: document.getElementById("sessionCondInput").value.trim() || null,
        });
        if (sessFeedback) {
          sessFeedback.textContent = res.ok
            ? "Registered Session #" + res.data.session_id
            : "Error: " + (res.data.error || res.status);
        }
        if (res.ok) setTimeout(() => window.location.reload(), 400);
      });
    }

    const plForm = document.getElementById("pipelineLinesForm");
    if (plForm) {
      plForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        const res = await postJson("/api/pipeline/lines", {
          in_direction: document.getElementById("plInDirSelect").value,
          line_coordinates: [
            { x: parseFloat(document.getElementById("plX1").value), y: parseFloat(document.getElementById("plY1").value) },
            { x: parseFloat(document.getElementById("plX2").value), y: parseFloat(document.getElementById("plY2").value) },
          ],
        });
        if (res.ok) window.location.reload();
      });
    }

    let curvesChart = null;
    async function loadJobCurves(jobId) {
      const sumEl = document.getElementById("trainingCurvesSummary");
      const canvas = document.getElementById("trainingCurvesCanvas");
      try {
        const resp = await fetch("/api/training/jobs/" + encodeURIComponent(jobId) + "/curves");
        const data = await resp.json();
        if (!resp.ok) {
          if (sumEl) sumEl.textContent = "Curves error: " + (data.error || resp.status);
          return;
        }
        const epochs = data.epochs || [];
        const lastIdx = epochs.length - 1;
        if (sumEl) {
          sumEl.textContent =
            lastIdx >= 0
              ? "Job #" + jobId + " · Epoch " + epochs[lastIdx] + " · mAP50=" + (data.map50[lastIdx] ?? "—") + " · mAP50-95=" + ((data.map50_95 || [])[lastIdx] ?? "—") + " · box_loss=" + (data.box_loss[lastIdx] ?? "—")
              : "Job #" + jobId + " · No epochs logged yet.";
        }
        if (canvas && typeof Chart !== "undefined" && epochs.length) {
          const c = chartColors();
          if (curvesChart) curvesChart.destroy();
          const datasets = [
            { label: "mAP@50", data: data.map50 || [], borderColor: "#0284c7", yAxisID: "yMap", tension: 0.2 },
            { label: "mAP@50-95", data: data.map50_95 || [], borderColor: "#10b981", yAxisID: "yMap", borderDash: [4, 3], tension: 0.2 },
            { label: "box_loss", data: data.box_loss || [], borderColor: "#ea580c", yAxisID: "yLoss", tension: 0.2 },
            { label: "cls_loss", data: data.cls_loss || [], borderColor: "#8b5cf6", yAxisID: "yLoss", borderDash: [4, 3], tension: 0.2 },
          ];
          curvesChart = new Chart(canvas, {
            type: "line",
            data: { labels: epochs, datasets: datasets },
            options: {
              responsive: true,
              interaction: { mode: "index", intersect: false },
              plugins: { legend: { position: "bottom", labels: { color: c.text } } },
              scales: {
                x: { ticks: { color: c.muted }, grid: { color: c.grid } },
                yMap: {
                  type: "linear",
                  position: "left",
                  min: 0,
                  max: 1,
                  title: { display: true, text: "mAP", color: c.muted },
                  ticks: { color: c.muted },
                  grid: { color: c.grid },
                },
                yLoss: {
                  type: "linear",
                  position: "right",
                  beginAtZero: true,
                  title: { display: true, text: "Loss", color: c.muted },
                  ticks: { color: c.muted },
                  grid: { drawOnChartArea: false },
                },
              },
            },
          });
        }
      } catch (err) {
        if (sumEl) sumEl.textContent = "Curves error: " + String(err);
      }
    }

    let activeLogJobId = null;
    async function loadJobLogs(jobId) {
      const outEl = document.getElementById("trainingLogOutput");
      const titleEl = document.getElementById("trainingLogTitle");
      const refBtn = document.getElementById("refreshTrainingLogBtn");
      activeLogJobId = jobId;
      if (refBtn) refBtn.disabled = false;
      if (titleEl) titleEl.textContent = "Training Log · Job #" + jobId;
      if (outEl) outEl.textContent = "Loading train.log for Job #" + jobId + "...";
      try {
        const resp = await fetch("/api/training/jobs/" + encodeURIComponent(jobId) + "/log?tail=200");
        const data = await resp.json();
        if (!resp.ok) {
          if (outEl) outEl.textContent = "Log error: " + (data.error || resp.status);
          return;
        }
        if (outEl) {
          outEl.textContent = data.exists && data.text
            ? data.text
            : (data.error_message ? "Error: " + data.error_message : "No train.log output yet for Job #" + jobId + ".");
          outEl.scrollTop = outEl.scrollHeight;
        }
      } catch (err) {
        if (outEl) outEl.textContent = "Log error: " + String(err);
      }
    }

    const refLogBtn = document.getElementById("refreshTrainingLogBtn");
    if (refLogBtn) {
      refLogBtn.addEventListener("click", function () {
        if (activeLogJobId) loadJobLogs(activeLogJobId);
      });
    }
    const clearLogBtn = document.getElementById("clearTrainingLogBtn");
    if (clearLogBtn) {
      clearLogBtn.addEventListener("click", function () {
        activeLogJobId = null;
        if (refLogBtn) refLogBtn.disabled = true;
        const titleEl = document.getElementById("trainingLogTitle");
        const outEl = document.getElementById("trainingLogOutput");
        if (titleEl) titleEl.textContent = "Training Log";
        if (outEl) outEl.textContent = "Select a training job below and click Logs to inspect bounded train.log output.";
      });
    }

    function bindJobTableActions(root) {
      (root || document).querySelectorAll(".js-load-curves").forEach(function (btn) {
        btn.addEventListener("click", function () {
          loadJobCurves(btn.getAttribute("data-job-id"));
        });
      });
      (root || document).querySelectorAll(".js-view-logs").forEach(function (btn) {
        btn.addEventListener("click", function () {
          loadJobLogs(btn.getAttribute("data-job-id"));
        });
      });
      (root || document).querySelectorAll(".js-cancel-job").forEach(function (btn) {
        btn.addEventListener("click", async function () {
          const jid = btn.getAttribute("data-job-id");
          btn.disabled = true;
          const res = await postJson("/api/training/jobs/" + encodeURIComponent(jid) + "/cancel", {});
          if (trainMsg) {
            trainMsg.textContent = res.ok
              ? "Cancelled Job #" + jid + "."
              : "Cancel error: " + (res.data.error || res.status);
          }
          if (res.ok) setTimeout(() => window.location.reload(), 450);
          else btn.disabled = false;
        });
      });
    }
    bindJobTableActions(document);

    let trainPollTimer = null;
    function startTrainingJobPolling() {
      if (trainPollTimer || !document.getElementById("trainingJobsTableBody")) return;
      async function pollJobs() {
        if (document.hidden) {
          trainPollTimer = setTimeout(pollJobs, 5000);
          return;
        }
        try {
          const resp = await fetch("/api/training/jobs", { headers: { Accept: "application/json" } });
          if (!resp.ok) return;
          const payload = await resp.json();
          const st = (payload.training_state || {}).status || "idle";
          const badge = document.getElementById("trainStatusBadge");
          if (badge) {
            badge.textContent = String(st).toUpperCase();
            badge.setAttribute("data-training-status", st);
          }
          const anyRunning = st === "running" || (payload.jobs || []).some((j) => j.status === "running");
          if (activeLogJobId && anyRunning) loadJobLogs(activeLogJobId);
          if (anyRunning) {
            trainPollTimer = setTimeout(pollJobs, 3000);
          } else {
            trainPollTimer = null;
            window.location.reload();
          }
        } catch (_err) {
          trainPollTimer = setTimeout(pollJobs, 5000);
        }
      }
      trainPollTimer = setTimeout(pollJobs, 3000);
    }
    const initTrainBadge = document.getElementById("trainStatusBadge");
    if (initTrainBadge && initTrainBadge.getAttribute("data-training-status") === "running") {
      startTrainingJobPolling();
    }

    window.addEventListener("cva:themechange", function () {
      if (!curvesChart) return;
      const next = chartColors();
      curvesChart.options.plugins.legend.labels.color = next.text;
      curvesChart.options.scales.x.ticks.color = next.muted;
      curvesChart.options.scales.x.grid.color = next.grid;
      curvesChart.options.scales.yMap.ticks.color = next.muted;
      curvesChart.options.scales.yMap.grid.color = next.grid;
      curvesChart.options.scales.yMap.title.color = next.muted;
      curvesChart.options.scales.yLoss.ticks.color = next.muted;
      curvesChart.options.scales.yLoss.title.color = next.muted;
      curvesChart.update();
    });

    const routingForm = document.getElementById("modelRoutingForm");
    const routingMsg = document.getElementById("routingFeedback");
    if (routingForm) {
      routingForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        const evalVal = document.getElementById("routeEvalModelSelect").value;
        const liveVal = document.getElementById("routeLiveModelSelect").value;
        const payload = {
          pre_annotation_model: document.getElementById("routePreAnnSelect").value,
          training_base_scale: document.getElementById("routeTrainScaleSelect").value,
          evaluation_candidate_model_id: evalVal ? parseInt(evalVal, 10) : null,
          active_live_detector_model_id: liveVal ? parseInt(liveVal, 10) : null,
          native_fps: parseFloat(document.getElementById("fpsNativeInput").value),
          sample_fps: parseFloat(document.getElementById("fpsSampleInput").value),
          lost_hold_seconds: parseFloat(document.getElementById("fpsHoldInput").value),
          min_track_frames: parseInt(document.getElementById("fpsMinTrackInput").value, 10),
          clahe_luma_threshold: parseFloat(document.getElementById("photoLumaInput").value),
          min_box_area_px: parseFloat(document.getElementById("photoMinAreaInput").value),
          max_aspect_ratio: parseFloat(document.getElementById("photoMaxAspectInput").value),
          enable_low_light_clahe: document.getElementById("photoClaheCheck").checked,
          drop_frames_when_behind: document.getElementById("fpsDropBehindCheck").checked,
          force_promote: document.getElementById("forcePromoteCheck").checked,
        };
        const res = await postJson("/api/models/routing", payload);
        if (routingMsg) {
          routingMsg.textContent = res.ok
            ? "Saved 4-slot YOLOv8 routing, FPS tracker buffer (" +
            res.data.fps_profile.computed_track_buffer +
            " frames), and CLAHE/shadow filters."
            : "Blocked: " + (res.data.error || res.status);
          routingMsg.style.color = res.ok ? "" : "#dc2626";
        }
      });
    }

    const gateForm = document.getElementById("gateEvalForm");
    const gateMsg = document.getElementById("gateEvalFeedback");
    const gateResBox = document.getElementById("gateEvalResults");
    if (gateForm) {
      gateForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        const candId = parseInt(document.getElementById("evalCandidateSelect").value, 10);
        const clipVal = document.getElementById("evalClipInput").value.trim();
        const nFps = parseFloat(document.getElementById("evalNativeFpsInput").value) || 20.0;
        if (gateMsg) {
          gateMsg.style.color = "";
          gateMsg.textContent = "Running Gates T1 (Hygiene), T2 (Stratified mAP), T3 (MOTA/FPS), T4 (IN/OUT Counts)...";
        }
        const res = await postJson("/api/evaluate/run", {
          detector_model_id: candId,
          clip_ref: clipVal || null,
          native_fps: nFps,
        });
        if (!res.ok) {
          if (gateMsg) {
            gateMsg.style.color = "#dc2626";
            gateMsg.textContent = "Gate evaluation error: " + (res.data.error || res.status);
          }
          return;
        }
        const d = res.data;
        const g = d.gates || {};
        if (gateMsg) {
          gateMsg.textContent = d.overall_passed
            ? "Model #" + candId + " PASSED all 4 testing gates (EvaluationRun #" + d.evaluation_run_id + ")."
            : "Model #" + candId + " FAILED one or more testing gates — inspect breakdown below.";
        }
        if (gateResBox) {
          gateResBox.classList.remove("d-none");
          const badge = (ok) =>
            ok
              ? '<span class="cva-soft-badge cva-icon-mint">PASS</span>'
              : '<span class="cva-soft-badge cva-icon-peach">FAIL</span>';
          const t1 = d.gate_t1 || g.T1_dataset_hygiene || {};
          const t2 = d.gate_t2 || g.T2_detection_and_illumination || {};
          const t3 = d.gate_t3 || g.T3_tracking_and_fps_stress || {};
          const t4 = d.gate_t4 || g.T4_counting_and_latency || {};
          const map50Val = (t2.overall || {}).map_50 ?? (t2.overall || {}).map50 ?? 0;
          const hardNegFp = t2.hard_negative_false_positives ?? (t2.hard_negative_audit || {}).false_positive_boxes ?? 0;
          const countAcc = t4.counting_accuracy_pct ?? t4.overall_counting_accuracy_pct ?? 0;
          const fpsVal = t3.avg_fps ?? t4.avg_fps ?? 0;
          gateResBox.innerHTML =
            '<div class="cva-gate-row"><span><strong>T1</strong> · Dataset Hygiene &amp; Split Leakage (' +
            escHtml(t1.session_split_overlaps || 0) +
            ")</span>" +
            badge(t1.passed) +
            "</div>" +
            '<div class="cva-gate-row"><span><strong>T2</strong> · Stratified mAP@0.5 (' +
            escHtml(Number(map50Val).toFixed(3)) +
            ") · Hard-Neg FP (" +
            escHtml(hardNegFp) +
            ")</span>" +
            badge(t2.passed) +
            "</div>" +
            '<div class="cva-gate-row"><span><strong>T3</strong> · ByteTrack MOTA (' +
            escHtml(Number(t3.mota || 0).toFixed(1)) +
            "%) · IDF1 (" +
            escHtml(Number(t3.idf1 || 0).toFixed(1)) +
            "%)</span>" +
            badge(t3.passed) +
            "</div>" +
            '<div class="cva-gate-row"><span><strong>T4</strong> · Gate Count Acc (' +
            escHtml(Number(countAcc).toFixed(1)) +
            "%) · " +
            escHtml(Number(fpsVal).toFixed(1)) +
            " FPS</span>" +
            badge(t4.passed) +
            "</div>" +
            (d.overall_passed
              ? '<button type="button" id="promoteCertifiedBtn" class="cva-btn-charcoal w-100 justify-content-center mt-2">Promote Certified Model #' +
              escHtml(candId) +
              " to Live CCTV</button>"
              : "");

          const promBtn = document.getElementById("promoteCertifiedBtn");
          if (promBtn) {
            promBtn.addEventListener("click", async function () {
              const pr = await postJson("/api/models/routing", {
                evaluation_candidate_model_id: candId,
                active_live_detector_model_id: candId,
                force_promote: false,
              });
              if (gateMsg) {
                gateMsg.textContent = pr.ok
                  ? "Promoted certified model #" + candId + " to live CCTV stream!"
                  : "Promotion error: " + (pr.data.error || pr.status);
              }
            });
          }
        }
      });
    }

    const evalFilterBtns = Array.from(document.querySelectorAll(".js-eval-filter"));
    const evalRowsBody = document.getElementById("evalRunsTableBody");
    const evalCountBadge = document.getElementById("evalRunsCountBadge");
    if (evalFilterBtns.length && evalRowsBody) {
      evalFilterBtns.forEach(function (btn) {
        btn.addEventListener("click", function () {
          const target = (btn.getAttribute("data-eval-filter") || "ALL").toUpperCase();
          evalFilterBtns.forEach((b) => b.classList.toggle("active", b === btn));
          let visible = 0;
          evalRowsBody.querySelectorAll("tr[data-exp-code]").forEach(function (tr) {
            const code = (tr.getAttribute("data-exp-code") || "").toUpperCase();
            const show = target === "ALL" || code === target;
            tr.classList.toggle("d-none", !show);
            if (show) visible += 1;
          });
          if (evalCountBadge) evalCountBadge.textContent = String(visible);
        });
      });
    }

    const regFilterBtns = Array.from(document.querySelectorAll(".js-registry-filter"));
    const regSearch = document.getElementById("registrySearchInput");
    const regBody = document.getElementById("registryTableBody");
    const regCount = document.getElementById("registryCountBadge");
    const regFeedback = document.getElementById("registryActionFeedback");
    let activeRegKind = "all";

    function applyRegistryFilter() {
      if (!regBody) return;
      const q = ((regSearch && regSearch.value) || "").trim().toLowerCase();
      let visible = 0;
      regBody.querySelectorAll("tr[data-model-kind]").forEach(function (tr) {
        const kind = (tr.getAttribute("data-model-kind") || "").toLowerCase();
        const hay = (tr.getAttribute("data-model-search") || "").toLowerCase();
        const matchKind = activeRegKind === "all" || kind === activeRegKind;
        const matchText = !q || hay.includes(q);
        const show = matchKind && matchText;
        tr.classList.toggle("d-none", !show);
        if (show) visible += 1;
      });
      if (regCount) regCount.textContent = String(visible);
    }

    if (regFilterBtns.length) {
      regFilterBtns.forEach(function (btn) {
        btn.addEventListener("click", function () {
          activeRegKind = (btn.getAttribute("data-registry-kind") || "all").toLowerCase();
          regFilterBtns.forEach((b) => b.classList.toggle("active", b === btn));
          applyRegistryFilter();
        });
      });
    }
    if (regSearch) {
      regSearch.addEventListener("input", applyRegistryFilter);
    }

    function showRegistryMessage(text, isError, linkToEval) {
      if (!regFeedback) return;
      regFeedback.classList.remove("d-none");
      regFeedback.style.color = isError ? "#dc2626" : "";
      regFeedback.innerHTML = escHtml(text) + (linkToEval
        ? ' <a href="/models/evaluation" class="fw-semibold text-decoration-underline ms-1">Open Evaluation &amp; 4-Gates</a>'
        : "");
    }

    document.querySelectorAll(".js-set-eval-model").forEach(function (btn) {
      btn.addEventListener("click", async function () {
        const mid = parseInt(btn.getAttribute("data-model-id") || "", 10);
        if (!mid) return;
        btn.disabled = true;
        const res = await postJson("/api/models/routing", {
          evaluation_candidate_model_id: mid,
        });
        if (res.ok) {
          showRegistryMessage("Assigned Model #" + mid + " as the Evaluation Candidate.", false, false);
          setTimeout(() => window.location.reload(), 400);
        } else {
          showRegistryMessage("Error: " + (res.data.error || res.status), true, false);
          btn.disabled = false;
        }
      });
    });

    document.querySelectorAll(".js-promote-live-model").forEach(function (btn) {
      btn.addEventListener("click", async function () {
        const mid = parseInt(btn.getAttribute("data-model-id") || "", 10);
        if (!mid) return;
        btn.disabled = true;
        const res = await postJson("/api/models/routing", {
          active_live_detector_model_id: mid,
          force_promote: false,
        });
        if (res.ok) {
          showRegistryMessage("Promoted Model #" + mid + " to Active Live Detector.", false, false);
          setTimeout(() => window.location.reload(), 400);
        } else {
          showRegistryMessage(
            "Promotion blocked: " + (res.data.error || "Run 4-Gate Certification first."),
            true,
            true
          );
          btn.disabled = false;
        }
      });
    });

    const userForm = document.getElementById("createRbacUserForm");
    const userMsg = document.getElementById("adminUsersFeedback");
    if (userForm) {
      userForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        const res = await postJson("/api/admin/users", {
          username: document.getElementById("newUsernameInput").value.trim(),
          email: document.getElementById("newEmailInput").value.trim(),
          role_name: document.getElementById("newRoleSelect").value,
          password: document.getElementById("newPasswordInput").value,
        });
        if (userMsg) {
          userMsg.textContent = res.ok
            ? "Saved RBAC user #" + res.data.user_id + " (" + res.data.role_name + ")."
            : "Error: " + (res.data.error || res.status);
        }
        if (res.ok) setTimeout(() => window.location.reload(), 400);
      });
    }

    document.querySelectorAll(".js-unlock-user").forEach(function (btn) {
      btn.addEventListener("click", async function () {
        const uid = btn.getAttribute("data-user-id");
        const res = await postJson("/api/admin/users/" + uid + "/unlock", {});
        if (userMsg) {
          userMsg.textContent = res.ok
            ? "Unlocked account #" + uid + "."
            : "Error: " + (res.data.error || res.status);
        }
        if (res.ok) setTimeout(() => window.location.reload(), 400);
      });
    });
  }

  function bindWorkspaceTabs() {
    const ariaTabs = Array.from(document.querySelectorAll('.cva-underline-tab[role="tab"][data-tab-target]'));
    if (ariaTabs.length) {
      const panels = ariaTabs
        .map((t) => document.getElementById(t.getAttribute("data-tab-target") || ""))
        .filter(Boolean);

      function activateTab(tab, updateHash) {
        const targetId = tab.getAttribute("data-tab-target");
        ariaTabs.forEach((t) => {
          const active = t === tab;
          t.classList.toggle("active", active);
          t.setAttribute("aria-selected", active ? "true" : "false");
        });
        panels.forEach((p) => {
          p.classList.toggle("d-none", p.id !== targetId);
        });
        if (updateHash && targetId) {
          try {
            window.history.replaceState(null, "", "#" + targetId);
          } catch (_err) {
            /* ignore history errors */
          }
        }
      }

      ariaTabs.forEach((tab) => {
        tab.addEventListener("click", function () {
          activateTab(tab, true);
        });
      });

      const hashTarget = (window.location.hash || "").slice(1);
      if (hashTarget) {
        const match = ariaTabs.find((t) => t.getAttribute("data-tab-target") === hashTarget);
        if (match) activateTab(match, false);
      }
      return;
    }

    const workspace = document.getElementById("cvaWorkspace");
    const tabs = Array.from(document.querySelectorAll(".cva-underline-tab[href^='#']"));
    if (!workspace || !tabs.length) return;

    tabs.forEach((tab) => {
      tab.addEventListener("click", function (ev) {
        const targetId = (tab.getAttribute("href") || "").slice(1);
        const targetEl = targetId ? document.getElementById(targetId) : null;
        if (!targetEl) return;
        ev.preventDefault();
        tabs.forEach((t) => t.classList.remove("active"));
        tab.classList.add("active");
        targetEl.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    });
  }

  function bindMobileSidebarDrawer() {
    const toggleBtn = document.getElementById("sidebarToggleBtn");
    const sidebar = document.getElementById("cvaSidebar");
    if (!toggleBtn || !sidebar) return;

    toggleBtn.addEventListener("click", function () {
      const isOpen = sidebar.classList.toggle("open");
      toggleBtn.setAttribute("aria-expanded", isOpen ? "true" : "false");
    });

    sidebar.querySelectorAll("a.cva-nav-link").forEach((link) => {
      link.addEventListener("click", function () {
        if (window.innerWidth < 992 && sidebar.classList.contains("open")) {
          sidebar.classList.remove("open");
          toggleBtn.setAttribute("aria-expanded", "false");
        }
      });
    });
  }

  function initCustomSelects() {
    const selects = Array.from(
      document.querySelectorAll("select.form-select:not([multiple]):not([size]):not([data-native-select])")
    );
    if (!selects.length) return;

    const SVG_NS = "http://www.w3.org/2000/svg";
    const valueDesc = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value");
    const indexDesc = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "selectedIndex");
    let activeController = null;
    let uidCounter = 0;

    function createSvgIcon(pathD, className) {
      const svg = document.createElementNS(SVG_NS, "svg");
      svg.setAttribute("viewBox", "0 0 24 24");
      svg.setAttribute("fill", "none");
      svg.setAttribute("stroke", "currentColor");
      svg.setAttribute("stroke-width", "2.2");
      svg.setAttribute("stroke-linecap", "round");
      svg.setAttribute("stroke-linejoin", "round");
      svg.setAttribute("aria-hidden", "true");
      svg.setAttribute("class", className);
      const path = document.createElementNS(SVG_NS, "path");
      path.setAttribute("d", pathD);
      svg.appendChild(path);
      return svg;
    }

    function closeActive(restoreFocus) {
      if (activeController) {
        activeController.close(Boolean(restoreFocus));
      }
    }

    document.addEventListener("pointerdown", function (ev) {
      if (!activeController) return;
      if (
        activeController.trigger.contains(ev.target) ||
        activeController.menu.contains(ev.target)
      ) {
        return;
      }
      closeActive(false);
    });

    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape" && activeController) {
        ev.preventDefault();
        closeActive(true);
      }
    });

    window.addEventListener("resize", function () {
      if (activeController) activeController.position();
    });

    window.addEventListener(
      "scroll",
      function (ev) {
        if (!activeController) return;
        if (ev.target === activeController.menu || activeController.menu.contains(ev.target)) {
          return;
        }
        const rect = activeController.trigger.getBoundingClientRect();
        const ws = activeController.trigger.closest("#cvaWorkspace");
        const bounds = ws
          ? ws.getBoundingClientRect()
          : { top: 0, bottom: window.innerHeight };
        if (rect.bottom <= bounds.top || rect.top >= bounds.bottom) {
          closeActive(false);
          return;
        }
        activeController.position();
      },
      true
    );

    selects.forEach(function (select) {
      if (select.dataset.cvaSelectEnhanced === "1") return;
      select.dataset.cvaSelectEnhanced = "1";

      uidCounter += 1;
      const baseId = select.id || "cvaSelect" + uidCounter;
      const menuId = "cva-select-menu-" + baseId;
      const isAutoWidth = select.style.width === "auto";

      const wrapper = document.createElement("div");
      wrapper.className = "cva-select" + (isAutoWidth ? " cva-select-auto" : "");
      select.parentNode.insertBefore(wrapper, select);
      wrapper.appendChild(select);

      select.classList.add("cva-select-native");
      select.tabIndex = -1;
      select.setAttribute("aria-hidden", "true");

      const trigger = document.createElement("button");
      trigger.type = "button";
      const sizeClasses = ["cva-select-trigger", "form-select"];
      if (select.classList.contains("form-select-sm")) sizeClasses.push("form-select-sm");
      if (select.classList.contains("form-select-lg")) sizeClasses.push("form-select-lg");
      trigger.className = sizeClasses.join(" ");
      trigger.setAttribute("aria-haspopup", "listbox");
      trigger.setAttribute("aria-expanded", "false");
      trigger.setAttribute("aria-controls", menuId);

      const valueSpan = document.createElement("span");
      valueSpan.className = "cva-select-value";
      trigger.appendChild(valueSpan);
      trigger.appendChild(createSvgIcon("M6 9l6 6 6-6", "cva-select-chevron"));
      wrapper.appendChild(trigger);

      const menu = document.createElement("div");
      menu.id = menuId;
      menu.className = "cva-select-menu";
      menu.setAttribute("role", "listbox");
      menu.hidden = true;
      document.body.appendChild(menu);

      // Wire accessible naming from <label for="..."> or aria-label
      const associatedLabel = select.id
        ? document.querySelector('label[for="' + CSS.escape(select.id) + '"]')
        : null;
      if (associatedLabel) {
        if (!associatedLabel.id) associatedLabel.id = "cva-lbl-" + baseId;
        trigger.setAttribute("aria-labelledby", associatedLabel.id);
        menu.setAttribute("aria-labelledby", associatedLabel.id);
        associatedLabel.addEventListener("click", function (ev) {
          ev.preventDefault();
          if (!trigger.disabled) trigger.focus();
        });
      } else if (select.getAttribute("aria-label")) {
        const ariaText = select.getAttribute("aria-label");
        trigger.setAttribute("aria-label", ariaText);
        menu.setAttribute("aria-label", ariaText);
      } else if (select.getAttribute("aria-labelledby")) {
        const labelledBy = select.getAttribute("aria-labelledby");
        trigger.setAttribute("aria-labelledby", labelledBy);
        menu.setAttribute("aria-labelledby", labelledBy);
      }

      let optionButtons = [];
      let activeIdx = -1;
      let isOpen = false;
      let typeAheadBuf = "";
      let typeAheadTimer = null;

      function setActiveIndex(idx) {
        optionButtons.forEach(function (btn, i) {
          btn.classList.toggle("is-active", i === idx);
        });
        activeIdx = idx;
        if (idx >= 0 && optionButtons[idx]) {
          optionButtons[idx].scrollIntoView({ block: "nearest" });
        }
      }

      function findEnabledIndex(startIdx, step) {
        const len = optionButtons.length;
        if (!len) return -1;
        let idx = startIdx;
        for (let count = 0; count < len; count += 1) {
          if (idx < 0) idx = len - 1;
          if (idx >= len) idx = 0;
          if (!optionButtons[idx].disabled) return idx;
          idx += step;
        }
        return -1;
      }

      function syncDisplay() {
        const selectedOpt = select.options[select.selectedIndex] || select.options[0] || null;
        const labelText = selectedOpt ? selectedOpt.textContent.trim() : "";
        valueSpan.textContent = labelText;
        trigger.title = labelText;
        trigger.disabled = Boolean(select.disabled);
        optionButtons.forEach(function (btn) {
          const isSelected = Number(btn.dataset.optionIndex) === select.selectedIndex;
          btn.setAttribute("aria-selected", isSelected ? "true" : "false");
        });
      }

      function selectByIndex(optIndex, closeAfter) {
        const target = select.options[optIndex];
        if (!target || target.disabled) return;
        const changed = select.selectedIndex !== optIndex;
        if (indexDesc && indexDesc.set) {
          indexDesc.set.call(select, optIndex);
        } else {
          select.selectedIndex = optIndex;
        }
        syncDisplay();
        if (closeAfter) controller.close(true);
        if (changed) {
          select.dispatchEvent(new Event("input", { bubbles: true }));
          select.dispatchEvent(new Event("change", { bubbles: true }));
        }
      }

      function appendOptionBtn(opt, optIndex) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "cva-select-option";
        btn.setAttribute("role", "option");
        btn.dataset.optionIndex = String(optIndex);
        btn.disabled = Boolean(opt.disabled);

        const lbl = document.createElement("span");
        lbl.className = "cva-select-option-label";
        lbl.textContent = opt.textContent.trim();
        btn.appendChild(lbl);
        btn.appendChild(createSvgIcon("M5 13l4 4L19 7", "cva-select-check"));

        const btnPos = optionButtons.length;
        btn.addEventListener("mouseenter", function () {
          if (!btn.disabled) setActiveIndex(btnPos);
        });
        btn.addEventListener("click", function (ev) {
          ev.preventDefault();
          ev.stopPropagation();
          selectByIndex(optIndex, true);
        });
        menu.appendChild(btn);
        optionButtons.push(btn);
      }

      function rebuildOptions() {
        menu.textContent = "";
        optionButtons = [];
        let runningIdx = 0;
        Array.from(select.children).forEach(function (child) {
          if (child.tagName === "OPTGROUP") {
            if (child.label) {
              const hdr = document.createElement("div");
              hdr.className = "cva-select-group-label";
              hdr.textContent = child.label;
              menu.appendChild(hdr);
            }
            Array.from(child.children).forEach(function (opt) {
              if (opt.tagName === "OPTION") {
                appendOptionBtn(opt, runningIdx);
                runningIdx += 1;
              }
            });
          } else if (child.tagName === "OPTION") {
            appendOptionBtn(child, runningIdx);
            runningIdx += 1;
          }
        });
        syncDisplay();
      }

      function positionMenu() {
        if (!isOpen) return;
        const rect = trigger.getBoundingClientRect();
        const gap = 4;
        const margin = 12;
        const maxCap = 260;
        const vw = window.innerWidth;
        const vh = window.innerHeight;

        menu.style.minWidth = Math.round(rect.width) + "px";
        menu.style.maxWidth = Math.max(Math.round(rect.width), Math.min(380, vw - margin * 2)) + "px";
        menu.style.maxHeight = maxCap + "px";

        const measured = menu.getBoundingClientRect();
        let left = rect.left;
        if (left + measured.width > vw - margin) {
          left = Math.max(margin, rect.right - measured.width);
        }
        if (left < margin) left = margin;

        const spaceBelow = vh - rect.bottom - gap - margin;
        const spaceAbove = rect.top - gap - margin;
        const naturalH = Math.min(menu.scrollHeight || measured.height, maxCap);

        // Strictly place below trigger (or flip strictly above when near viewport bottom) — never overlapping input
        if (spaceBelow >= Math.min(naturalH, 140) || spaceBelow >= spaceAbove) {
          const allowedH = Math.max(88, Math.min(maxCap, spaceBelow));
          menu.style.maxHeight = Math.floor(allowedH) + "px";
          menu.style.top = Math.round(rect.bottom + gap) + "px";
          menu.dataset.placement = "bottom";
        } else {
          const allowedH = Math.max(88, Math.min(maxCap, spaceAbove));
          menu.style.maxHeight = Math.floor(allowedH) + "px";
          const actualH = Math.min(menu.scrollHeight || measured.height, allowedH);
          menu.style.top = Math.round(Math.max(margin, rect.top - gap - actualH)) + "px";
          menu.dataset.placement = "top";
        }
        menu.style.left = Math.round(left) + "px";
      }

      const controller = {
        trigger: trigger,
        menu: menu,
        position: positionMenu,
        open: function (initialStep) {
          if (trigger.disabled || !optionButtons.length) return;
          if (activeController && activeController !== controller) {
            activeController.close(false);
          }
          isOpen = true;
          activeController = controller;
          menu.hidden = false;
          menu.style.visibility = "hidden";
          positionMenu();
          menu.style.visibility = "";
          trigger.setAttribute("aria-expanded", "true");

          const selectedPos = optionButtons.findIndex(function (b) {
            return Number(b.dataset.optionIndex) === select.selectedIndex;
          });
          let targetIdx = selectedPos >= 0 ? selectedPos : findEnabledIndex(0, 1);
          if (typeof initialStep === "number" && initialStep !== 0 && targetIdx >= 0) {
            targetIdx = findEnabledIndex(targetIdx + initialStep, initialStep);
          }
          setActiveIndex(targetIdx);
        },
        close: function (restoreFocus) {
          if (!isOpen) return;
          isOpen = false;
          menu.hidden = true;
          trigger.setAttribute("aria-expanded", "false");
          if (activeController === controller) activeController = null;
          if (restoreFocus) trigger.focus();
        },
      };

      trigger.addEventListener("click", function (ev) {
        ev.preventDefault();
        if (isOpen) {
          controller.close(false);
        } else {
          controller.open(0);
        }
      });

      trigger.addEventListener("keydown", function (ev) {
        if (trigger.disabled) return;
        if (ev.key === "ArrowDown") {
          ev.preventDefault();
          if (!isOpen) controller.open(0);
          else setActiveIndex(findEnabledIndex(activeIdx + 1, 1));
        } else if (ev.key === "ArrowUp") {
          ev.preventDefault();
          if (!isOpen) controller.open(0);
          else setActiveIndex(findEnabledIndex(activeIdx - 1, -1));
        } else if (ev.key === "Home" && isOpen) {
          ev.preventDefault();
          setActiveIndex(findEnabledIndex(0, 1));
        } else if (ev.key === "End" && isOpen) {
          ev.preventDefault();
          setActiveIndex(findEnabledIndex(optionButtons.length - 1, -1));
        } else if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          if (!isOpen) {
            controller.open(0);
          } else if (activeIdx >= 0 && optionButtons[activeIdx]) {
            selectByIndex(Number(optionButtons[activeIdx].dataset.optionIndex), true);
          }
        } else if (ev.key === "Escape" && isOpen) {
          ev.preventDefault();
          controller.close(true);
        } else if (ev.key === "Tab" && isOpen) {
          controller.close(false);
        } else if (ev.key.length === 1 && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
          clearTimeout(typeAheadTimer);
          typeAheadBuf += ev.key.toLowerCase();
          typeAheadTimer = setTimeout(function () {
            typeAheadBuf = "";
          }, 550);
          const foundIdx = optionButtons.findIndex(function (b) {
            return !b.disabled && b.textContent.trim().toLowerCase().startsWith(typeAheadBuf);
          });
          if (foundIdx >= 0) {
            if (isOpen) setActiveIndex(foundIdx);
            else selectByIndex(Number(optionButtons[foundIdx].dataset.optionIndex), false);
          }
        }
      });

      // Keep custom trigger synchronized with programmatic JS updates (e.g., Reset filters / clip picker)
      if (valueDesc && valueDesc.get && valueDesc.set) {
        Object.defineProperty(select, "value", {
          configurable: true,
          get: function () {
            return valueDesc.get.call(select);
          },
          set: function (val) {
            valueDesc.set.call(select, val);
            syncDisplay();
          },
        });
      }
      if (indexDesc && indexDesc.get && indexDesc.set) {
        Object.defineProperty(select, "selectedIndex", {
          configurable: true,
          get: function () {
            return indexDesc.get.call(select);
          },
          set: function (idx) {
            indexDesc.set.call(select, idx);
            syncDisplay();
          },
        });
      }

      select.addEventListener("change", syncDisplay);
      select.addEventListener("focus", function () {
        if (!trigger.disabled) trigger.focus();
      });
      if (select.form) {
        select.form.addEventListener("reset", function () {
          requestAnimationFrame(syncDisplay);
        });
      }

      if (typeof MutationObserver !== "undefined") {
        const observer = new MutationObserver(function () {
          rebuildOptions();
        });
        observer.observe(select, {
          childList: true,
          subtree: true,
          attributes: true,
          attributeFilter: ["disabled", "selected", "label"],
        });
      }

      rebuildOptions();
    });
  }

  function initDatasetExplorer() {
    const treeEl = document.getElementById("datasetExplorerTree");
    const inspEl = document.getElementById("datasetExplorerInspector");
    if (!treeEl || !inspEl) return;

    const searchEl = document.getElementById("datasetExplorerSearchInput");
    const refreshBtn = document.getElementById("refreshDatasetExplorerBtn");
    const crumbEl = document.getElementById("datasetExplorerBreadcrumb");
    const kindBadge = document.getElementById("datasetExplorerKindBadge");

    const BOX_COLORS = {
      0: "#10b981",
      1: "#06b6d4",
      2: "#3b82f6",
      3: "#f59e0b",
      4: "#8b5cf6",
      5: "#ef4444",
    };

    let treeRoots = [];
    let activePath = "";

    function fmtBytes(bytes) {
      const n = Number(bytes) || 0;
      if (n < 1024) return n + " B";
      if (n < 1024 * 1024) return (n / 1024).toFixed(1) + " KB";
      return (n / (1024 * 1024)).toFixed(2) + " MB";
    }

    function filterTreeNode(node, q) {
      if (!q) return node;
      const hay = ((node.label || node.name || "") + " " + (node.path || "") + " " + (node.description || "")).toLowerCase();
      const kids = Array.isArray(node.children)
        ? node.children.map((c) => filterTreeNode(c, q)).filter(Boolean)
        : [];
      if (hay.includes(q) || kids.length) {
        return Object.assign({}, node, { children: kids });
      }
      return null;
    }

    function renderTree() {
      const q = ((searchEl && searchEl.value) || "").trim().toLowerCase();
      const filteredRoots = treeRoots.map((r) => filterTreeNode(r, q)).filter(Boolean);
      treeEl.innerHTML = "";
      if (!filteredRoots.length) {
        treeEl.innerHTML = '<div class="small cva-muted p-2">No folders or assets match filter.</div>';
        return;
      }

      function buildNodeDom(node, depth) {
        const wrap = document.createElement("div");
        wrap.className = depth === 0 ? "cva-explorer-root-block" : "";
        const btn = document.createElement("button");
        btn.type = "button";
        const nodePath = node.path || "";
        btn.className = "cva-explorer-node-btn" + (nodePath && nodePath === activePath ? " active" : "");
        const titleTxt = node.label || node.name || nodePath;
        const countTag = node.item_count !== undefined
          ? '<span class="cva-soft-badge cva-icon-sky">' + escHtml(node.item_count) + "</span>"
          : (node.size_bytes !== undefined ? '<span class="small cva-muted">' + escHtml(fmtBytes(node.size_bytes)) + "</span>" : "");
        btn.innerHTML =
          '<span class="text-truncate">' + escHtml(titleTxt) + "</span>" + countTag;
        btn.title = node.description || nodePath;

        const kids = Array.isArray(node.children) ? node.children : [];
        let childWrap = null;
        if (kids.length) {
          childWrap = document.createElement("div");
          childWrap.className = "cva-explorer-children" + (depth > 1 && !q ? " d-none" : "");
          kids.forEach((child) => {
            childWrap.appendChild(buildNodeDom(child, depth + 1));
          });
        }

        btn.addEventListener("click", function () {
          if (childWrap && depth > 0) {
            childWrap.classList.toggle("d-none");
          }
          if (node.virtual_split) {
            inspectNode({ virtualSplit: node.virtual_split, path: nodePath, page: 1 });
          } else if (nodePath) {
            inspectNode({ path: nodePath, page: 1 });
          }
        });

        wrap.appendChild(btn);
        if (childWrap) wrap.appendChild(childWrap);
        return wrap;
      }

      filteredRoots.forEach((r) => {
        treeEl.appendChild(buildNodeDom(r, 0));
      });
    }

    async function inspectNode(opts) {
      const pathVal = opts.path || "";
      const vSplit = opts.virtualSplit || "";
      const page = opts.page || 1;
      activePath = pathVal || (vSplit ? "virtual://splits/" + vSplit : "");
      renderTree();

      const qs = new URLSearchParams();
      if (vSplit) qs.set("virtual_split", vSplit);
      else if (pathVal) qs.set("path", pathVal);
      qs.set("page", String(page));
      qs.set("per_page", "50");

      inspEl.innerHTML = '<div class="small cva-muted">Inspecting ' + escHtml(activePath) + "...</div>";
      try {
        const resp = await fetch("/api/dataset/explorer/inspect?" + qs.toString(), {
          headers: { Accept: "application/json" },
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) {
          inspEl.innerHTML = '<div class="cva-live-error-banner">' + escHtml(data.error || "Failed to inspect asset.") + "</div>";
          return;
        }
        if (crumbEl) crumbEl.textContent = data.path || data.name || activePath;
        if (kindBadge) kindBadge.textContent = String(data.preview_kind || data.kind || "asset").toUpperCase();

        const descHtml = data.description
          ? '<div class="cva-info-banner py-2 px-3 mb-3"><div class="small">' + escHtml(data.description) + "</div></div>"
          : "";

        if (data.preview_kind === "directory") {
          let splitMetaHtml = "";
          if (data.class_counts) {
            const pills = Object.entries(data.class_counts)
              .map(([cn, cnt]) => '<span class="cva-soft-badge cva-icon-sky text-capitalize">' + escHtml(cn) + ": " + escHtml(cnt) + "</span>")
              .join(" ");
            splitMetaHtml =
              '<div class="d-flex flex-wrap gap-1 mb-2">' +
              '<span class="cva-soft-badge cva-icon-mint">Frames: ' + escHtml(data.total_items || 0) + "</span> " +
              '<span class="cva-soft-badge cva-icon-lavender">Empty: ' + escHtml(data.empty_frame_count || 0) + "</span> " +
              pills +
              "</div>";
          }
          const items = Array.isArray(data.items) ? data.items : [];
          const totalPages = Math.max(1, Math.ceil((data.total_items || items.length) / (data.per_page || 50)));
          const rowsHtml = items.length
            ? items
                .map((it) => {
                  const extra = it.box_count !== undefined
                    ? (it.has_label_file ? it.box_count + " box(es) · " + (it.label_source || "labeled") : "Unlabeled")
                    : (it.kind === "directory" ? (it.item_count || 0) + " item(s)" : fmtBytes(it.size_bytes));
                  return (
                    '<tr>' +
                    '<td><button type="button" class="cva-explorer-node-btn py-1 px-2 js-exp-item" data-item-path="' + escHtml(it.path) + '">' +
                    "<code>" + escHtml(it.name) + "</code></button></td>" +
                    '<td class="small cva-muted">' + escHtml(it.preview_kind || it.kind) + "</td>" +
                    '<td class="text-end small">' + escHtml(extra) + "</td>" +
                    "</tr>"
                  );
                })
                .join("")
            : '<tr><td colspan="3" class="text-center cva-muted py-3">Folder is empty.</td></tr>';

          inspEl.innerHTML =
            descHtml +
            splitMetaHtml +
            '<div class="table-responsive"><table class="table table-sm align-middle mb-2">' +
            "<thead><tr><th>Name</th><th>Type</th><th class=\"text-end\">Details</th></tr></thead>" +
            "<tbody>" + rowsHtml + "</tbody></table></div>" +
            '<div class="d-flex justify-content-between align-items-center mt-2">' +
            '<button type="button" class="cva-btn-ghost py-0 px-2" id="expPrevPageBtn" ' + (page <= 1 ? "disabled" : "") + ">Prev</button>" +
            '<span class="small cva-muted">Page ' + escHtml(page) + " / " + escHtml(totalPages) + " (" + escHtml(data.total_items || 0) + " items)</span>" +
            '<button type="button" class="cva-btn-ghost py-0 px-2" id="expNextPageBtn" ' + (page >= totalPages ? "disabled" : "") + ">Next</button>" +
            "</div>";

          inspEl.querySelectorAll(".js-exp-item").forEach((b) => {
            b.addEventListener("click", function () {
              inspectNode({ path: b.getAttribute("data-item-path") || "", page: 1 });
            });
          });
          const pBtn = document.getElementById("expPrevPageBtn");
          const nBtn = document.getElementById("expNextPageBtn");
          if (pBtn) pBtn.addEventListener("click", () => page > 1 && inspectNode({ path: pathVal, virtualSplit: vSplit, page: page - 1 }));
          if (nBtn) nBtn.addEventListener("click", () => page < totalPages && inspectNode({ path: pathVal, virtualSplit: vSplit, page: page + 1 }));
          return;
        }

        if (data.preview_kind === "image") {
          const prov = data.provenance || {};
          inspEl.innerHTML =
            descHtml +
            '<div class="d-flex flex-wrap gap-1 mb-2">' +
            '<span class="cva-soft-badge cva-icon-lavender">Split: ' + escHtml(data.split || "unassigned") + "</span>" +
            '<span class="cva-soft-badge cva-icon-sky">' + escHtml(data.width || 0) + "×" + escHtml(data.height || 0) + " · " + escHtml(fmtBytes(data.size_bytes)) + "</span>" +
            '<span class="cva-soft-badge ' + (data.has_label_file ? "cva-icon-mint" : "cva-icon-peach") + '">' +
            (data.has_label_file ? escHtml(data.box_count) + " YOLO box(es)" : "No .txt label file") + "</span>" +
            (prov.label_source ? '<span class="cva-soft-badge cva-icon-sky">Source: ' + escHtml(prov.label_source) + (prov.reviewed ? " · Reviewed" : "") + "</span>" : "") +
            (prov.condition ? '<span class="cva-soft-badge cva-icon-lavender">Condition: ' + escHtml(prov.condition) + "</span>" : "") +
            "</div>" +
            '<div class="cva-explorer-img-stage mb-2">' +
            '<img id="expPreviewImg" src="' + escHtml(data.media_url) + '" alt="' + escHtml(data.name) + '">' +
            '<canvas id="expPreviewBoxCanvas"></canvas>' +
            "</div>" +
            (data.has_label_file
              ? '<div class="small fw-semibold mb-1">Paired YOLO Label (<code>' + escHtml(data.label_path || "labels/*.txt") + "</code>)</div>" +
                '<pre class="cva-log-viewer mb-0">' + escHtml(data.label_text || "(0-box verified hard-negative empty file)") + "</pre>"
              : "");

          const imgEl = document.getElementById("expPreviewImg");
          const cnvEl = document.getElementById("expPreviewBoxCanvas");
          if (imgEl && cnvEl && Array.isArray(data.boxes)) {
            const drawExpBoxes = function () {
              cnvEl.width = imgEl.clientWidth || imgEl.naturalWidth || 640;
              cnvEl.height = imgEl.clientHeight || imgEl.naturalHeight || 360;
              const ictx = cnvEl.getContext("2d");
              ictx.clearRect(0, 0, cnvEl.width, cnvEl.height);
              data.boxes.forEach((b) => {
                const x = (b.xc - b.w * 0.5) * cnvEl.width;
                const y = (b.yc - b.h * 0.5) * cnvEl.height;
                const bw = b.w * cnvEl.width;
                const bh = b.h * cnvEl.height;
                const col = BOX_COLORS[b.class_id] || "#3b82f6";
                ictx.strokeStyle = col;
                ictx.lineWidth = 2;
                ictx.strokeRect(x, y, bw, bh);
                ictx.fillStyle = col;
                const lbl = b.class_name || String(b.class_id);
                ictx.fillRect(x, Math.max(0, y - 16), lbl.length * 7 + 10, 16);
                ictx.fillStyle = "#ffffff";
                ictx.font = "600 11px sans-serif";
                ictx.fillText(lbl, x + 4, Math.max(12, y - 4));
              });
            };
            imgEl.addEventListener("load", drawExpBoxes);
            if (imgEl.complete && imgEl.naturalWidth > 0) {
              drawExpBoxes();
            }
          }
          return;
        }

        if (data.preview_kind === "video") {
          const vm = data.video_meta || {};
          inspEl.innerHTML =
            descHtml +
            '<div class="d-flex flex-wrap gap-1 mb-2">' +
            '<span class="cva-soft-badge cva-icon-sky">' + escHtml(vm.width || 0) + "×" + escHtml(vm.height || 0) + "</span>" +
            '<span class="cva-soft-badge cva-icon-mint">' + escHtml(Number(vm.fps || 0).toFixed(2)) + " FPS</span>" +
            '<span class="cva-soft-badge cva-icon-lavender">' + escHtml(Number(vm.duration_s || 0).toFixed(1)) + "s · " + escHtml(vm.frame_count || 0) + " frames</span>" +
            '<span class="cva-soft-badge cva-icon-sky">' + escHtml(fmtBytes(data.size_bytes)) + "</span>" +
            '<a class="cva-action-pill ms-auto" href="/?clip=' + encodeURIComponent(data.path) + '">Open in Live Monitor</a>' +
            '<a class="cva-action-pill" href="/annotate?clip=' + encodeURIComponent(data.path) + '">Sample in Frames &amp; Auto-Label</a>' +
            "</div>" +
            '<video class="cva-video-frame" controls preload="metadata" src="' + escHtml(data.media_url) + '"></video>';
          return;
        }

        if (data.preview_kind === "weight") {
          const wm = data.weight_meta || {};
          inspEl.innerHTML =
            descHtml +
            '<div class="cva-resource-item">' +
            "<div>" +
            '<div class="fw-semibold small"><code>' + escHtml(data.path) + "</code></div>" +
            '<div class="small cva-muted mt-1">Size: <strong>' + escHtml(wm.size_mb || 0) + ' MB</strong> · Header SHA-256: <code>' + escHtml(wm.header_sha256_16 || "—") + "</code></div>" +
            '<div class="small cva-muted mt-1">Registered DB Detector Entries: <strong>' + escHtml((wm.registered_models || []).length) + "</strong></div>" +
            "</div></div>";
          return;
        }

        // Default: text / manifest / CSV / log preview
        inspEl.innerHTML =
          descHtml +
          '<div class="d-flex justify-content-between align-items-center mb-1">' +
          '<span class="small cva-muted">' + escHtml(data.line_count || 0) + " lines · " + escHtml(fmtBytes(data.size_bytes)) + (data.truncated ? " (showing first 64 KB)" : "") + "</span>" +
          "</div>" +
          '<pre class="cva-log-viewer" style="max-height: 430px;">' + escHtml(data.text_content || "") + "</pre>";
      } catch (_err) {
        inspEl.innerHTML = '<div class="cva-live-error-banner">Network error while loading explorer node.</div>';
      }
    }

    async function loadTree() {
      try {
        const resp = await fetch("/api/dataset/explorer/tree", {
          headers: { Accept: "application/json" },
        });
        if (!resp.ok) return;
        const payload = await resp.json();
        treeRoots = Array.isArray(payload.roots) ? payload.roots : [];
        renderTree();
      } catch (_e) {}
    }

    if (searchEl) searchEl.addEventListener("input", renderTree);
    if (refreshBtn) refreshBtn.addEventListener("click", loadTree);
    loadTree();
  }

  document.addEventListener("DOMContentLoaded", function () {
    initCustomSelects();
    bindThemeToggle();
    bindSidebarSearch();
    bindMobileSidebarDrawer();
    bindWorkspaceTabs();
    startLivePolling();
    initEventsExplorer();
    initReportsCharts();
    bindPipelineForms();
    initDatasetExplorer();
  });
})();
