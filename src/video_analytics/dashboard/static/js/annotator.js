/* Source Clip Sampler, Resilient COCO Auto-Label & Interactive Mouse/Touch Box Editor (SPEC-015) */
(function () {
  "use strict";

  const PAGE_SIZE = 40;
  const AUTO_LABEL_CHUNK = 8;
  const HANDLE_RADIUS_PX = 6;
  const HANDLE_HIT_PX = 12;
  const MIN_ZOOM = 1;
  const MAX_ZOOM = 8;
  const TOOLBAR_ZOOM_STEP = 0.5;
  const WHEEL_ZOOM_STEP = 0.25;
  const MIN_BOX_NORM = 0.004;
  const CLASS_COLORS = {
    0: "#10b981",
    1: "#06b6d4",
    2: "#3b82f6",
    3: "#f59e0b",
    4: "#8b5cf6",
    5: "#ef4444",
  };

  function clampZoomValue(nextZoom) {
    const clamped = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, Number(nextZoom) || MIN_ZOOM));
    return Math.abs(clamped - MIN_ZOOM) < 0.001 ? MIN_ZOOM : clamped;
  }

  function clampPanCoords(px, py, z, w, h) {
    const width = Math.max(0, Number(w) || 0);
    const height = Math.max(0, Number(h) || 0);
    const zoom = clampZoomValue(z);
    if (zoom <= MIN_ZOOM) {
      return { panX: 0, panY: 0 };
    }
    const maxNegX = Math.max(0, width * (zoom - 1));
    const maxNegY = Math.max(0, height * (zoom - 1));
    return {
      panX: Math.max(-maxNegX, Math.min(0, Number(px) || 0)),
      panY: Math.max(-maxNegY, Math.min(0, Number(py) || 0)),
    };
  }

  function zoomAtPoint(params) {
    const p = params || {};
    const width = Math.max(1, Number(p.width) || 1);
    const height = Math.max(1, Number(p.height) || 1);
    const z0 = clampZoomValue(p.zoomLevel);
    const z1 = clampZoomValue(p.nextZoom);
    if (z1 <= MIN_ZOOM) {
      return { zoomLevel: MIN_ZOOM, panX: 0, panY: 0 };
    }
    const ax = Number.isFinite(p.anchorRawX)
      ? Math.max(0, Math.min(width, p.anchorRawX))
      : width * 0.5;
    const ay = Number.isFinite(p.anchorRawY)
      ? Math.max(0, Math.min(height, p.anchorRawY))
      : height * 0.5;
    const curPanX = Number(p.panX) || 0;
    const curPanY = Number(p.panY) || 0;
    const wx = (ax - curPanX) / z0;
    const wy = (ay - curPanY) / z0;
    const nextPanX = ax - wx * z1;
    const nextPanY = ay - wy * z1;
    const clamped = clampPanCoords(nextPanX, nextPanY, z1, width, height);
    return {
      zoomLevel: z1,
      panX: clamped.panX,
      panY: clamped.panY,
    };
  }

  function pointerToWorld(params) {
    const p = params || {};
    const rect = p.rect || { left: 0, top: 0, width: p.width || 1, height: p.height || 1 };
    const width = Math.max(1, Number(p.width) || 1);
    const height = Math.max(1, Number(p.height) || 1);
    const zoom = clampZoomValue(p.zoomLevel);
    const curPanX = Number(p.panX) || 0;
    const curPanY = Number(p.panY) || 0;
    const sx = rect.width > 0 ? width / rect.width : 1;
    const sy = rect.height > 0 ? height / rect.height : 1;
    const rawX = ((Number(p.clientX) || 0) - (Number(rect.left) || 0)) * sx;
    const rawY = ((Number(p.clientY) || 0) - (Number(rect.top) || 0)) * sy;
    const wx = (rawX - curPanX) / zoom;
    const wy = (rawY - curPanY) / zoom;
    return {
      x: Math.max(0, Math.min(width, wx)),
      y: Math.max(0, Math.min(height, wy)),
      wx: wx,
      wy: wy,
      rawX: rawX,
      rawY: rawY,
      sx: sx,
      sy: sy,
      scale: ((sx + sy) * 0.5) / zoom,
    };
  }

  function worldNormToCanvas(params) {
    const p = params || {};
    const width = Math.max(1, Number(p.width) || 1);
    const height = Math.max(1, Number(p.height) || 1);
    const zoom = clampZoomValue(p.zoomLevel);
    const curPanX = Number(p.panX) || 0;
    const curPanY = Number(p.panY) || 0;
    const wx = (Number(p.nx) || 0) * width;
    const wy = (Number(p.ny) || 0) * height;
    return {
      wx: wx,
      wy: wy,
      rawX: wx * zoom + curPanX,
      rawY: wy * zoom + curPanY,
    };
  }

  if (typeof window !== "undefined") {
    window.CVAAnnotatorViewport = Object.freeze({
      MIN_ZOOM: MIN_ZOOM,
      MAX_ZOOM: MAX_ZOOM,
      TOOLBAR_ZOOM_STEP: TOOLBAR_ZOOM_STEP,
      WHEEL_ZOOM_STEP: WHEEL_ZOOM_STEP,
      MIN_BOX_NORM: MIN_BOX_NORM,
      clampPan: clampPanCoords,
      zoomAtPoint: zoomAtPoint,
      pointerToWorld: pointerToWorld,
      worldNormToCanvas: worldNormToCanvas,
    });
  }

  function getCsrfToken() {
    const meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute("content") : "";
  }

  function escHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function clamp01(v) {
    return Math.max(0, Math.min(1, Number(v) || 0));
  }

  function cloneBoxes(boxes) {
    if (!Array.isArray(boxes)) return [];
    return boxes.map((b) => ({
      class_id: Number(b.class_id) || 0,
      xc: clamp01(b.xc),
      yc: clamp01(b.yc),
      w: Math.max(MIN_BOX_NORM, clamp01(b.w)),
      h: Math.max(MIN_BOX_NORM, clamp01(b.h)),
    }));
  }

  function boxToRectNorm(b) {
    const x1 = clamp01(b.xc - b.w * 0.5);
    const y1 = clamp01(b.yc - b.h * 0.5);
    const x2 = clamp01(b.xc + b.w * 0.5);
    const y2 = clamp01(b.yc + b.h * 0.5);
    return { x1, y1, x2, y2 };
  }

  function rectNormToBox(classId, x1, y1, x2, y2) {
    const lx = clamp01(Math.min(x1, x2));
    const rx = clamp01(Math.max(x1, x2));
    const ty = clamp01(Math.min(y1, y2));
    const by = clamp01(Math.max(y1, y2));
    const w = Math.max(MIN_BOX_NORM, rx - lx);
    const h = Math.max(MIN_BOX_NORM, by - ty);
    return {
      class_id: Number(classId) || 0,
      xc: Number(clamp01(lx + w * 0.5).toFixed(6)),
      yc: Number(clamp01(ty + h * 0.5).toFixed(6)),
      w: Number(Math.min(1, w).toFixed(6)),
      h: Number(Math.min(1, h).toFixed(6)),
    };
  }

  function formatShortFrameLabel(imageName, condition) {
    const raw = String(imageName || "");
    const m = raw.match(/_(f\d{4,6})(?:_syn_(night|fog|rain))?/i);
    if (m) {
      const tag = m[2] ? m[2] : (condition || "day");
      return { primary: m[1], tag: tag };
    }
    const base = raw.replace(/\.[^.]+$/, "");
    return {
      primary: base.length > 22 ? base.slice(0, 19) + "..." : base,
      tag: condition || "day",
    };
  }

  async function apiJson(url, method, payload) {
    const opts = {
      method: method || "GET",
      headers: {
        Accept: "application/json",
        "X-CSRF-Token": getCsrfToken(),
      },
    };
    if (payload !== undefined) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(payload);
    }
    const resp = await fetch(url, opts);
    const data = await resp.json().catch(() => ({}));
    return { ok: resp.ok, status: resp.status, data };
  }

  document.addEventListener("DOMContentLoaded", function () {
    const canvas = document.getElementById("annotationPreviewCanvas");
    const initEl = document.getElementById("annotateInitialData");
    if (!canvas || !initEl) return;

    const ctx = canvas.getContext("2d");
    const initial = JSON.parse(initEl.textContent || "{}");
    const campusClasses = initial.campus_classes || {
      0: "person",
      1: "bicycle",
      2: "car",
      3: "motorcycle",
      4: "bus",
      5: "truck",
    };

    let frames = Array.isArray(initial.frames) ? initial.frames : [];
    let currentFilter = "all";
    let currentSearch = "";
    let currentQueuePage = 1;
    let activeFrameIdx = frames.length ? 0 : -1;
    let loadedImg = null;
    let isBusy = false;

    let draftBoxes = [];
    let draftCondition = "day";
    let selectedBoxIdx = -1;
    let activeDrawClassId = 2;
    let isDirty = false;
    let dragState = null;
    let undoStack = [];
    let redoStack = [];
    let zoomLevel = 1;
    let panX = 0;
    let panY = 0;
    let toolMode = "draw";
    let spacePanActive = false;
    let isPointerOverCanvas = false;
    let imageLoadToken = 0;

    const feedbackEl = document.getElementById("annotateFeedback");
    const frameListEl = document.getElementById("frameListContainer");
    const frameCountBadge = document.getElementById("frameCountBadge");
    const activeFrameTitle = document.getElementById("activeFrameTitle");
    const activeFramePos = document.getElementById("activeFramePos");
    const activeFrameSplitBadge = document.getElementById("activeFrameSplitBadge");
    const activeFrameProvBadge = document.getElementById("activeFrameProvenanceBadge");
    const saveStateBadge = document.getElementById("annotationSaveStateBadge");
    const undoBtn = document.getElementById("undoBoxBtn");
    const redoBtn = document.getElementById("redoBoxBtn");
    const panToolToggleBtn = document.getElementById("panToolToggleBtn");
    const zoomOutBtn = document.getElementById("zoomOutCanvasBtn");
    const zoomResetBtn = document.getElementById("zoomResetCanvasBtn");
    const zoomInBtn = document.getElementById("zoomInCanvasBtn");
    const zoomReadoutLabel = document.getElementById("zoomReadoutLabel");
    const saveBtn = document.getElementById("saveAnnotationBtn");
    const saveNextBtn = document.getElementById("saveAndNextAnnotationBtn");
    const markEmptyBtn = document.getElementById("markEmptyFrameBtn");
    const deleteBoxBtn = document.getElementById("deleteSelectedBoxBtn");
    const activeCondSelect = document.getElementById("activeFrameConditionSelect");
    const acceptFrameBtn = document.getElementById("acceptFrameReviewBtn");
    const acceptAllFramesBtn = document.getElementById("acceptAllFramesReviewBtn");
    const activeFrameLegend = document.getElementById("activeFrameLegend");
    const boxCountEl = document.getElementById("inspectorBoxCount");
    const videoInput = document.getElementById("extractVideoInput");
    const nativeFpsInput = document.getElementById("extractNativeFps");
    const sampleFpsInput = document.getElementById("extractSampleFps");
    const strideBadge = document.getElementById("computedStrideBadge");
    const clipMetaReadout = document.getElementById("selectedClipMetaReadout");
    const batchToggleBtn = document.getElementById("toggleMultiClipBatchBtn");
    const batchTray = document.getElementById("multiClipBatchTray");
    const frameSearchInput = document.getElementById("frameSearchInput");
    const framePrevPageBtn = document.getElementById("framePrevPageBtn");
    const frameNextPageBtn = document.getElementById("frameNextPageBtn");
    const framePageReadout = document.getElementById("framePageReadout");
    const countEventSummary = document.getElementById("countEventSummary");
    const countEventCountBadge = document.getElementById("countEventCountBadge");
    const countEventClipSelect = document.getElementById("countEventClipSelect");
    const countEventImportForm = document.getElementById("countEventImportForm");
    const countEventFileInput = document.getElementById("countEventFileInput");
    const countEventImportBtn = document.getElementById("countEventImportBtn");
    const countEventImportFeedback = document.getElementById("countEventImportFeedback");

    function buildSampledClipMap() {
      const byClipId = {};
      frames.forEach((fr) => {
        const cid = String(fr && fr.clip_id ? fr.clip_id : "").trim();
        if (!cid || byClipId[cid]) return;
        const src = String(fr.source_video || fr.image_name || cid);
        const parts = src.split("/");
        byClipId[cid] = parts[parts.length - 1] || cid;
      });
      return byClipId;
    }

    function syncCountEventClipSelect() {
      if (!countEventClipSelect) return;
      const prev = countEventClipSelect.value;
      const byClipId = buildSampledClipMap();
      const ids = Object.keys(byClipId);
      countEventClipSelect.innerHTML = "";
      if (!ids.length) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "Sample frames from a clip first to populate clip IDs";
        countEventClipSelect.appendChild(opt);
        return;
      }
      ids.forEach((cid) => {
        const opt = document.createElement("option");
        opt.value = cid;
        opt.textContent = byClipId[cid] + " (" + cid + ")";
        countEventClipSelect.appendChild(opt);
      });
      if (prev && byClipId[prev]) countEventClipSelect.value = prev;
    }

    function formatCountBreakdown(row) {
      const byDir = row.class_direction_counts || {};
      const byCls = row.class_counts || {};
      const dirKeys = Object.keys(byDir);
      if (dirKeys.length) {
        return dirKeys
          .map((cls) => {
            const d = byDir[cls] || {};
            return cls + ": " + Number(d.IN || 0) + " IN / " + Number(d.OUT || 0) + " OUT";
          })
          .join(", ");
      }
      const clsKeys = Object.keys(byCls);
      if (clsKeys.length) {
        return clsKeys.map((cls) => cls + ": " + Number(byCls[cls] || 0)).join(", ");
      }
      return "";
    }

    async function refreshCountEventSummary() {
      if (!countEventSummary) return;
      const resp = await apiJson("/api/annotate/count-events", "GET");
      if (!resp.ok) {
        countEventSummary.textContent = resp.data.error || "Could not load event sidecar summary.";
        return;
      }
      const rows = resp.data.events || [];
      const clipMap = buildSampledClipMap();
      if (countEventCountBadge) {
        countEventCountBadge.textContent = rows.length + (rows.length === 1 ? " clip" : " clips");
      }
      if (!rows.length) {
        countEventSummary.textContent = "No count-event CSVs imported yet.";
        return;
      }
      countEventSummary.innerHTML = rows
        .map((row) => {
          const humanName = clipMap[row.clip_id] || row.clip_id;
          const breakdown = formatCountBreakdown(row);
          return (
            '<div class="py-1 border-bottom" style="border-color: var(--cva-border-soft) !important;">' +
            "<strong>" + escHtml(humanName) + "</strong> " +
            '<code class="small">' + escHtml(row.clip_id) + "</code> · " +
            escHtml(String(row.event_count)) + " events · " +
            '<code class="small">' + escHtml(String(row.sha256 || "").slice(0, 12)) + "</code>" +
            (breakdown ? '<div class="cva-muted">' + escHtml(breakdown) + "</div>" : "") +
            "</div>"
          );
        })
        .join("");
    }

    if (countEventImportForm) {
      countEventImportForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        if (isBusy) return;
        const clipId = countEventClipSelect ? countEventClipSelect.value.trim() : "";
        const file = countEventFileInput && countEventFileInput.files ? countEventFileInput.files[0] : null;
        if (!clipId || !file) {
          if (countEventImportFeedback) {
            countEventImportFeedback.textContent = "Select a sampled clip and choose a .csv count-event file first.";
            countEventImportFeedback.classList.add("cva-text-danger");
          }
          return;
        }
        const fd = new FormData();
        fd.append("clip_id", clipId);
        fd.append("file", file);
        if (countEventImportBtn) countEventImportBtn.disabled = true;
        if (countEventImportFeedback) {
          countEventImportFeedback.classList.remove("cva-text-danger");
          countEventImportFeedback.textContent = "Validating and importing count-event CSV...";
        }
        try {
          const resp = await fetch("/api/annotate/count-events/import", {
            method: "POST",
            headers: { "X-CSRF-Token": getCsrfToken() },
            body: fd,
          });
          const data = await resp.json().catch(() => ({}));
          if (!resp.ok) {
            if (countEventImportFeedback) {
              countEventImportFeedback.textContent = "Atomic reject (" + resp.status + "): " + (data.error || "Invalid CSV.");
              countEventImportFeedback.classList.add("cva-text-danger");
            }
            setFeedback(data.error || "Count-event CSV import failed.", true);
            return;
          }
          if (countEventFileInput) countEventFileInput.value = "";
          if (countEventImportFeedback) {
            countEventImportFeedback.classList.remove("cva-text-danger");
            countEventImportFeedback.textContent =
              "Imported " + Number(data.event_count || 0) + " crossing events for " + clipId + " (SHA-256 " + String(data.sha256 || "").slice(0, 12) + ").";
          }
          await refreshCountEventSummary();
          setFeedback("Imported local count-event CSV (" + Number(data.event_count || 0) + " events).", false);
        } catch (err) {
          if (countEventImportFeedback) {
            countEventImportFeedback.textContent = "Network error importing CSV: " + String(err);
            countEventImportFeedback.classList.add("cva-text-danger");
          }
        } finally {
          if (countEventImportBtn) countEventImportBtn.disabled = false;
        }
      });
    }

    syncCountEventClipSelect();
    refreshCountEventSummary();

    function isFrameLabeled(fr) {
      return Boolean(fr && fr.has_label_file);
    }

    function setFeedback(msg, isError) {
      if (!feedbackEl) return;
      feedbackEl.textContent = msg;
      feedbackEl.classList.toggle("cva-text-danger", Boolean(isError));
    }

    function pushUndoSnapshot() {
      undoStack.push(JSON.stringify(draftBoxes));
      if (undoStack.length > 50) undoStack.shift();
      redoStack = [];
      syncSaveStateUI();
    }

    function undoCanvasEdit() {
      if (!undoStack.length) return;
      redoStack.push(JSON.stringify(draftBoxes));
      draftBoxes = cloneBoxes(JSON.parse(undoStack.pop()));
      selectedBoxIdx = -1;
      markDirty(true);
      renderCanvasEditor();
      setFeedback("Undid last bounding box edit.", false);
    }

    function redoCanvasEdit() {
      if (!redoStack.length) return;
      undoStack.push(JSON.stringify(draftBoxes));
      draftBoxes = cloneBoxes(JSON.parse(redoStack.pop()));
      selectedBoxIdx = -1;
      markDirty(true);
      renderCanvasEditor();
      setFeedback("Redid bounding box edit.", false);
    }

    function isHandModeActive() {
      return toolMode === "pan" || spacePanActive;
    }

    function syncCanvasCursor(pt) {
      if (dragState && dragState.mode === "pan") {
        canvas.style.cursor = "grabbing";
        return;
      }
      if (isHandModeActive()) {
        canvas.style.cursor = "grab";
        return;
      }
      if (pt) {
        const hitTol = HANDLE_HIT_PX * pt.scale;
        if (selectedBoxIdx >= 0 && draftBoxes[selectedBoxIdx]) {
          const hKey = hitTestHandle(draftBoxes[selectedBoxIdx], pt.x, pt.y, hitTol);
          if (hKey) {
            canvas.style.cursor = handleCursorForKey(hKey);
            return;
          }
        }
        canvas.style.cursor = hitTestBoxIndex(pt.x, pt.y) >= 0 ? "move" : "crosshair";
        return;
      }
      canvas.style.cursor = "crosshair";
    }

    function setToolMode(nextMode) {
      toolMode = nextMode === "pan" ? "pan" : "draw";
      if (panToolToggleBtn) {
        panToolToggleBtn.classList.toggle("active", toolMode === "pan");
        panToolToggleBtn.setAttribute("aria-pressed", toolMode === "pan" ? "true" : "false");
      }
      syncCanvasCursor();
    }

    function syncZoomUI() {
      if (zoomReadoutLabel) zoomReadoutLabel.textContent = Math.round(zoomLevel * 100) + "%";
      if (zoomOutBtn) zoomOutBtn.disabled = zoomLevel <= MIN_ZOOM;
      if (zoomInBtn) zoomInBtn.disabled = zoomLevel >= MAX_ZOOM;
    }

    function clampPan() {
      const maxX = Math.max(0, canvas.width * (zoomLevel - 1));
      const maxY = Math.max(0, canvas.height * (zoomLevel - 1));
      panX = Math.max(-maxX, Math.min(0, panX));
      panY = Math.max(-maxY, Math.min(0, panY));
    }

    function setZoomLevel(nextZoom, anchorRawX, anchorRawY) {
      const z0 = zoomLevel;
      let z1 = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, Number(nextZoom) || MIN_ZOOM));
      if (Math.abs(z1 - MIN_ZOOM) < 0.001) z1 = MIN_ZOOM;
      if (z1 <= MIN_ZOOM) {
        zoomLevel = MIN_ZOOM;
        panX = 0;
        panY = 0;
      } else {
        const ax = Number.isFinite(anchorRawX)
          ? Math.max(0, Math.min(canvas.width, anchorRawX))
          : canvas.width * 0.5;
        const ay = Number.isFinite(anchorRawY)
          ? Math.max(0, Math.min(canvas.height, anchorRawY))
          : canvas.height * 0.5;
        const wx = (ax - panX) / z0;
        const wy = (ay - panY) / z0;
        zoomLevel = z1;
        panX = ax - wx * z1;
        panY = ay - wy * z1;
        clampPan();
      }
      syncZoomUI();
      syncCanvasCursor();
      renderCanvasEditor();
    }

    function confirmDiscardDirty(targetLabel, onProceed) {
      if (!isDirty || activeFrameIdx < 0 || !frames[activeFrameIdx]) {
        onProceed();
        return;
      }
      const curName = frames[activeFrameIdx].image_name || "current frame";
      const msg = "You have unsaved bounding box edits on " + curName + ". Discard them and switch to " + targetLabel + "?";
      if (typeof window.cvaConfirm === "function") {
        window.cvaConfirm({
          title: "Discard Unsaved Canvas Edits?",
          message: msg,
          confirmLabel: "Discard & Switch",
          danger: true,
        }).then((ok) => {
          if (ok) onProceed();
        });
      } else if (window.confirm(msg)) {
        onProceed();
      }
    }

    window.addEventListener("beforeunload", function (ev) {
      if (isDirty) {
        ev.preventDefault();
        ev.returnValue = "";
      }
    });

    function syncSaveStateUI() {
      if (deleteBoxBtn) {
        deleteBoxBtn.disabled = isBusy || selectedBoxIdx < 0 || selectedBoxIdx >= draftBoxes.length;
      }
      if (undoBtn) undoBtn.disabled = isBusy || !undoStack.length;
      if (redoBtn) redoBtn.disabled = isBusy || !redoStack.length;
      const hasActive = activeFrameIdx >= 0 && Boolean(frames[activeFrameIdx]);
      if (saveBtn) saveBtn.disabled = isBusy || !hasActive;
      if (saveNextBtn) saveNextBtn.disabled = isBusy || !hasActive;
      if (markEmptyBtn) markEmptyBtn.disabled = isBusy || !hasActive;
      if (!saveStateBadge) return;
      if (!hasActive) {
        saveStateBadge.classList.add("d-none");
        return;
      }
      saveStateBadge.classList.remove("d-none", "cva-icon-mint", "cva-icon-peach");
      if (isDirty) {
        saveStateBadge.textContent = "Unsaved edits";
        saveStateBadge.classList.add("cva-icon-peach");
      } else {
        saveStateBadge.textContent = "Saved";
        saveStateBadge.classList.add("cva-icon-mint");
      }
    }

    function markDirty(dirty) {
      isDirty = Boolean(dirty);
      syncSaveStateUI();
    }

    function setBusy(busy, label) {
      isBusy = busy;
      [
        "extractSubmitBtn",
        "autoLabelCurrentBtn",
        "autoLabelUnlabeledBtn",
        "finalizeDatasetBtn",
        "cvatImportZipBtn",
        "directYoloZipBtn",
        "acceptFrameReviewBtn",
        "acceptAllFramesReviewBtn",
        "saveAnnotationBtn",
        "saveAndNextAnnotationBtn",
        "markEmptyFrameBtn",
      ].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.disabled = busy;
      });
      syncSaveStateUI();
      if (busy && label) setFeedback(label, false);
    }

    function updateStridePreview() {
      if (!strideBadge || !nativeFpsInput || !sampleFpsInput) return;
      const n = Number(nativeFpsInput.value || 25);
      const s = Number(sampleFpsInput.value || 2);
      const stride = s > 0 ? Math.max(1, Math.round(n / s)) : 1;
      strideBadge.textContent = "Stride ×" + stride;
    }

    async function syncSelectedClipMeta() {
      if (!videoInput) return;
      const val = videoInput.value || "";
      if (!val) return;
      const selOpt = videoInput.selectedOptions && videoInput.selectedOptions[0];
      if (selOpt && selOpt.getAttribute("data-fps")) {
        const fps = Number(selOpt.getAttribute("data-fps") || 0);
        const w = selOpt.getAttribute("data-width") || "—";
        const h = selOpt.getAttribute("data-height") || "—";
        const dur = Number(selOpt.getAttribute("data-duration") || 0);
        const ext = selOpt.getAttribute("data-extracted") || "0";
        if (fps > 0 && nativeFpsInput) {
          nativeFpsInput.value = fps.toFixed(2);
          updateStridePreview();
        }
        if (clipMetaReadout) {
          clipMetaReadout.textContent =
            "Probed: " + w + "×" + h + " @ " + fps.toFixed(2) + " FPS · " + dur.toFixed(1) + "s · " + ext + " sampled";
        }
        return;
      }
      const res = await apiJson("/api/annotate/clip-info?video_path=" + encodeURIComponent(val), "GET");
      if (res.ok && res.data) {
        if (res.data.fps && nativeFpsInput) {
          nativeFpsInput.value = Number(res.data.fps).toFixed(2);
          updateStridePreview();
        }
        if (clipMetaReadout) {
          clipMetaReadout.textContent =
            "Probed: " +
            res.data.width +
            "×" +
            res.data.height +
            " @ " +
            Number(res.data.fps || 0).toFixed(2) +
            " FPS · " +
            Number(res.data.duration_s || 0).toFixed(1) +
            "s · " +
            (res.data.extracted_frames_count || 0) +
            " sampled";
        }
      }
    }

    if (nativeFpsInput) nativeFpsInput.addEventListener("input", updateStridePreview);
    if (sampleFpsInput) sampleFpsInput.addEventListener("input", updateStridePreview);
    if (videoInput) videoInput.addEventListener("change", syncSelectedClipMeta);

    if (batchToggleBtn && batchTray) {
      batchToggleBtn.addEventListener("click", function () {
        batchTray.classList.toggle("d-none");
      });
    }
    const selThreeBtn = document.getElementById("selectThreeClipsBtn");
    const selAllBtn = document.getElementById("selectAllClipsBtn");
    const clrBatchBtn = document.getElementById("clearBatchClipsBtn");
    const extractModeBadge = document.getElementById("extractModeIndicator");
    const extractSubmitBtn = document.getElementById("extractSubmitBtn");
    const extractCondEl = document.getElementById("extractConditionSelect");
    const extractLightEl = document.getElementById("lightingBucketSelect");

    function getBatchChecks() {
      return Array.from(document.querySelectorAll(".js-batch-clip-check"));
    }

    function syncExtractModeIndicator() {
      const checkedCount = getBatchChecks().filter((c) => c.checked).length;
      if (extractModeBadge) {
        extractModeBadge.textContent = checkedCount > 0 ? "Batch Mode (" + checkedCount + " clips)" : "Single Clip Mode";
        extractModeBadge.className = "cva-soft-badge " + (checkedCount > 0 ? "cva-icon-mint" : "cva-icon-sky");
      }
      if (extractSubmitBtn) {
        const span = extractSubmitBtn.querySelector("span");
        if (span) span.textContent = checkedCount > 0 ? "Extract " + checkedCount + " Clips" : "Extract Frames";
      }
    }

    function syncConditionToLightingBucket() {
      if (!extractCondEl || !extractLightEl) return;
      const condVal = String(extractCondEl.value || "").toLowerCase();
      extractLightEl.value = condVal === "night" || condVal === "low_light" ? "low_light" : "day";
    }

    if (extractCondEl) {
      extractCondEl.addEventListener("change", syncConditionToLightingBucket);
    }
    getBatchChecks().forEach((chk) => {
      chk.addEventListener("change", syncExtractModeIndicator);
    });
    if (selThreeBtn) {
      selThreeBtn.addEventListener("click", function () {
        getBatchChecks().forEach((chk, i) => {
          chk.checked = i < 3;
        });
        syncExtractModeIndicator();
      });
    }
    if (selAllBtn) {
      selAllBtn.addEventListener("click", function () {
        getBatchChecks().forEach((chk) => {
          chk.checked = true;
        });
        syncExtractModeIndicator();
      });
    }
    if (clrBatchBtn) {
      clrBatchBtn.addEventListener("click", function () {
        getBatchChecks().forEach((chk) => {
          chk.checked = false;
        });
        syncExtractModeIndicator();
      });
    }
    syncExtractModeIndicator();

    function setActiveDrawClass(cid) {
      const nextCid = Number(cid);
      if (Number.isNaN(nextCid) || !(nextCid in campusClasses)) return;
      activeDrawClassId = nextCid;
      document.querySelectorAll(".js-draw-class-chip").forEach((btn) => {
        btn.classList.toggle("active", Number(btn.getAttribute("data-class-id")) === nextCid);
      });
      if (selectedBoxIdx >= 0 && draftBoxes[selectedBoxIdx]) {
        if (draftBoxes[selectedBoxIdx].class_id !== nextCid) {
          pushUndoSnapshot();
          draftBoxes[selectedBoxIdx].class_id = nextCid;
          markDirty(true);
          renderCanvasEditor();
        }
      }
    }

    if (undoBtn) undoBtn.addEventListener("click", undoCanvasEdit);
    if (redoBtn) redoBtn.addEventListener("click", redoCanvasEdit);
    if (panToolToggleBtn) {
      panToolToggleBtn.addEventListener("click", function () {
        setToolMode(toolMode === "pan" ? "draw" : "pan");
      });
    }
    if (zoomInBtn) zoomInBtn.addEventListener("click", () => setZoomLevel(zoomLevel + TOOLBAR_ZOOM_STEP));
    if (zoomOutBtn) zoomOutBtn.addEventListener("click", () => setZoomLevel(zoomLevel - TOOLBAR_ZOOM_STEP));
    if (zoomResetBtn) zoomResetBtn.addEventListener("click", () => setZoomLevel(MIN_ZOOM));

    document.querySelectorAll(".js-draw-class-chip").forEach((chip) => {
      chip.addEventListener("click", function () {
        setActiveDrawClass(Number(chip.getAttribute("data-class-id")));
      });
    });

    if (activeCondSelect) {
      activeCondSelect.addEventListener("change", function () {
        draftCondition = activeCondSelect.value || "day";
        markDirty(true);
      });
    }

    function deleteSelectedBox() {
      if (selectedBoxIdx < 0 || selectedBoxIdx >= draftBoxes.length) return;
      pushUndoSnapshot();
      draftBoxes.splice(selectedBoxIdx, 1);
      selectedBoxIdx = -1;
      markDirty(true);
      renderCanvasEditor();
    }

    if (deleteBoxBtn) {
      deleteBoxBtn.addEventListener("click", deleteSelectedBox);
    }

    function isIndividuallyHumanReviewed(fr) {
      return Boolean(fr && fr.has_label_file && fr.reviewed && fr.label_source === "human");
    }

    function getFilteredIndices() {
      const q = currentSearch.trim().toLowerCase();
      const out = [];
      for (let i = 0; i < frames.length; i++) {
        const fr = frames[i];
        const labeled = isFrameLabeled(fr);
        const boxCnt = (fr.boxes || []).length;
        const src = String(fr.label_source || "").toLowerCase();
        const split = String(fr.split || "").toLowerCase();
        if (currentFilter === "unlabeled" && labeled) continue;
        if (currentFilter === "labeled" && !labeled) continue;
        if (currentFilter === "empty" && (!labeled || boxCnt > 0)) continue;
        if (currentFilter === "needs_review" && isIndividuallyHumanReviewed(fr)) continue;
        if (currentFilter === "val_test" && split !== "val" && split !== "test") continue;
        if (currentFilter === "auto" && (!labeled || src !== "auto")) continue;
        if (currentFilter === "bulk_accepted" && (!labeled || src !== "bulk_accepted")) continue;
        if (q) {
          const hay = (
            (fr.image_name || "") +
            " " +
            (fr.condition || "") +
            " " +
            src +
            " " +
            split +
            " " +
            (fr.clip_id || "")
          ).toLowerCase();
          if (!hay.includes(q)) continue;
        }
        out.push(i);
      }
      return out;
    }

    function updateFilterCounts() {
      let labeled = 0;
      let empty = 0;
      let needsReview = 0;
      let valTest = 0;
      let autoCnt = 0;
      let bulkCnt = 0;
      for (let i = 0; i < frames.length; i++) {
        const fr = frames[i];
        const src = String(fr.label_source || "").toLowerCase();
        const split = String(fr.split || "").toLowerCase();
        if (!isIndividuallyHumanReviewed(fr)) needsReview += 1;
        if (split === "val" || split === "test") valTest += 1;
        if (isFrameLabeled(fr)) {
          labeled += 1;
          if (!(fr.boxes || []).length) empty += 1;
          if (src === "auto") autoCnt += 1;
          if (src === "bulk_accepted") bulkCnt += 1;
        }
      }
      const setTxt = (id, val) => {
        const el = document.getElementById(id);
        if (el) el.textContent = String(val);
      };
      setTxt("filterCountAll", frames.length);
      setTxt("filterCountNeedsReview", needsReview);
      setTxt("filterCountValTest", valTest);
      setTxt("filterCountAuto", autoCnt);
      setTxt("filterCountBulkAccepted", bulkCnt);
      setTxt("filterCountUnlabeled", frames.length - labeled);
      setTxt("filterCountLabeled", labeled);
      setTxt("filterCountEmpty", empty);
      if (frameCountBadge) frameCountBadge.textContent = String(frames.length);
    }

    function renderActiveLegend(boxes, fr) {
      if (!activeFrameLegend) return;
      if (!boxes || !boxes.length) {
        if (fr && fr.has_label_file) {
          activeFrameLegend.textContent =
            "Verified 0-box Empty background frame (hard negative). Drag on canvas to add boxes if needed.";
        } else {
          activeFrameLegend.textContent =
            "0 boxes — drag on canvas to draw boxes, click Auto-Label (COCO), or click Mark Empty.";
        }
        return;
      }
      const counts = {};
      boxes.forEach((b) => {
        counts[b.class_id] = (counts[b.class_id] || 0) + 1;
      });
      activeFrameLegend.innerHTML = Object.keys(counts)
        .map((cid) => {
          const col = CLASS_COLORS[cid] || "#3b82f6";
          const name = escHtml(campusClasses[cid] || String(cid));
          return (
            '<span class="cva-soft-badge" style="background:var(--cva-surface-alt);border:1px solid var(--cva-border);">' +
            '<span class="cva-class-dot me-1" style="background:' +
            escHtml(col) +
            ';"></span>' +
            name +
            " ×" +
            escHtml(String(counts[cid])) +
            "</span>"
          );
        })
        .join("");
    }

    function getHandlePositionsPx(b) {
      const r = boxToRectNorm(b);
      const x1 = r.x1 * canvas.width;
      const y1 = r.y1 * canvas.height;
      const x2 = r.x2 * canvas.width;
      const y2 = r.y2 * canvas.height;
      const mx = (x1 + x2) * 0.5;
      const my = (y1 + y2) * 0.5;
      return {
        nw: [x1, y1],
        n: [mx, y1],
        ne: [x2, y1],
        e: [x2, my],
        se: [x2, y2],
        s: [mx, y2],
        sw: [x1, y2],
        w: [x1, my],
      };
    }

    function renderCanvasEditor() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const fr = activeFrameIdx >= 0 ? frames[activeFrameIdx] : null;
      if (!loadedImg || !fr) {
        ctx.fillStyle = "#0f172a";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = "#94a3b8";
        ctx.font = "15px sans-serif";
        ctx.fillText("Extract frames from a Source Clip above to begin annotation.", 24, 42);
        if (boxCountEl) boxCountEl.textContent = "0";
        renderActiveLegend([], null);
        return;
      }

      ctx.save();
      ctx.translate(panX, panY);
      ctx.scale(zoomLevel, zoomLevel);
      ctx.drawImage(loadedImg, 0, 0, canvas.width, canvas.height);
      if (boxCountEl) boxCountEl.textContent = String(draftBoxes.length);
      renderActiveLegend(draftBoxes, fr);

      draftBoxes.forEach((b, idx) => {
        const x = (b.xc - b.w * 0.5) * canvas.width;
        const y = (b.yc - b.h * 0.5) * canvas.height;
        const bw = b.w * canvas.width;
        const bh = b.h * canvas.height;
        const col = CLASS_COLORS[b.class_id] || "#3b82f6";
        const isSel = idx === selectedBoxIdx;

        if (isSel) {
          ctx.fillStyle = col + "26";
          ctx.fillRect(x, y, bw, bh);
        }
        ctx.strokeStyle = isSel ? "#ffffff" : col;
        ctx.lineWidth = (isSel ? 3 : 2) / zoomLevel;
        ctx.strokeRect(x, y, bw, bh);
        if (isSel) {
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.5 / zoomLevel;
          ctx.strokeRect(x, y, bw, bh);
        }

        const invZ = 1 / zoomLevel;
        const label = campusClasses[b.class_id] || String(b.class_id);
        ctx.save();
        ctx.translate(x, Math.max(0, y - 19 * invZ));
        ctx.scale(invZ, invZ);
        ctx.font = "600 12px sans-serif";
        ctx.fillStyle = col;
        const tagW = Math.max(48, Math.ceil(ctx.measureText(label).width) + 12);
        ctx.fillRect(0, 0, tagW, 19);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(label, 5, 14);
        ctx.restore();

        if (isSel) {
          const handles = getHandlePositionsPx(b);
          const hr = HANDLE_RADIUS_PX / zoomLevel;
          Object.values(handles).forEach((pt) => {
            ctx.fillStyle = "#ffffff";
            ctx.strokeStyle = col;
            ctx.lineWidth = 2 / zoomLevel;
            ctx.beginPath();
            ctx.rect(pt[0] - hr, pt[1] - hr, hr * 2, hr * 2);
            ctx.fill();
            ctx.stroke();
          });
        }
      });

      if (dragState && dragState.mode === "draw" && dragState.previewBox) {
        const pb = dragState.previewBox;
        const px = (pb.xc - pb.w * 0.5) * canvas.width;
        const py = (pb.yc - pb.h * 0.5) * canvas.height;
        const pw = pb.w * canvas.width;
        const ph = pb.h * canvas.height;
        const pCol = CLASS_COLORS[pb.class_id] || "#3b82f6";
        ctx.save();
        ctx.setLineDash([6 / zoomLevel, 4 / zoomLevel]);
        ctx.strokeStyle = pCol;
        ctx.lineWidth = 2.5 / zoomLevel;
        ctx.strokeRect(px, py, pw, ph);
        ctx.restore();
      }
      ctx.restore();
    }

    function pointerToCanvasPx(ev) {
      const rect = canvas.getBoundingClientRect();
      return pointerToWorld({
        clientX: ev.clientX,
        clientY: ev.clientY,
        rect: rect,
        width: canvas.width,
        height: canvas.height,
        zoomLevel: zoomLevel,
        panX: panX,
        panY: panY,
      });
    }

    function handleCursorForKey(hKey) {
      if (hKey === "nw" || hKey === "se") return "nwse-resize";
      if (hKey === "ne" || hKey === "sw") return "nesw-resize";
      if (hKey === "n" || hKey === "s") return "ns-resize";
      if (hKey === "e" || hKey === "w") return "ew-resize";
      return "crosshair";
    }

    function hitTestHandle(box, px, py, hitRadius) {
      const handles = getHandlePositionsPx(box);
      for (const [hKey, pt] of Object.entries(handles)) {
        if (Math.hypot(px - pt[0], py - pt[1]) <= hitRadius) {
          return hKey;
        }
      }
      return null;
    }

    function hitTestBoxIndex(px, py) {
      const nx = px / canvas.width;
      const ny = py / canvas.height;
      for (let i = draftBoxes.length - 1; i >= 0; i--) {
        const r = boxToRectNorm(draftBoxes[i]);
        if (nx >= r.x1 && nx <= r.x2 && ny >= r.y1 && ny <= r.y2) {
          return i;
        }
      }
      return -1;
    }

    canvas.addEventListener("pointerenter", function () {
      isPointerOverCanvas = true;
    });
    canvas.addEventListener("pointerleave", function () {
      isPointerOverCanvas = false;
    });

    canvas.addEventListener("pointerdown", function (ev) {
      if (isBusy || canvas.getAttribute("data-readonly") === "true") return;
      if (activeFrameIdx < 0 || !loadedImg) return;
      if (ev.button !== undefined && ev.button !== 0) return;

      const pt = pointerToCanvasPx(ev);
      const touchBoost = ev.pointerType === "touch" ? 1.6 : 1;
      const hitTol = HANDLE_HIT_PX * touchBoost * pt.scale;

      if (isHandModeActive()) {
        ev.preventDefault();
        try { canvas.setPointerCapture(ev.pointerId); } catch (_e) {}
        dragState = {
          pointerId: ev.pointerId,
          mode: "pan",
          startRawX: pt.rawX,
          startRawY: pt.rawY,
          origPanX: panX,
          origPanY: panY,
        };
        canvas.style.cursor = "grabbing";
        return;
      }

      if (selectedBoxIdx >= 0 && draftBoxes[selectedBoxIdx]) {
        const hKey = hitTestHandle(draftBoxes[selectedBoxIdx], pt.x, pt.y, hitTol);
        if (hKey) {
          ev.preventDefault();
          pushUndoSnapshot();
          try {
            canvas.setPointerCapture(ev.pointerId);
          } catch (_e) {}
          dragState = {
            pointerId: ev.pointerId,
            mode: "resize",
            handle: hKey,
            boxIdx: selectedBoxIdx,
            origRect: boxToRectNorm(draftBoxes[selectedBoxIdx]),
          };
          return;
        }
      }

      const hitIdx = hitTestBoxIndex(pt.x, pt.y);
      if (hitIdx >= 0) {
        ev.preventDefault();
        pushUndoSnapshot();
        try {
          canvas.setPointerCapture(ev.pointerId);
        } catch (_e) {}
        selectedBoxIdx = hitIdx;
        const boxCls = Number(draftBoxes[hitIdx].class_id);
        activeDrawClassId = boxCls;
        document.querySelectorAll(".js-draw-class-chip").forEach((btn) => {
          btn.classList.toggle("active", Number(btn.getAttribute("data-class-id")) === boxCls);
        });
        syncSaveStateUI();
        renderCanvasEditor();
        dragState = {
          pointerId: ev.pointerId,
          mode: "move",
          boxIdx: hitIdx,
          startNx: pt.x / canvas.width,
          startNy: pt.y / canvas.height,
          origBox: Object.assign({}, draftBoxes[hitIdx]),
        };
        return;
      }

      ev.preventDefault();
      try {
        canvas.setPointerCapture(ev.pointerId);
      } catch (_e) {}
      selectedBoxIdx = -1;
      syncSaveStateUI();
      const nx = pt.x / canvas.width;
      const ny = pt.y / canvas.height;
      dragState = {
        pointerId: ev.pointerId,
        mode: "draw",
        startNx: nx,
        startNy: ny,
        previewBox: null,
      };
      renderCanvasEditor();
    });

    canvas.addEventListener("pointermove", function (ev) {
      const pt = pointerToCanvasPx(ev);
      if (!dragState) {
        if (isHandModeActive()) {
          canvas.style.cursor = "grab";
          return;
        }
        const hitTol = HANDLE_HIT_PX * pt.scale;
        if (selectedBoxIdx >= 0 && draftBoxes[selectedBoxIdx]) {
          const hKey = hitTestHandle(draftBoxes[selectedBoxIdx], pt.x, pt.y, hitTol);
          if (hKey) {
            canvas.style.cursor = handleCursorForKey(hKey);
            return;
          }
        }
        canvas.style.cursor = hitTestBoxIndex(pt.x, pt.y) >= 0 ? "move" : "crosshair";
        return;
      }
      if (ev.pointerId !== dragState.pointerId) return;
      if (dragState.mode === "pan") {
        panX = dragState.origPanX + (pt.rawX - dragState.startRawX);
        panY = dragState.origPanY + (pt.rawY - dragState.startRawY);
        clampPan();
        renderCanvasEditor();
        return;
      }
      const nx = clamp01(pt.x / canvas.width);
      const ny = clamp01(pt.y / canvas.height);

      if (dragState.mode === "move") {
        const b = dragState.origBox;
        const dx = nx - dragState.startNx;
        const dy = ny - dragState.startNy;
        const halfW = b.w * 0.5;
        const halfH = b.h * 0.5;
        const nextXc = Math.max(halfW, Math.min(1 - halfW, b.xc + dx));
        const nextYc = Math.max(halfH, Math.min(1 - halfH, b.yc + dy));
        draftBoxes[dragState.boxIdx] = {
          class_id: b.class_id,
          xc: Number(nextXc.toFixed(6)),
          yc: Number(nextYc.toFixed(6)),
          w: b.w,
          h: b.h,
        };
        markDirty(true);
        renderCanvasEditor();
      } else if (dragState.mode === "resize") {
        const r = Object.assign({}, dragState.origRect);
        const h = dragState.handle;
        if (h.includes("w")) r.x1 = Math.min(r.x2 - MIN_BOX_NORM, nx);
        if (h.includes("e")) r.x2 = Math.max(r.x1 + MIN_BOX_NORM, nx);
        if (h.includes("n")) r.y1 = Math.min(r.y2 - MIN_BOX_NORM, ny);
        if (h.includes("s")) r.y2 = Math.max(r.y1 + MIN_BOX_NORM, ny);
        const curCls = draftBoxes[dragState.boxIdx].class_id;
        draftBoxes[dragState.boxIdx] = rectNormToBox(curCls, r.x1, r.y1, r.x2, r.y2);
        markDirty(true);
        renderCanvasEditor();
      } else if (dragState.mode === "draw") {
        if (Math.abs(nx - dragState.startNx) >= MIN_BOX_NORM && Math.abs(ny - dragState.startNy) >= MIN_BOX_NORM) {
          dragState.previewBox = rectNormToBox(activeDrawClassId, dragState.startNx, dragState.startNy, nx, ny);
        } else {
          dragState.previewBox = null;
        }
        renderCanvasEditor();
      }
    });

    canvas.addEventListener("wheel", function (ev) {
      if (ev.ctrlKey || ev.metaKey) {
        ev.preventDefault();
        if (ev.deltaY === 0) return;
        const pt = pointerToCanvasPx(ev);
        const isTrackpadPinch = ev.deltaMode === 0 && Math.abs(ev.deltaY) < 20;
        const deltaZ = isTrackpadPinch
          ? Math.max(-WHEEL_ZOOM_STEP, Math.min(WHEEL_ZOOM_STEP, -ev.deltaY * 0.015))
          : (ev.deltaY < 0 ? WHEEL_ZOOM_STEP : -WHEEL_ZOOM_STEP);
        setZoomLevel(zoomLevel + deltaZ, pt.rawX, pt.rawY);
        return;
      }
      if (zoomLevel > 1) {
        ev.preventDefault();
        const rect = canvas.getBoundingClientRect();
        const sx = rect.width > 0 ? canvas.width / rect.width : 1;
        const sy = rect.height > 0 ? canvas.height / rect.height : 1;
        const modeScale = ev.deltaMode === 1 ? 16 : (ev.deltaMode === 2 ? canvas.height * 0.5 : 1);
        const dx = (Number(ev.deltaX) || 0) * modeScale;
        const dy = (Number(ev.deltaY) || 0) * modeScale;
        if (ev.shiftKey) {
          const horiz = Math.abs(dx) >= Math.abs(dy) ? dx : dy;
          panX -= horiz * sx;
        } else {
          panX -= dx * sx;
          panY -= dy * sy;
        }
        clampPan();
        renderCanvasEditor();
      }
    }, { passive: false });

    function finishPointerDrag(ev) {
      if (!dragState || ev.pointerId !== dragState.pointerId) return;
      try {
        canvas.releasePointerCapture(ev.pointerId);
      } catch (_e) {}
      if (dragState.mode === "draw" && dragState.previewBox) {
        pushUndoSnapshot();
        draftBoxes.push(dragState.previewBox);
        selectedBoxIdx = -1;
        markDirty(true);
      }
      dragState = null;
      syncCanvasCursor(pointerToCanvasPx(ev));
      syncSaveStateUI();
      renderCanvasEditor();
    }

    canvas.addEventListener("pointerup", finishPointerDrag);
    canvas.addEventListener("pointercancel", finishPointerDrag);

    function updateProvenanceBadge(fr) {
      if (activeFrameSplitBadge) {
        const splitVal = fr && fr.split ? String(fr.split).toLowerCase() : "unassigned";
        activeFrameSplitBadge.textContent = "split: " + splitVal;
        activeFrameSplitBadge.className = "cva-soft-badge " + (
          splitVal === "val" || splitVal === "test"
            ? "cva-icon-sky"
            : (splitVal === "train" ? "cva-icon-mint" : (splitVal === "buffer" ? "cva-icon-peach" : "cva-icon-lavender"))
        );
      }
      if (!activeFrameProvBadge) return;
      if (!fr || !fr.has_label_file) {
        activeFrameProvBadge.textContent = "Unlabeled";
        activeFrameProvBadge.className = "cva-soft-badge cva-icon-sky";
        if (acceptFrameBtn) acceptFrameBtn.disabled = true;
        return;
      }
      const src = fr.label_source || "curated";
      const rev = Boolean(fr.reviewed) && src === "human";
      const isBulk = src === "bulk_accepted";
      const emptyTag = !(fr.boxes || []).length ? " · Empty" : "";
      activeFrameProvBadge.textContent =
        (rev
          ? "human · Individually reviewed"
          : (isBulk ? "bulk_accepted · Val/Test still need human review" : src + " · Needs individual review")) +
        emptyTag;
      activeFrameProvBadge.className = "cva-soft-badge " + (rev ? "cva-icon-mint" : (isBulk ? "cva-icon-peach" : "cva-icon-lavender"));
      if (acceptFrameBtn) acceptFrameBtn.disabled = isBusy || rev;
    }

    function applySelectFrame(idx) {
      if (idx < 0 || idx >= frames.length) {
        activeFrameIdx = -1;
        loadedImg = null;
        draftBoxes = [];
        undoStack = [];
        redoStack = [];
        selectedBoxIdx = -1;
        dragState = null;
        zoomLevel = 1;
        panX = 0;
        panY = 0;
        syncZoomUI();
        syncCanvasCursor();
        markDirty(false);
        if (activeFrameTitle) activeFrameTitle.textContent = "—";
        if (activeFramePos) activeFramePos.textContent = "0 / 0";
        updateProvenanceBadge(null);
        renderCanvasEditor();
        return;
      }
      activeFrameIdx = idx;
      const fr = frames[idx];
      draftBoxes = cloneBoxes(fr.boxes || []);
      draftCondition = fr.condition || "day";
      undoStack = [];
      redoStack = [];
      selectedBoxIdx = -1;
      dragState = null;
      zoomLevel = 1;
      panX = 0;
      panY = 0;
      syncZoomUI();
      syncCanvasCursor();
      if (activeCondSelect) activeCondSelect.value = draftCondition;
      markDirty(false);

      if (activeFrameTitle) {
        activeFrameTitle.textContent = fr.image_name;
        activeFrameTitle.title = fr.image_name;
      }
      if (activeFramePos) activeFramePos.textContent = (idx + 1) + " / " + frames.length;
      updateProvenanceBadge(fr);

      const loadToken = ++imageLoadToken;
      const img = new Image();
      img.onload = function () {
        if (loadToken !== imageLoadToken) return;
        loadedImg = img;
        if (img.naturalWidth > 0 && img.naturalHeight > 0) {
          const maxDim = 1280;
          const sc = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
          const targetW = Math.max(1, Math.round(img.naturalWidth * sc));
          const targetH = Math.max(1, Math.round(img.naturalHeight * sc));
          if (canvas.width !== targetW || canvas.height !== targetH) {
            canvas.width = targetW;
            canvas.height = targetH;
          }
        }
        clampPan();
        renderCanvasEditor();
      };
      img.onerror = function () {
        if (loadToken !== imageLoadToken) return;
        loadedImg = null;
        renderCanvasEditor();
        setFeedback("Failed to load frame image " + fr.image_name + ". Click the frame again to retry.", true);
      };
      img.src = "/api/annotate/image/" + encodeURIComponent(fr.image_name);
      renderFrameList();
    }

    function selectFrame(idx, opts) {
      const force = Boolean(opts && opts.force);
      if (!force && idx >= 0 && idx < frames.length && idx !== activeFrameIdx && isDirty) {
        confirmDiscardDirty(frames[idx].image_name || "another frame", () => applySelectFrame(idx));
        return;
      }
      applySelectFrame(idx);
    }

    async function saveCurrentFrame(opts) {
      const options = opts || {};
      if (isBusy || activeFrameIdx < 0 || !frames[activeFrameIdx]) return;
      const fr = frames[activeFrameIdx];
      const boxesToSave = options.forceEmpty ? [] : draftBoxes;
      const isHardNeg = Boolean(options.forceEmpty || boxesToSave.length === 0);
      setBusy(true, "Saving annotations for " + fr.image_name + "...");
      try {
        const res = await apiJson("/api/annotate/save", "POST", {
          image_name: fr.image_name,
          boxes: boxesToSave,
          condition: draftCondition,
          is_hard_negative: isHardNeg,
        });
        if (!res.ok) {
          setFeedback(res.data.error || "Failed to save frame annotations.", true);
          return;
        }
        const saved = res.data;
        fr.has_label_file = true;
        fr.annotated = true;
        fr.boxes = cloneBoxes(saved.boxes || boxesToSave);
        fr.box_count = fr.boxes.length;
        fr.condition = saved.condition || draftCondition;
        fr.is_hard_negative = Boolean(saved.is_hard_negative);
        fr.label_source = saved.label_source || "human";
        fr.reviewed = true;

        draftBoxes = cloneBoxes(fr.boxes);
        selectedBoxIdx = -1;
        markDirty(false);
        updateProvenanceBadge(fr);
        renderFrameList();
        renderCanvasEditor();
        setFeedback(
          isHardNeg
            ? "Saved verified 0-box Empty frame " + fr.image_name + " (human-reviewed)."
            : "Saved " + fr.boxes.length + " box(es) to labels/" + fr.image_name.replace(/\.[^.]+$/, ".txt") + ".",
          false
        );
        if (options.advanceNext) {
          stepFrame(1);
        }
      } finally {
        setBusy(false);
      }
    }

    if (saveBtn) {
      saveBtn.addEventListener("click", function () {
        saveCurrentFrame({ forceEmpty: false, advanceNext: false });
      });
    }
    if (saveNextBtn) {
      saveNextBtn.addEventListener("click", function () {
        saveCurrentFrame({ forceEmpty: false, advanceNext: true });
      });
    }
    if (markEmptyBtn) {
      markEmptyBtn.addEventListener("click", async function () {
        if (draftBoxes.length > 0) {
          const ok = typeof window.cvaConfirm === "function"
            ? await window.cvaConfirm({
                title: "Mark Frame Empty?",
                message: "This frame currently has " + draftBoxes.length + " box(es). Marking empty will clear all boxes and save a verified 0-box hard-negative label.",
                confirmLabel: "Clear & Mark Empty",
                danger: true,
              })
            : window.confirm("Clear " + draftBoxes.length + " box(es) and save frame as Empty?");
          if (!ok) return;
          pushUndoSnapshot();
        }
        saveCurrentFrame({ forceEmpty: true, advanceNext: false });
      });
    }

    function renderFrameList() {
      if (!frameListEl) return;
      updateFilterCounts();
      const indices = getFilteredIndices();
      const totalPages = Math.max(1, Math.ceil(indices.length / PAGE_SIZE));
      if (currentQueuePage > totalPages) currentQueuePage = totalPages;
      if (currentQueuePage < 1) currentQueuePage = 1;

      const start = (currentQueuePage - 1) * PAGE_SIZE;
      const slice = indices.slice(start, start + PAGE_SIZE);

      if (framePageReadout) framePageReadout.textContent = currentQueuePage + " / " + totalPages;
      if (framePrevPageBtn) framePrevPageBtn.disabled = currentQueuePage <= 1;
      if (frameNextPageBtn) frameNextPageBtn.disabled = currentQueuePage >= totalPages;

      frameListEl.innerHTML = "";
      if (!slice.length) {
        frameListEl.innerHTML = '<div class="text-center cva-muted small py-3">No matching frames</div>';
        return;
      }

      const frag = document.createDocumentFragment();
      slice.forEach((idx) => {
        const fr = frames[idx];
        const labeled = isFrameLabeled(fr);
        const boxCnt = (fr.boxes || []).length;
        const shortMeta = formatShortFrameLabel(fr.image_name, fr.condition);
        const splitVal = fr.split ? String(fr.split).toLowerCase() : "";
        const srcVal = String(fr.label_source || "").toLowerCase();
        const revHuman = isIndividuallyHumanReviewed(fr);
        const badgeCls = !labeled ? "cva-icon-sky" : (revHuman ? "cva-icon-mint" : (srcVal === "bulk_accepted" ? "cva-icon-peach" : "cva-icon-lavender"));
        const provShort = !labeled ? "Unlabeled" : (revHuman ? "human" : (srcVal === "bulk_accepted" ? "bulk" : (srcVal || "auto")));
        const badgeTxt = !labeled ? "Unlabeled" : ((boxCnt > 0 ? String(boxCnt) + "b" : "Empty") + " · " + provShort);
        const splitCls = splitVal === "val" || splitVal === "test" ? "cva-icon-sky" : (splitVal === "buffer" ? "cva-icon-peach" : "cva-icon-lavender");

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "cva-frame-item " + (idx === activeFrameIdx ? "active" : "");
        btn.title = fr.image_name + (splitVal ? " [" + splitVal + "]" : "");
        btn.innerHTML =
          '<span class="d-inline-flex align-items-center gap-2 text-truncate">' +
          '<code class="small">' + escHtml(shortMeta.primary) + "</code>" +
          '<span class="cva-muted" style="font-size:0.71rem;">' + escHtml(shortMeta.tag) + "</span>" +
          "</span>" +
          '<span class="d-inline-flex align-items-center gap-1">' +
          (splitVal ? '<span class="cva-soft-badge ' + splitCls + '">' + escHtml(splitVal) + "</span>" : "") +
          '<span class="cva-soft-badge ' + badgeCls + '">' + escHtml(badgeTxt) + "</span>" +
          "</span>";
        btn.addEventListener("click", () => selectFrame(idx));
        frag.appendChild(btn);
      });
      frameListEl.appendChild(frag);
    }

    async function refreshFrames() {
      const res = await apiJson("/api/annotate/frames", "GET");
      if (res.ok && Array.isArray(res.data.frames)) {
        frames = res.data.frames;
        syncCountEventClipSelect();
        selectFrame(frames.length ? Math.min(Math.max(activeFrameIdx, 0), frames.length - 1) : -1, { force: true });
      }
    }

    document.querySelectorAll("[data-frame-filter]").forEach((chip) => {
      chip.addEventListener("click", function () {
        currentFilter = chip.getAttribute("data-frame-filter") || "all";
        currentQueuePage = 1;
        document.querySelectorAll("[data-frame-filter]").forEach((c) => {
          c.classList.remove("active");
          c.setAttribute("aria-pressed", "false");
        });
        chip.classList.add("active");
        chip.setAttribute("aria-pressed", "true");
        renderFrameList();
      });
    });

    if (frameSearchInput) {
      frameSearchInput.addEventListener("input", function () {
        currentSearch = frameSearchInput.value || "";
        currentQueuePage = 1;
        renderFrameList();
      });
    }

    if (framePrevPageBtn) {
      framePrevPageBtn.addEventListener("click", function () {
        if (currentQueuePage > 1) {
          currentQueuePage -= 1;
          renderFrameList();
        }
      });
    }
    if (frameNextPageBtn) {
      frameNextPageBtn.addEventListener("click", function () {
        currentQueuePage += 1;
        renderFrameList();
      });
    }

    function stepFrame(delta) {
      const indices = getFilteredIndices();
      if (!indices.length) return;
      const curPos = indices.indexOf(activeFrameIdx);
      const nextPos = curPos < 0 ? 0 : Math.max(0, Math.min(indices.length - 1, curPos + delta));
      const nextIdx = indices[nextPos];
      currentQueuePage = Math.floor(nextPos / PAGE_SIZE) + 1;
      selectFrame(nextIdx);
    }

    const prevBtn = document.getElementById("prevFrameBtn");
    const nextBtn = document.getElementById("nextFrameBtn");
    if (prevBtn) prevBtn.addEventListener("click", () => stepFrame(-1));
    if (nextBtn) nextBtn.addEventListener("click", () => stepFrame(1));

    function isModalOrMenuOpen() {
      const backdrop = document.getElementById("cvaConfirmBackdrop");
      if (backdrop && !backdrop.hidden && !backdrop.classList.contains("d-none")) {
        return true;
      }
      if (document.querySelector(".cva-select-menu:not([hidden])")) {
        return true;
      }
      return false;
    }

    function isTextInputFocused(ev) {
      const active = document.activeElement;
      if (active) {
        const tag = (active.tagName || "").toUpperCase();
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || active.isContentEditable) {
          return true;
        }
        if (active.closest && active.closest(".cva-select-menu")) {
          return true;
        }
      }
      const tgt = ev && ev.target;
      if (tgt && tgt.closest && tgt.closest(".cva-select-menu")) {
        return true;
      }
      return false;
    }

    function releaseSpacePan() {
      if (!spacePanActive && !(dragState && dragState.mode === "pan")) return;
      spacePanActive = false;
      if (dragState && dragState.mode === "pan" && toolMode !== "pan") {
        dragState = null;
      }
      syncCanvasCursor();
    }

    document.addEventListener("keyup", function (ev) {
      if (ev.code === "Space") {
        releaseSpacePan();
      }
    });

    window.addEventListener("blur", function () {
      spacePanActive = false;
      if (dragState && dragState.mode === "pan") {
        dragState = null;
      }
      syncCanvasCursor();
    });

    document.addEventListener("keydown", function (ev) {
      if (isModalOrMenuOpen()) return;
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "s") {
        if (activeFrameIdx >= 0) {
          ev.preventDefault();
          saveCurrentFrame({ forceEmpty: false, advanceNext: false });
        }
        return;
      }
      if (isTextInputFocused(ev)) return;
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
        ev.preventDefault();
        if (ev.shiftKey) redoCanvasEdit();
        else undoCanvasEdit();
        return;
      }
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "y") {
        ev.preventDefault();
        redoCanvasEdit();
        return;
      }
      if (ev.code === "Space" && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
        const active = document.activeElement;
        const tag = ((active && active.tagName) || "").toUpperCase();
        const isInteractiveFocus = tag === "BUTTON" || tag === "A" || tag === "SUMMARY";
        let hasFocusVisible = false;
        if (isInteractiveFocus && active && typeof active.matches === "function") {
          try {
            hasFocusVisible = active.matches(":focus-visible");
          } catch (_e) {}
        }
        if (isInteractiveFocus && hasFocusVisible && !isPointerOverCanvas && !spacePanActive) {
          return;
        }
        ev.preventDefault();
        if (!spacePanActive) {
          spacePanActive = true;
          syncCanvasCursor();
        }
        return;
      }
      if (ev.key && ev.key.toLowerCase() === "h" && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
        ev.preventDefault();
        setToolMode(toolMode === "pan" ? "draw" : "pan");
        return;
      }
      if (ev.key === "Escape") {
        selectedBoxIdx = -1;
        dragState = null;
        syncCanvasCursor();
        syncSaveStateUI();
        renderCanvasEditor();
        return;
      }
      if (ev.key === "0") {
        setZoomLevel(MIN_ZOOM);
        return;
      }
      if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        stepFrame(-1);
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        stepFrame(1);
      } else if ((ev.key === "Delete" || ev.key === "Backspace") && selectedBoxIdx >= 0) {
        ev.preventDefault();
        deleteSelectedBox();
      } else if (ev.key >= "1" && ev.key <= "6" && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
        ev.preventDefault();
        setActiveDrawClass(Number(ev.key) - 1);
      }
    });

    const extractForm = document.getElementById("extractFramesForm");
    if (extractForm) {
      extractForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        if (isBusy) return;
        const checkedBatch = getBatchChecks()
          .filter((chk) => chk.checked && chk.value)
          .map((chk) => chk.value);
        const srcVal = (videoInput && videoInput.value.trim()) || "";
        const sampleFps = Number(sampleFpsInput ? sampleFpsInput.value : 2);
        const condition = document.getElementById("extractConditionSelect").value || "day";
        const lightingBucket = document.getElementById("lightingBucketSelect").value || "day";
        const timeOfDaySubtag = document.getElementById("timeOfDaySubtagSelect").value || "";

        if (!checkedBatch.length && !srcVal) {
          setFeedback("Select a Source Clip first before extracting frames.", true);
          return;
        }

        const rawNative = nativeFpsInput && nativeFpsInput.value ? Number(nativeFpsInput.value) : null;
        const payload = checkedBatch.length
          ? { video_paths: checkedBatch, sample_fps: sampleFps, condition: condition, lighting_bucket: lightingBucket, time_of_day_subtag: timeOfDaySubtag }
          : { video_path: srcVal, native_fps: rawNative, sample_fps: sampleFps, condition: condition, lighting_bucket: lightingBucket, time_of_day_subtag: timeOfDaySubtag };

        setBusy(
          true,
          checkedBatch.length
            ? "Extracting frames across " + checkedBatch.length + " clips at " + sampleFps + " Sample FPS..."
            : "Extracting frames from " + srcVal + "..."
        );
        try {
          const res = await apiJson("/api/annotate/extract", "POST", payload);
          if (!res.ok) {
            setFeedback(res.data.error || "Frame extraction failed.", true);
            return;
          }
          const cnt = (res.data.extracted_images || []).length;
          const clipsCnt = res.data.clips_processed || 1;
          await refreshFrames();
          await syncSelectedClipMeta();
          setBusy(false);
          setFeedback(
            clipsCnt > 1
              ? "Extracted " + cnt + " frames across " + clipsCnt + " source clips using probed clip FPS. " + Number(res.data.timestamp_warning_count || 0) + " timestamp warning(s)."
              : "Extracted " + cnt + " frames (probed " + Number(res.data.native_fps || rawNative || 0).toFixed(2) + " FPS, stride ×" + (res.data.stride || 1) + "). " + Number(res.data.timestamp_warning_count || 0) + " timestamp warning(s).",
            false
          );
        } finally {
          setBusy(false);
        }
      });
    }

    async function runAutoLabel(targetImages) {
      if (isBusy) return;
      if (!targetImages.length) {
        setFeedback(
          "No unlabeled frames remaining (0-box Empty frames are already saved). Select any frame to re-run Auto-Label or click Build Splits.",
          false
        );
        return;
      }
      const scale = (document.getElementById("autoModelScaleSelect") || {}).value || "yolov8s";
      const conf = Number((document.getElementById("autoConfInput") || {}).value || 0.25);
      setBusy(true, "Running COCO (" + scale + ") on " + targetImages.length + " frame(s)...");
      let totalPersisted = 0;
      try {
        for (let offset = 0; offset < targetImages.length; offset += AUTO_LABEL_CHUNK) {
          const chunk = targetImages.slice(offset, offset + AUTO_LABEL_CHUNK);
          setFeedback(
            "Running COCO (" +
              scale +
              ") on frames " +
              (offset + 1) +
              "–" +
              (offset + chunk.length) +
              " / " +
              targetImages.length +
              "...",
            false
          );
          const res = await apiJson("/api/annotate/auto-label", "POST", {
            images: chunk,
            model_scale: scale,
            conf_threshold: conf,
            persist: true,
          });
          if (!res.ok) {
            await refreshFrames();
            setBusy(false);
            setFeedback(res.data.error || "COCO Auto-Label failed.", true);
            return;
          }
          totalPersisted += Number(res.data.persisted_count || chunk.length);
        }
        await refreshFrames();
        setBusy(false);
        setFeedback(
          "COCO (" + scale + ") auto-labeled & saved " + totalPersisted + " frame(s). Review or edit boxes on canvas, then click Build Splits.",
          false
        );
      } finally {
        setBusy(false);
      }
    }

    const autoCurBtn = document.getElementById("autoLabelCurrentBtn");
    const autoAllBtn = document.getElementById("autoLabelUnlabeledBtn");
    const finBtn = document.getElementById("finalizeDatasetBtn");
    if (autoCurBtn) {
      autoCurBtn.addEventListener("click", async function () {
        if (activeFrameIdx >= 0 && frames[activeFrameIdx]) {
          const fr = frames[activeFrameIdx];
          if (draftBoxes.length > 0 || isDirty || (fr.reviewed && fr.label_source === "human")) {
            const ok = typeof window.cvaConfirm === "function"
              ? await window.cvaConfirm({
                  title: "Overwrite Existing Labels?",
                  message: "Auto-Label (COCO) persists directly to disk and will replace existing or unsaved boxes on " + fr.image_name + ".",
                  confirmLabel: "Overwrite with COCO",
                  danger: true,
                })
              : window.confirm("Overwrite existing labels on " + fr.image_name + " with COCO Auto-Label?");
            if (!ok) return;
          }
          runAutoLabel([fr.image_name]);
        } else {
          setFeedback("Extract or select a frame first before running Auto-Label (COCO).", true);
        }
      });
    }
    if (autoAllBtn) {
      autoAllBtn.addEventListener("click", function () {
        const unlabeledNames = frames
          .filter((f) => !isFrameLabeled(f))
          .map((f) => f.image_name);
        runAutoLabel(unlabeledNames);
      });
    }

    async function markFramesReviewed(targetImages, bulkAccept) {
      if (isBusy || !targetImages.length) return;
      setBusy(true, (bulkAccept ? "Bulk accepting " : "Individually reviewing ") + targetImages.length + " frame(s)...");
      try {
        const res = await apiJson("/api/annotate/review", "POST", {
          images: targetImages,
          reviewed: true,
          bulk_accept: Boolean(bulkAccept),
        });
        if (!res.ok) {
          setFeedback(res.data.error || "Review update failed.", true);
          return;
        }
        await refreshFrames();
        setBusy(false);
        setFeedback(
          bulkAccept
            ? "Bulk accepted " + res.data.reviewed_count + " frame(s). Val/test frames still need individual review."
            : "Individually reviewed " + res.data.reviewed_count + " frame(s).",
          false
        );
      } finally {
        setBusy(false);
      }
    }

    if (acceptFrameBtn) {
      acceptFrameBtn.addEventListener("click", function () {
        if (activeFrameIdx >= 0 && frames[activeFrameIdx] && frames[activeFrameIdx].has_label_file) {
          markFramesReviewed([frames[activeFrameIdx].image_name]);
        }
      });
    }
    if (acceptAllFramesBtn) {
      acceptAllFramesBtn.addEventListener("click", async function () {
        const pending = frames
          .filter((f) => f.has_label_file && !(f.reviewed && f.label_source === "human"))
          .map((f) => f.image_name);
        if (!pending.length) {
          setFeedback("All labeled frames have individual human review.", false);
          return;
        }
        const ok = typeof window.cvaConfirm === "function"
          ? await window.cvaConfirm({
              title: "Bulk Accept Remaining Labels?",
              message:
                "Bulk accepting " +
                pending.length +
                " frame(s) marks them as bulk_accepted. Per SPEC-016, val/test frames still require individual human review to qualify for thesis_eval_ready.",
              confirmLabel: "Bulk Accept",
              danger: true,
            })
          : window.confirm("Bulk accept " + pending.length + " frame(s)? Val/test still need individual human review.");
        if (!ok) return;
        markFramesReviewed(pending, true);
      });
    }

    if (finBtn) {
      finBtn.addEventListener("click", async function () {
        if (isBusy) return;
        setBusy(true, "Building leakage-free train / val / test splits and syncing Dataset Studio...");
        try {
          const res = await apiJson("/api/annotate/finalize", "POST", { exclude_unlabeled: true });
          if (!res.ok) {
            setFeedback(res.data.error || "Build Splits failed.", true);
            return;
          }
          const sp = res.data.splits || { train: 0, val: 0, test: 0 };
          let msg =
            "Built splits: Train " + sp.train + " · Val " + sp.val + " · Test " + sp.test + " (" + (res.data.total_boxes || 0) + " boxes).";
          if (res.data.excluded_unlabeled_count) {
            msg += " Excluded " + res.data.excluded_unlabeled_count + " unlabeled draft frame(s).";
          }
          if (res.data.split_guidance) {
            msg += " Note: " + res.data.split_guidance;
          }
          if (res.data.realized_split_ratios) {
            const ratios = res.data.realized_split_ratios;
            msg += " Realized ratio: " + Math.round(ratios.train * 100) + "/" + Math.round(ratios.val * 100) + "/" + Math.round(ratios.test * 100) + "%.";
          }
          if (res.data.coverage_gaps && res.data.coverage_gaps.length) {
            msg += " Coverage gaps: " + res.data.coverage_gaps.join(", ") + ".";
          }
          if (res.data.class_coverage_warnings && res.data.class_coverage_warnings.length) {
            msg += " Class coverage warnings: " + res.data.class_coverage_warnings.length + ".";
          }
          if (res.data.clip_coverage_warnings && res.data.clip_coverage_warnings.length) {
            msg += " Clip split coverage warnings: " + res.data.clip_coverage_warnings.length + ".";
          }
          await refreshFrames();
          setFeedback(msg, false);
        } finally {
          setBusy(false);
        }
      });
    }

    const createTaskForm = document.getElementById("cvatCreateTaskForm");
    if (createTaskForm) {
      createTaskForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        const sel = document.getElementById("cvatTaskSessionSelect");
        const opt = sel && sel.selectedOptions[0];
        if (!sel || !sel.value) {
          setFeedback("Register a video session first under Videos & Frames.", true);
          return;
        }
        const split = document.getElementById("cvatTaskSplitSelect").value;
        const res = await apiJson("/api/annotation-tasks", "POST", {
          session_id: Number(sel.value),
          clip_id: Number(opt.getAttribute("data-clip-id") || 0),
          split_purpose: split,
          cvat_project_name: "campus6",
        });
        if (!res.ok) setFeedback(res.data.error || "Task create failed.", true);
        else window.location.reload();
      });
    }

    document.querySelectorAll(".js-prelabel-task").forEach((btn) => {
      btn.addEventListener("click", async function () {
        if (isBusy) return;
        const taskId = btn.getAttribute("data-task-id");
        if (!taskId) return;
        const scale = (document.getElementById("autoModelScaleSelect") || {}).value || "yolov8s";
        const conf = Number((document.getElementById("autoConfInput") || {}).value || 0.25);
        setBusy(true, "Pre-labeling CVAT Task #" + taskId + "...");
        try {
          const res = await apiJson("/api/annotation-tasks/" + encodeURIComponent(taskId) + "/prelabel", "POST", {
            model_scale: scale,
            conf_threshold: conf,
          });
          if (!res.ok) setFeedback(res.data.error || "Task pre-label failed.", true);
          else window.location.reload();
        } finally {
          setBusy(false);
        }
      });
    });

    const importBtn = document.getElementById("cvatImportZipBtn");
    if (importBtn) {
      importBtn.addEventListener("click", async function () {
        if (isBusy) return;
        const taskId = document.getElementById("importTaskIdSelect").value;
        const fileEl = document.getElementById("cvatImportZipInput");
        const file = fileEl && fileEl.files && fileEl.files[0];
        if (!taskId || !file) {
          setFeedback("Select a CVAT task and choose a reviewed YOLO ZIP archive first.", true);
          return;
        }
        const fd = new FormData();
        fd.append("file", file);
        setBusy(true, "Importing & validating CVAT YOLO ZIP...");
        try {
          const resp = await fetch("/api/annotation-tasks/" + encodeURIComponent(taskId) + "/import-cvat", {
            method: "POST",
            headers: { "X-CSRF-Token": getCsrfToken() },
            body: fd,
          });
          const data = await resp.json().catch(() => ({}));
          const sumEl = document.getElementById("cvatImportSummary");
          if (sumEl) {
            sumEl.textContent = resp.ok
              ? "Imported " + data.labeled_frames + " frames, " + (data.quarantined || []).length + " quarantined."
              : (data.error || "Import failed.");
          }
          await refreshFrames();
        } finally {
          setBusy(false);
        }
      });
    }

    const directZipBtn = document.getElementById("directYoloZipBtn");
    if (directZipBtn) {
      directZipBtn.addEventListener("click", async function () {
        if (isBusy) return;
        const fileEl = document.getElementById("directYoloZipInput");
        const file = fileEl && fileEl.files && fileEl.files[0];
        if (!file) {
          setFeedback("Choose a YOLO .zip archive containing .txt labels first.", true);
          return;
        }
        const fd = new FormData();
        fd.append("file", file);
        const revChk = document.getElementById("directYoloZipReviewedCheck");
        fd.append("mark_reviewed", revChk && !revChk.checked ? "false" : "true");
        setBusy(true, "Importing & validating YOLO labels (.zip)...");
        try {
          const resp = await fetch("/api/annotate/import-yolo-zip", {
            method: "POST",
            headers: { "X-CSRF-Token": getCsrfToken() },
            body: fd,
          });
          const data = await resp.json().catch(() => ({}));
          const sumEl = document.getElementById("directYoloZipSummary");
          if (sumEl) {
            sumEl.textContent = resp.ok
              ? "Imported " + data.labeled_frames + " frame(s) (" + data.accepted_boxes + " boxes)."
              : (data.error || "Import failed.");
          }
          if (resp.ok) await refreshFrames();
          setBusy(false);
          setFeedback(
            resp.ok
              ? "Imported YOLO labels for " + data.labeled_frames + " frame(s)."
              : (data.error || "YOLO ZIP import failed."),
            !resp.ok
          );
        } finally {
          setBusy(false);
        }
      });
    }

    updateStridePreview();
    syncSelectedClipMeta();
    syncZoomUI();
    syncCanvasCursor();
    renderFrameList();
    if (frames.length) selectFrame(0);
    else renderCanvasEditor();
  });
})();
