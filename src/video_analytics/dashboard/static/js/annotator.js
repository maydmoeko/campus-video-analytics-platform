/* Source Clip Sampler, Resilient COCO Auto-Label & Interactive Mouse/Touch Box Editor (SPEC-015) */
(function () {
  "use strict";

  const PAGE_SIZE = 40;
  const AUTO_LABEL_CHUNK = 8;
  const HANDLE_RADIUS_PX = 6;
  const HANDLE_HIT_PX = 12;
  const CLASS_COLORS = {
    0: "#10b981",
    1: "#06b6d4",
    2: "#3b82f6",
    3: "#f59e0b",
    4: "#8b5cf6",
    5: "#ef4444",
  };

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
      w: Math.max(0.005, clamp01(b.w)),
      h: Math.max(0.005, clamp01(b.h)),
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
    const w = Math.max(0.01, rx - lx);
    const h = Math.max(0.01, by - ty);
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

    const feedbackEl = document.getElementById("annotateFeedback");
    const frameListEl = document.getElementById("frameListContainer");
    const frameCountBadge = document.getElementById("frameCountBadge");
    const activeFrameTitle = document.getElementById("activeFrameTitle");
    const activeFramePos = document.getElementById("activeFramePos");
    const activeFrameProvBadge = document.getElementById("activeFrameProvenanceBadge");
    const saveStateBadge = document.getElementById("annotationSaveStateBadge");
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

    async function refreshCountEventSummary() {
      if (!countEventSummary) return;
      const resp = await apiJson("/api/annotate/count-events", "GET");
      if (!resp.ok) {
        countEventSummary.textContent = resp.data.error || "Could not load event sidecar summary.";
        return;
      }
      const rows = resp.data.events || [];
      countEventSummary.textContent = rows.length
        ? rows.map((row) => row.clip_id + ": " + row.event_count + " events · " + row.sha256.slice(0, 12)).join(" | ")
        : "No count-event CSVs imported.";
    }

    refreshCountEventSummary();

    function isFrameLabeled(fr) {
      return Boolean(fr && fr.has_label_file);
    }

    function setFeedback(msg, isError) {
      if (!feedbackEl) return;
      feedbackEl.textContent = msg;
      feedbackEl.style.color = isError ? "#dc2626" : "";
    }

    function syncSaveStateUI() {
      if (deleteBoxBtn) {
        deleteBoxBtn.disabled = isBusy || selectedBoxIdx < 0 || selectedBoxIdx >= draftBoxes.length;
      }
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
    function getBatchChecks() {
      return Array.from(document.querySelectorAll(".js-batch-clip-check"));
    }
    if (selThreeBtn) {
      selThreeBtn.addEventListener("click", function () {
        getBatchChecks().forEach((chk, i) => {
          chk.checked = i < 3;
        });
      });
    }
    if (selAllBtn) {
      selAllBtn.addEventListener("click", function () {
        getBatchChecks().forEach((chk) => {
          chk.checked = true;
        });
      });
    }
    if (clrBatchBtn) {
      clrBatchBtn.addEventListener("click", function () {
        getBatchChecks().forEach((chk) => {
          chk.checked = false;
        });
      });
    }

    function setActiveDrawClass(cid) {
      const nextCid = Number(cid);
      if (Number.isNaN(nextCid) || !(nextCid in campusClasses)) return;
      activeDrawClassId = nextCid;
      document.querySelectorAll(".js-draw-class-chip").forEach((btn) => {
        btn.classList.toggle("active", Number(btn.getAttribute("data-class-id")) === nextCid);
      });
      if (selectedBoxIdx >= 0 && draftBoxes[selectedBoxIdx]) {
        if (draftBoxes[selectedBoxIdx].class_id !== nextCid) {
          draftBoxes[selectedBoxIdx].class_id = nextCid;
          markDirty(true);
          renderCanvasEditor();
        }
      }
    }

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
      draftBoxes.splice(selectedBoxIdx, 1);
      selectedBoxIdx = -1;
      markDirty(true);
      renderCanvasEditor();
    }

    if (deleteBoxBtn) {
      deleteBoxBtn.addEventListener("click", deleteSelectedBox);
    }

    function getFilteredIndices() {
      const q = currentSearch.trim().toLowerCase();
      const out = [];
      for (let i = 0; i < frames.length; i++) {
        const fr = frames[i];
        const labeled = isFrameLabeled(fr);
        const boxCnt = (fr.boxes || []).length;
        if (currentFilter === "unlabeled" && labeled) continue;
        if (currentFilter === "labeled" && !labeled) continue;
        if (currentFilter === "empty" && (!labeled || boxCnt > 0)) continue;
        if (q) {
          const hay = ((fr.image_name || "") + " " + (fr.condition || "") + " " + (fr.label_source || "")).toLowerCase();
          if (!hay.includes(q)) continue;
        }
        out.push(i);
      }
      return out;
    }

    function updateFilterCounts() {
      let labeled = 0;
      let empty = 0;
      for (let i = 0; i < frames.length; i++) {
        if (isFrameLabeled(frames[i])) {
          labeled += 1;
          if (!(frames[i].boxes || []).length) empty += 1;
        }
      }
      const setTxt = (id, val) => {
        const el = document.getElementById(id);
        if (el) el.textContent = String(val);
      };
      setTxt("filterCountAll", frames.length);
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
            col +
            ';"></span>' +
            name +
            " ×" +
            counts[cid] +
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
        ctx.lineWidth = isSel ? 3 : 2;
        ctx.strokeRect(x, y, bw, bh);
        if (isSel) {
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.5;
          ctx.strokeRect(x, y, bw, bh);
        }

        const label = campusClasses[b.class_id] || String(b.class_id);
        ctx.fillStyle = col;
        const tagW = Math.max(48, label.length * 8 + 12);
        ctx.fillRect(x, Math.max(0, y - 19), tagW, 19);
        ctx.fillStyle = "#ffffff";
        ctx.font = "600 12px sans-serif";
        ctx.fillText(label, x + 5, Math.max(13, y - 5));

        if (isSel) {
          const handles = getHandlePositionsPx(b);
          Object.values(handles).forEach((pt) => {
            ctx.fillStyle = "#ffffff";
            ctx.strokeStyle = col;
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.rect(pt[0] - HANDLE_RADIUS_PX, pt[1] - HANDLE_RADIUS_PX, HANDLE_RADIUS_PX * 2, HANDLE_RADIUS_PX * 2);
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
        ctx.setLineDash([6, 4]);
        ctx.strokeStyle = pCol;
        ctx.lineWidth = 2.5;
        ctx.strokeRect(px, py, pw, ph);
        ctx.restore();
      }
    }

    function pointerToCanvasPx(ev) {
      const rect = canvas.getBoundingClientRect();
      const sx = rect.width > 0 ? canvas.width / rect.width : 1;
      const sy = rect.height > 0 ? canvas.height / rect.height : 1;
      return {
        x: Math.max(0, Math.min(canvas.width, (ev.clientX - rect.left) * sx)),
        y: Math.max(0, Math.min(canvas.height, (ev.clientY - rect.top) * sy)),
        scale: (sx + sy) * 0.5,
      };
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

    canvas.addEventListener("pointerdown", function (ev) {
      if (isBusy || canvas.getAttribute("data-readonly") === "true") return;
      if (activeFrameIdx < 0 || !loadedImg) return;
      if (ev.button !== undefined && ev.button !== 0) return;

      const pt = pointerToCanvasPx(ev);
      const hitTol = HANDLE_HIT_PX * Math.max(1, pt.scale);

      if (selectedBoxIdx >= 0 && draftBoxes[selectedBoxIdx]) {
        const hKey = hitTestHandle(draftBoxes[selectedBoxIdx], pt.x, pt.y, hitTol);
        if (hKey) {
          ev.preventDefault();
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
        try {
          canvas.setPointerCapture(ev.pointerId);
        } catch (_e) {}
        selectedBoxIdx = hitIdx;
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
      if (!dragState || ev.pointerId !== dragState.pointerId) return;
      const pt = pointerToCanvasPx(ev);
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
        if (h.includes("w")) r.x1 = Math.min(r.x2 - 0.01, nx);
        if (h.includes("e")) r.x2 = Math.max(r.x1 + 0.01, nx);
        if (h.includes("n")) r.y1 = Math.min(r.y2 - 0.01, ny);
        if (h.includes("s")) r.y2 = Math.max(r.y1 + 0.01, ny);
        const curCls = draftBoxes[dragState.boxIdx].class_id;
        draftBoxes[dragState.boxIdx] = rectNormToBox(curCls, r.x1, r.y1, r.x2, r.y2);
        markDirty(true);
        renderCanvasEditor();
      } else if (dragState.mode === "draw") {
        if (Math.abs(nx - dragState.startNx) >= 0.01 && Math.abs(ny - dragState.startNy) >= 0.01) {
          dragState.previewBox = rectNormToBox(activeDrawClassId, dragState.startNx, dragState.startNy, nx, ny);
        } else {
          dragState.previewBox = null;
        }
        renderCanvasEditor();
      }
    });

    function finishPointerDrag(ev) {
      if (!dragState || ev.pointerId !== dragState.pointerId) return;
      try {
        canvas.releasePointerCapture(ev.pointerId);
      } catch (_e) {}
      if (dragState.mode === "draw" && dragState.previewBox) {
        draftBoxes.push(dragState.previewBox);
        selectedBoxIdx = draftBoxes.length - 1;
        markDirty(true);
      }
      dragState = null;
      syncSaveStateUI();
      renderCanvasEditor();
    }

    canvas.addEventListener("pointerup", finishPointerDrag);
    canvas.addEventListener("pointercancel", finishPointerDrag);

    function updateProvenanceBadge(fr) {
      if (!activeFrameProvBadge) return;
      if (!fr || !fr.has_label_file) {
        activeFrameProvBadge.textContent = "Unlabeled";
        activeFrameProvBadge.className = "cva-soft-badge cva-icon-sky";
        if (acceptFrameBtn) acceptFrameBtn.disabled = true;
        return;
      }
      const src = fr.label_source || "curated";
      const rev = Boolean(fr.reviewed) && src === "human";
      const emptyTag = !(fr.boxes || []).length ? " · Empty" : "";
      activeFrameProvBadge.textContent = (rev ? "human · Individually reviewed" : src + " · Needs individual review") + emptyTag;
      activeFrameProvBadge.className = "cva-soft-badge " + (rev ? "cva-icon-mint" : "cva-icon-lavender");
      if (acceptFrameBtn) acceptFrameBtn.disabled = isBusy || rev;
    }

    function selectFrame(idx) {
      if (idx < 0 || idx >= frames.length) {
        activeFrameIdx = -1;
        loadedImg = null;
        draftBoxes = [];
        selectedBoxIdx = -1;
        markDirty(false);
        if (activeFrameTitle) activeFrameTitle.textContent = "—";
        if (activeFramePos) activeFramePos.textContent = "0 / 0";
        updateProvenanceBadge(null);
        renderCanvasEditor();
        return;
      }
      const wasDirtyName = isDirty && activeFrameIdx >= 0 && frames[activeFrameIdx] && activeFrameIdx !== idx
        ? frames[activeFrameIdx].image_name
        : "";
      activeFrameIdx = idx;
      const fr = frames[idx];
      draftBoxes = cloneBoxes(fr.boxes || []);
      draftCondition = fr.condition || "day";
      selectedBoxIdx = -1;
      if (activeCondSelect) activeCondSelect.value = draftCondition;
      markDirty(false);
      if (wasDirtyName) {
        setFeedback("Switched frames (discarded unsaved draft edits on " + wasDirtyName + ").", false);
      }

      if (activeFrameTitle) {
        activeFrameTitle.textContent = fr.image_name;
        activeFrameTitle.title = fr.image_name;
      }
      if (activeFramePos) activeFramePos.textContent = (idx + 1) + " / " + frames.length;
      updateProvenanceBadge(fr);

      const img = new Image();
      img.onload = function () {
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
        renderCanvasEditor();
      };
      img.src = "/api/annotate/image/" + encodeURIComponent(fr.image_name);
      renderFrameList();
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
      markEmptyBtn.addEventListener("click", function () {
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
        const badgeCls = !labeled ? "cva-icon-sky" : (boxCnt > 0 ? "cva-icon-mint" : "cva-icon-lavender");
        const badgeTxt = !labeled ? "Unlabeled" : (boxCnt > 0 ? String(boxCnt) : "Empty");

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "cva-frame-item " + (idx === activeFrameIdx ? "active" : "");
        btn.title = fr.image_name;
        btn.innerHTML =
          '<span class="d-inline-flex align-items-center gap-2 text-truncate">' +
          '<code class="small">' + escHtml(shortMeta.primary) + "</code>" +
          '<span class="cva-muted" style="font-size:0.71rem;">' + escHtml(shortMeta.tag) + "</span>" +
          "</span>" +
          '<span class="cva-soft-badge ' + badgeCls + '">' + escHtml(badgeTxt) + "</span>";
        btn.addEventListener("click", () => selectFrame(idx));
        frag.appendChild(btn);
      });
      frameListEl.appendChild(frag);
    }

    async function refreshFrames() {
      const res = await apiJson("/api/annotate/frames", "GET");
      if (res.ok && Array.isArray(res.data.frames)) {
        frames = res.data.frames;
        selectFrame(frames.length ? Math.min(Math.max(activeFrameIdx, 0), frames.length - 1) : -1);
      }
    }

    document.querySelectorAll("[data-frame-filter]").forEach((chip) => {
      chip.addEventListener("click", function () {
        currentFilter = chip.getAttribute("data-frame-filter") || "all";
        currentQueuePage = 1;
        document.querySelectorAll("[data-frame-filter]").forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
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

    document.addEventListener("keydown", function (ev) {
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "s") {
        if (activeFrameIdx >= 0) {
          ev.preventDefault();
          saveCurrentFrame({ forceEmpty: false, advanceNext: false });
        }
        return;
      }
      const tag = (document.activeElement && document.activeElement.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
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
      autoCurBtn.addEventListener("click", function () {
        if (activeFrameIdx >= 0 && frames[activeFrameIdx]) {
          runAutoLabel([frames[activeFrameIdx].image_name]);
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
      acceptAllFramesBtn.addEventListener("click", function () {
        const pending = frames
          .filter((f) => f.has_label_file && !(f.reviewed && f.label_source === "human"))
          .map((f) => f.image_name);
        if (!pending.length) {
          setFeedback("All labeled frames have individual human review.", false);
          return;
        }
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
        const revChk = document.getElementById("directYoloZipReviewedCheck");
        fd.append("mark_reviewed", revChk && !revChk.checked ? "false" : "true");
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
    renderFrameList();
    if (frames.length) selectFrame(0);
    else renderCanvasEditor();
  });
})();
