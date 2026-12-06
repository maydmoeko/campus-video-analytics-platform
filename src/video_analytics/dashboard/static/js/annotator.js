/* CVAT Task Bridge + Multi-Source Sampler + Paginated QA Box Preview (ADR-0003, SPEC-005 + SPEC-007) */
(function () {
  "use strict";

  const PAGE_SIZE = 40;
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
    const isSeminar2 = initial.ui_profile === "seminar2";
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
    let sourceMode = "file";
    let loadedImg = null;
    let isBusy = false;

    const feedbackEl = document.getElementById("annotateFeedback");
    const frameListEl = document.getElementById("frameListContainer");
    const frameCountBadge = document.getElementById("frameCountBadge");
    const activeFrameTitle = document.getElementById("activeFrameTitle");
    const activeFramePos = document.getElementById("activeFramePos");
    const activeFrameProvBadge = document.getElementById("activeFrameProvenanceBadge");
    const acceptFrameBtn = document.getElementById("acceptFrameReviewBtn");
    const acceptAllFramesBtn = document.getElementById("acceptAllFramesReviewBtn");
    const activeFrameLegend = document.getElementById("activeFrameLegend");
    const boxCountEl = document.getElementById("inspectorBoxCount");
    const videoInput = document.getElementById("extractVideoInput");
    const nativeFpsInput = document.getElementById("extractNativeFps");
    const sampleFpsInput = document.getElementById("extractSampleFps");
    const strideBadge = document.getElementById("computedStrideBadge");
    const uploadBar = document.getElementById("annotateUploadBar");
    const uploadInput = document.getElementById("annotateUploadInput");
    const frameSearchInput = document.getElementById("frameSearchInput");
    const framePrevPageBtn = document.getElementById("framePrevPageBtn");
    const frameNextPageBtn = document.getElementById("frameNextPageBtn");
    const framePageReadout = document.getElementById("framePageReadout");

    function setFeedback(msg, isError) {
      if (!feedbackEl) return;
      feedbackEl.textContent = msg;
      feedbackEl.style.color = isError ? "#dc2626" : "";
    }

    function setBusy(busy, label) {
      isBusy = busy;
      ["extractSubmitBtn", "autoLabelCurrentBtn", "autoLabelUnlabeledBtn", "finalizeDatasetBtn", "cvatImportZipBtn", "directYoloZipBtn", "acceptFrameReviewBtn", "acceptAllFramesReviewBtn"].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.disabled = busy;
      });
      if (busy && label) setFeedback(label, false);
    }

    function updateStridePreview() {
      if (!strideBadge || !nativeFpsInput || !sampleFpsInput) return;
      const n = Number(nativeFpsInput.value || 25);
      const s = Number(sampleFpsInput.value || 2);
      const stride = s > 0 ? Math.max(1, Math.round(n / s)) : 1;
      strideBadge.textContent = "Stride ×" + stride;
    }

    if (nativeFpsInput) nativeFpsInput.addEventListener("input", updateStridePreview);
    if (sampleFpsInput) sampleFpsInput.addEventListener("input", updateStridePreview);

    document.querySelectorAll("[data-source-mode]").forEach((pill) => {
      pill.addEventListener("click", function () {
        sourceMode = pill.getAttribute("data-source-mode") || "file";
        document.querySelectorAll("[data-source-mode]").forEach((p) => p.classList.remove("active"));
        pill.classList.add("active");
        if (uploadBar) uploadBar.classList.toggle("d-none", sourceMode !== "upload");
        const natLbl = document.getElementById("extractNativeFpsLabel");
        if (natLbl) {
          natLbl.textContent = (sourceMode === "rtsp" || sourceMode === "webcam" || sourceMode === "phone") ? "Max Frames" : "Native FPS";
        }
        if (!videoInput) return;
        if (sourceMode === "webcam") videoInput.value = "webcam:0";
        else if (sourceMode === "rtsp") videoInput.value = "rtsp://camera-host:554/stream";
        else if (sourceMode === "phone") videoInput.value = "http://192.168.1.50:8080/video";
      });
    });

    if (uploadInput) {
      uploadInput.addEventListener("change", async function () {
        const file = uploadInput.files && uploadInput.files[0];
        if (!file) return;
        const fd = new FormData();
        fd.append("video", file);
        setFeedback("Uploading video...", false);
        const resp = await fetch("/api/media/upload", {
          method: "POST",
          headers: { "X-CSRF-Token": getCsrfToken() },
          body: fd,
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) {
          setFeedback(data.error || "Upload failed.", true);
          return;
        }
        if (videoInput) videoInput.value = data.repo_path;
        setFeedback("Uploaded " + data.repo_path, false);
      });
    }

    function getFilteredIndices() {
      const q = currentSearch.trim().toLowerCase();
      const out = [];
      for (let i = 0; i < frames.length; i++) {
        const fr = frames[i];
        const boxCnt = (fr.boxes || []).length;
        if (currentFilter === "unlabeled" && boxCnt > 0) continue;
        if (currentFilter === "labeled" && boxCnt === 0) continue;
        if (q) {
          const hay = ((fr.image_name || "") + " " + (fr.condition || "")).toLowerCase();
          if (!hay.includes(q)) continue;
        }
        out.push(i);
      }
      return out;
    }

    function updateFilterCounts() {
      let labeled = 0;
      for (let i = 0; i < frames.length; i++) {
        if ((frames[i].boxes || []).length > 0) labeled += 1;
      }
      const allEl = document.getElementById("filterCountAll");
      const unlEl = document.getElementById("filterCountUnlabeled");
      const labEl = document.getElementById("filterCountLabeled");
      if (allEl) allEl.textContent = String(frames.length);
      if (unlEl) unlEl.textContent = String(frames.length - labeled);
      if (labEl) labEl.textContent = String(labeled);
      if (frameCountBadge) frameCountBadge.textContent = String(frames.length);
    }

    function renderActiveLegend(boxes) {
      if (!activeFrameLegend) return;
      if (!boxes || !boxes.length) {
        activeFrameLegend.textContent = isSeminar2
          ? "Box overlay preview (0 boxes — click Auto-Label or Import YOLO .zip)"
          : "Read-only QA box overlay (0 boxes — click Auto-Label or edit inside local CVAT)";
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

    function renderReadOnlyPreview() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (!loadedImg || activeFrameIdx < 0 || !frames[activeFrameIdx]) {
        ctx.fillStyle = "#0f172a";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = "#94a3b8";
        ctx.font = "15px sans-serif";
        ctx.fillText("Select an extracted frame for read-only QA box overlay.", 24, 40);
        if (boxCountEl) boxCountEl.textContent = "0";
        renderActiveLegend([]);
        return;
      }
      ctx.drawImage(loadedImg, 0, 0, canvas.width, canvas.height);
      const boxes = frames[activeFrameIdx].boxes || [];
      if (boxCountEl) boxCountEl.textContent = String(boxes.length);
      renderActiveLegend(boxes);

      boxes.forEach((b) => {
        const x = (b.xc - b.w * 0.5) * canvas.width;
        const y = (b.yc - b.h * 0.5) * canvas.height;
        const bw = b.w * canvas.width;
        const bh = b.h * canvas.height;
        const col = CLASS_COLORS[b.class_id] || "#3b82f6";
        ctx.strokeStyle = col;
        ctx.lineWidth = 2;
        ctx.strokeRect(x, y, bw, bh);
        const label = campusClasses[b.class_id] || String(b.class_id);
        ctx.fillStyle = col;
        ctx.fillRect(x, Math.max(0, y - 18), Math.max(48, label.length * 8 + 10), 18);
        ctx.fillStyle = "#ffffff";
        ctx.font = "12px sans-serif";
        ctx.fillText(label, x + 4, Math.max(12, y - 5));
      });
    }

    function updateProvenanceBadge(fr) {
      if (!activeFrameProvBadge) return;
      if (!fr || !fr.has_label_file) {
        activeFrameProvBadge.textContent = "Unlabeled";
        activeFrameProvBadge.className = "cva-soft-badge cva-icon-sky";
        if (acceptFrameBtn) acceptFrameBtn.disabled = true;
        return;
      }
      const src = fr.label_source || "curated";
      const rev = Boolean(fr.reviewed);
      activeFrameProvBadge.textContent = rev ? (src + " · Reviewed") : (src + " · Needs Review");
      activeFrameProvBadge.className = "cva-soft-badge " + (rev ? "cva-icon-mint" : "cva-icon-lavender");
      if (acceptFrameBtn) acceptFrameBtn.disabled = isBusy || rev;
    }

    function selectFrame(idx) {
      if (idx < 0 || idx >= frames.length) {
        activeFrameIdx = -1;
        loadedImg = null;
        if (activeFrameTitle) activeFrameTitle.textContent = "—";
        if (activeFramePos) activeFramePos.textContent = "0 / 0";
        updateProvenanceBadge(null);
        renderReadOnlyPreview();
        return;
      }
      activeFrameIdx = idx;
      const fr = frames[idx];
      if (activeFrameTitle) {
        activeFrameTitle.textContent = fr.image_name;
        activeFrameTitle.title = fr.image_name;
      }
      if (activeFramePos) activeFramePos.textContent = (idx + 1) + " / " + frames.length;
      updateProvenanceBadge(fr);
      const img = new Image();
      img.onload = function () {
        loadedImg = img;
        renderReadOnlyPreview();
      };
      img.src = "/api/annotate/image/" + encodeURIComponent(fr.image_name);
      renderFrameList();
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
        const boxCnt = (fr.boxes || []).length;
        const shortMeta = formatShortFrameLabel(fr.image_name, fr.condition);
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "cva-frame-item " + (idx === activeFrameIdx ? "active" : "");
        btn.title = fr.image_name;
        btn.innerHTML =
          '<span class="d-inline-flex align-items-center gap-2 text-truncate">' +
          '<code class="small">' + escHtml(shortMeta.primary) + "</code>" +
          '<span class="cva-muted" style="font-size:0.71rem;">' + escHtml(shortMeta.tag) + "</span>" +
          "</span>" +
          '<span class="cva-soft-badge ' + (boxCnt > 0 ? "cva-icon-mint" : "cva-icon-sky") + '">' + boxCnt + "</span>";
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
      const tag = (document.activeElement && document.activeElement.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        stepFrame(-1);
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        stepFrame(1);
      }
    });

    const extractForm = document.getElementById("extractFramesForm");
    if (extractForm) {
      extractForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        if (isBusy) return;
        const srcVal = (videoInput && videoInput.value.trim()) || "";
        const nativeFps = Number(nativeFpsInput ? nativeFpsInput.value : 25);
        const sampleFps = Number(sampleFpsInput ? sampleFpsInput.value : 2);
        const condition = document.getElementById("extractConditionSelect").value || "day";
        const isLive = sourceMode === "rtsp" || sourceMode === "webcam" || sourceMode === "phone";
        const endpoint = isLive ? "/api/annotate/capture-source" : "/api/annotate/extract";
        const payload = isLive
          ? { source_uri: srcVal, sample_fps: sampleFps, max_frames: Math.round(nativeFps), condition }
          : { video_path: srcVal, native_fps: nativeFps, sample_fps: sampleFps, condition };
        setBusy(true, "Sampling frames from " + srcVal + "...");
        try {
          const res = await apiJson(endpoint, "POST", payload);
          if (!res.ok) {
            setFeedback(res.data.error || "Extraction failed.", true);
            return;
          }
          setFeedback("Sampled " + (res.data.extracted_images || []).length + " frames.", false);
          await refreshFrames();
        } finally {
          setBusy(false);
        }
      });
    }

    async function runAutoLabel(targetImages) {
      if (isBusy) return;
      if (!targetImages.length) {
        setFeedback(
          isSeminar2
            ? "No unlabeled frames remaining. Select any frame to re-run Auto-Label or click Build Splits."
            : "No unlabeled frames remaining. Select a single frame to re-label or edit inside local CVAT.",
          false
        );
        return;
      }
      const scale = (document.getElementById("autoModelScaleSelect") || {}).value || "yolov8m";
      const conf = Number((document.getElementById("autoConfInput") || {}).value || 0.25);
      setBusy(true, "Running COCO (" + scale + ") on " + targetImages.length + " frame(s)...");
      try {
        const res = await apiJson("/api/annotate/auto-label", "POST", {
          images: targetImages,
          model_scale: scale,
          conf_threshold: conf,
          persist: isSeminar2,
        });
        if (!res.ok) {
          setFeedback(res.data.error || "Auto-label failed.", true);
          return;
        }
        setFeedback(
          isSeminar2
            ? "COCO auto-labeled & saved " + targetImages.length + " frame(s). Click Build Splits when ready."
            : "COCO auto-labeled " + targetImages.length + " frame(s). Export ZIP to CVAT for human QA.",
          false
        );
        await refreshFrames();
      } finally {
        setBusy(false);
      }
    }

    const autoCurBtn = document.getElementById("autoLabelCurrentBtn");
    const autoAllBtn = document.getElementById("autoLabelUnlabeledBtn");
    const finBtn = document.getElementById("finalizeDatasetBtn");
    if (autoCurBtn) autoCurBtn.addEventListener("click", () => activeFrameIdx >= 0 && runAutoLabel([frames[activeFrameIdx].image_name]));
    if (autoAllBtn) {
      autoAllBtn.addEventListener("click", function () {
        const unlabeledNames = frames
          .filter((f) => !(f.boxes || []).length)
          .map((f) => f.image_name);
        runAutoLabel(unlabeledNames);
      });
    }
    async function markFramesReviewed(targetImages) {
      if (isBusy || !targetImages.length) return;
      setBusy(true, "Marking " + targetImages.length + " frame(s) as human-reviewed...");
      try {
        const res = await apiJson("/api/annotate/review", "POST", {
          images: targetImages,
          reviewed: true,
        });
        if (!res.ok) {
          setFeedback(res.data.error || "Review update failed.", true);
          return;
        }
        setFeedback("Marked " + res.data.reviewed_count + " frame(s) as human-reviewed.", false);
        await refreshFrames();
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
          .filter((f) => f.has_label_file && !f.reviewed)
          .map((f) => f.image_name);
        if (!pending.length) {
          setFeedback("All labeled frames are already marked human-reviewed.", false);
          return;
        }
        markFramesReviewed(pending);
      });
    }

    if (finBtn) {
      finBtn.addEventListener("click", async function () {
        if (isBusy) return;
        setBusy(true, "Rebuilding leakage-free 64/20/16 splits and health profile...");
        try {
          const res = await apiJson("/api/annotate/finalize", "POST", {});
          setFeedback(res.ok ? "Rebuilt leakage-free splits & profile." : (res.data.error || "Finalize failed."), !res.ok);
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
        const scale = (document.getElementById("autoModelScaleSelect") || {}).value || "yolov8m";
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
          setFeedback(
            resp.ok
              ? "Imported YOLO labels for " + data.labeled_frames + " frame(s)."
              : (data.error || "YOLO ZIP import failed."),
            !resp.ok
          );
          if (resp.ok) await refreshFrames();
        } finally {
          setBusy(false);
        }
      });
    }

    updateStridePreview();
    renderFrameList();
    if (frames.length) selectFrame(0);
    else renderReadOnlyPreview();
  });
})();
