/* CVAT Task Bridge + Multi-Source Sampler + Read-Only Box Preview (ADR-0003, SPEC-005) */
(function () {
  "use strict";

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
    let activeFrameIdx = frames.length ? 0 : -1;
    let sourceMode = "file";
    let loadedImg = null;

    const feedbackEl = document.getElementById("annotateFeedback");
    const frameListEl = document.getElementById("frameListContainer");
    const frameCountBadge = document.getElementById("frameCountBadge");
    const activeFrameTitle = document.getElementById("activeFrameTitle");
    const boxCountEl = document.getElementById("inspectorBoxCount");
    const videoInput = document.getElementById("extractVideoInput");
    const uploadBar = document.getElementById("annotateUploadBar");
    const uploadInput = document.getElementById("annotateUploadInput");

    function setFeedback(msg, isError) {
      if (!feedbackEl) return;
      feedbackEl.textContent = msg;
      feedbackEl.style.color = isError ? "#dc2626" : "";
    }

    document.querySelectorAll("[data-source-mode]").forEach((pill) => {
      pill.addEventListener("click", function () {
        sourceMode = pill.getAttribute("data-source-mode") || "file";
        document.querySelectorAll("[data-source-mode]").forEach((p) => p.classList.remove("active"));
        pill.classList.add("active");
        if (uploadBar) uploadBar.classList.toggle("d-none", sourceMode !== "upload");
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

    function renderReadOnlyPreview() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (!loadedImg || activeFrameIdx < 0 || !frames[activeFrameIdx]) {
        ctx.fillStyle = "#f1f5f9";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = "#64748b";
        ctx.font = "14px sans-serif";
        ctx.fillText("Select an extracted frame for read-only QA box overlay.", 24, 36);
        return;
      }
      ctx.drawImage(loadedImg, 0, 0, canvas.width, canvas.height);
      const boxes = frames[activeFrameIdx].boxes || [];
      if (boxCountEl) boxCountEl.textContent = String(boxes.length);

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

    function selectFrame(idx) {
      if (idx < 0 || idx >= frames.length) {
        activeFrameIdx = -1;
        loadedImg = null;
        if (activeFrameTitle) activeFrameTitle.textContent = "—";
        renderReadOnlyPreview();
        return;
      }
      activeFrameIdx = idx;
      const fr = frames[idx];
      if (activeFrameTitle) activeFrameTitle.textContent = fr.image_name;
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
      if (frameCountBadge) frameCountBadge.textContent = String(frames.length);
      frameListEl.innerHTML = "";
      frames.forEach((fr, idx) => {
        const boxCnt = (fr.boxes || []).length;
        if (currentFilter === "unlabeled" && boxCnt > 0) return;
        if (currentFilter === "labeled" && boxCnt === 0) return;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "cva-nav-link w-100 text-start justify-content-between py-1 px-2 mb-1 " + (idx === activeFrameIdx ? "active" : "");
        btn.innerHTML = '<span class="text-truncate small">' + fr.image_name + '</span><span class="cva-soft-badge cva-icon-sky">' + boxCnt + "</span>";
        btn.addEventListener("click", () => selectFrame(idx));
        frameListEl.appendChild(btn);
      });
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
        document.querySelectorAll("[data-frame-filter]").forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        renderFrameList();
      });
    });

    const prevBtn = document.getElementById("prevFrameBtn");
    const nextBtn = document.getElementById("nextFrameBtn");
    if (prevBtn) prevBtn.addEventListener("click", () => activeFrameIdx > 0 && selectFrame(activeFrameIdx - 1));
    if (nextBtn) nextBtn.addEventListener("click", () => activeFrameIdx + 1 < frames.length && selectFrame(activeFrameIdx + 1));

    const extractForm = document.getElementById("extractFramesForm");
    if (extractForm) {
      extractForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        const srcVal = (videoInput && videoInput.value.trim()) || "";
        const nativeFps = Number(document.getElementById("extractNativeFps").value || 25);
        const sampleFps = Number(document.getElementById("extractSampleFps").value || 5);
        const condition = document.getElementById("extractConditionSelect").value || "day";
        const isLive = sourceMode === "rtsp" || sourceMode === "webcam" || sourceMode === "phone";
        const endpoint = isLive ? "/api/annotate/capture-source" : "/api/annotate/extract";
        const payload = isLive
          ? { source_uri: srcVal, sample_fps: sampleFps, max_frames: Math.round(nativeFps), condition }
          : { video_path: srcVal, native_fps: nativeFps, sample_fps: sampleFps, condition };
        const res = await apiJson(endpoint, "POST", payload);
        if (!res.ok) {
          setFeedback(res.data.error || "Extraction failed.", true);
          return;
        }
        setFeedback("Sampled " + (res.data.extracted_images || []).length + " frames.", false);
        await refreshFrames();
      });
    }

    async function runAutoLabel(targetImages) {
      if (!targetImages.length) return;
      const scale = (document.getElementById("autoModelScaleSelect") || {}).value || "yolov8m";
      const conf = Number((document.getElementById("autoConfInput") || {}).value || 0.25);
      const res = await apiJson("/api/annotate/auto-label", "POST", {
        images: targetImages,
        model_scale: scale,
        conf_threshold: conf,
      });
      if (!res.ok) {
        setFeedback(res.data.error || "Auto-label failed.", true);
        return;
      }
      setFeedback("COCO auto-labeled " + targetImages.length + " frame(s). Export ZIP to CVAT for edits.", false);
      await refreshFrames();
    }

    const autoCurBtn = document.getElementById("autoLabelCurrentBtn");
    const autoAllBtn = document.getElementById("autoLabelUnlabeledBtn");
    const finBtn = document.getElementById("finalizeDatasetBtn");
    if (autoCurBtn) autoCurBtn.addEventListener("click", () => activeFrameIdx >= 0 && runAutoLabel([frames[activeFrameIdx].image_name]));
    if (autoAllBtn) autoAllBtn.addEventListener("click", () => runAutoLabel(frames.map((f) => f.image_name)));
    if (finBtn) {
      finBtn.addEventListener("click", async function () {
        const res = await apiJson("/api/annotate/finalize", "POST", {});
        setFeedback(res.ok ? "Rebuilt leakage-free splits & profile." : (res.data.error || "Finalize failed."), !res.ok);
      });
    }

    const createTaskForm = document.getElementById("cvatCreateTaskForm");
    if (createTaskForm) {
      createTaskForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        const sel = document.getElementById("cvatTaskSessionSelect");
        const opt = sel && sel.selectedOptions[0];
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

    const importBtn = document.getElementById("cvatImportZipBtn");
    if (importBtn) {
      importBtn.addEventListener("click", async function () {
        const taskId = document.getElementById("importTaskIdSelect").value;
        const fileEl = document.getElementById("cvatImportZipInput");
        const file = fileEl && fileEl.files && fileEl.files[0];
        if (!taskId || !file) return;
        const fd = new FormData();
        fd.append("file", file);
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
      });
    }

    renderFrameList();
    if (frames.length) selectFrame(0);
    else renderReadOnlyPreview();
  });
})();
