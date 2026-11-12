/* Icon-First HTML5 Canvas Annotator + Multi-Source Upload / Webcam / Phone / RTSP Sampler (SPEC-004) */
(function () {
  "use strict";

  const CLASS_COLORS = {
    0: "#10b981", // person
    1: "#06b6d4", // bicycle
    2: "#3b82f6", // car
    3: "#f59e0b", // motorcycle
    4: "#8b5cf6", // bus
    5: "#ef4444", // truck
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
    const canvas = document.getElementById("annotationCanvas");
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

    document.querySelectorAll("[data-class-dot]").forEach((dot) => {
      const cid = Number(dot.getAttribute("data-class-dot") || 0);
      dot.style.backgroundColor = CLASS_COLORS[cid] || "#3b82f6";
    });

    let frames = Array.isArray(initial.frames) ? initial.frames : [];
    let currentFilter = "all";
    let activeFrameIdx = frames.length ? 0 : -1;
    let activeClassId = 0;
    let sourceMode = "file"; // file | upload | rtsp | webcam | phone
    let boxes = [];
    let selectedBoxIdx = -1;
    let loadedImg = null;
    let isDrawing = false;
    let dragStart = null;
    let dragCurrent = null;

    const feedbackEl = document.getElementById("annotateFeedback");
    const frameListEl = document.getElementById("frameListContainer");
    const frameCountBadge = document.getElementById("frameCountBadge");
    const activeFrameTitle = document.getElementById("activeFrameTitle");
    const conditionSelect = document.getElementById("frameConditionSelect");
    const hardNegCheck = document.getElementById("hardNegativeCheck");
    const boxListEl = document.getElementById("boxInspectorList");
    const boxCountEl = document.getElementById("inspectorBoxCount");
    const coordsReadout = document.getElementById("canvasCoordsReadout");
    const videoInput = document.getElementById("extractVideoInput");
    const uploadBar = document.getElementById("annotateUploadBar");
    const uploadInput = document.getElementById("annotateUploadInput");

    function setFeedback(msg, isError) {
      if (!feedbackEl) return;
      feedbackEl.textContent = msg;
      feedbackEl.style.color = isError ? "#dc2626" : "";
    }

    // Source-mode pill switcher (Clip | Upload | CCTV | Webcam | Phone)
    document.querySelectorAll("[data-source-mode]").forEach((pill) => {
      pill.addEventListener("click", function () {
        sourceMode = pill.getAttribute("data-source-mode") || "file";
        document.querySelectorAll("[data-source-mode]").forEach((p) => p.classList.remove("active"));
        pill.classList.add("active");
        if (uploadBar) {
          uploadBar.classList.toggle("d-none", sourceMode !== "upload");
        }
        if (!videoInput) return;
        if (sourceMode === "webcam") {
          videoInput.value = "webcam:0";
          videoInput.placeholder = "webcam:0";
        } else if (sourceMode === "rtsp") {
          if (!videoInput.value.startsWith("rtsp://")) videoInput.value = "";
          videoInput.placeholder = "rtsp://camera-ip:554/stream1";
        } else if (sourceMode === "phone") {
          if (!videoInput.value.startsWith("http")) videoInput.value = "";
          videoInput.placeholder = "http://192.168.1.50:8080/video";
        } else {
          videoInput.placeholder = "data/raw/...";
        }
      });
    });

    async function uploadBlobOrFile(blob, fname) {
      setFeedback("Uploading " + fname + "...", false);
      const fd = new FormData();
      fd.append("video", blob, fname);
      const resp = await fetch("/api/media/upload", {
        method: "POST",
        headers: { "X-CSRF-Token": getCsrfToken() },
        body: fd,
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        setFeedback(data.error || "Upload failed", true);
        return null;
      }
      if (videoInput) videoInput.value = data.repo_path;
      const dl = document.getElementById("annotateClipList");
      if (dl) {
        const opt = document.createElement("option");
        opt.value = data.repo_path;
        dl.prepend(opt);
      }
      setFeedback("Uploaded → " + data.repo_path + " · click Sample", false);
      return data.repo_path;
    }

    if (uploadInput) {
      uploadInput.addEventListener("change", async function () {
        const f = uploadInput.files && uploadInput.files[0];
        if (!f) return;
        const rel = await uploadBlobOrFile(f, f.name);
        uploadInput.value = "";
        if (rel) {
          sourceMode = "file";
        }
      });
    }

    // Browser camera / mobile phone MediaRecorder capture -> auto upload
    let activeRecorder = null;
    let activeMediaStream = null;
    const recBtn = document.getElementById("browserRecordBtn");
    const recLabel = document.getElementById("browserRecordLabel");
    const camPreview = document.getElementById("browserCamPreview");
    if (recBtn) {
      recBtn.addEventListener("click", async function () {
        if (activeRecorder && activeRecorder.state === "recording") {
          activeRecorder.stop();
          return;
        }
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          setFeedback("Camera API unavailable in this browser context.", true);
          return;
        }
        try {
          activeMediaStream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: "environment" },
            audio: false,
          });
          if (camPreview) {
            camPreview.srcObject = activeMediaStream;
            camPreview.classList.remove("d-none");
            camPreview.play().catch(() => {});
          }
          const chunks = [];
          const mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp8")
            ? "video/webm;codecs=vp8"
            : "video/webm";
          activeRecorder = new MediaRecorder(activeMediaStream, { mimeType: mime });
          activeRecorder.ondataavailable = (e) => {
            if (e.data && e.data.size > 0) chunks.push(e.data);
          };
          activeRecorder.onstop = async () => {
            if (activeMediaStream) {
              activeMediaStream.getTracks().forEach((t) => t.stop());
              activeMediaStream = null;
            }
            if (camPreview) camPreview.classList.add("d-none");
            if (recLabel) recLabel.textContent = "Cam Rec";
            const blob = new Blob(chunks, { type: "video/webm" });
            await uploadBlobOrFile(blob, "cam_capture.webm");
          };
          activeRecorder.start();
          if (recLabel) recLabel.textContent = "Stop Rec";
          setTimeout(() => {
            if (activeRecorder && activeRecorder.state === "recording") activeRecorder.stop();
          }, 5000);
        } catch (err) {
          setFeedback("Camera access denied: " + err.message, true);
        }
      });
    }

    function filteredIndices() {
      const indices = [];
      frames.forEach((f, idx) => {
        if (currentFilter === "unlabeled" && (f.box_count > 0 || f.is_hard_negative)) return;
        if (currentFilter === "labeled" && f.box_count === 0) return;
        if (currentFilter === "hard_neg" && !f.is_hard_negative) return;
        indices.push(idx);
      });
      return indices;
    }

    function renderFrameQueue() {
      if (frameCountBadge) frameCountBadge.textContent = String(frames.length);
      if (!frameListEl) return;
      const visible = filteredIndices();
      if (!visible.length) {
        frameListEl.innerHTML = '<div class="text-center cva-muted small py-3">—</div>';
        return;
      }
      frameListEl.innerHTML = visible
        .map((idx) => {
          const f = frames[idx];
          const isActive = idx === activeFrameIdx ? "active" : "";
          let pill = '<span class="cva-soft-badge cva-icon-peach">0</span>';
          if (f.is_hard_negative) {
            pill = '<span class="cva-soft-badge cva-icon-lavender">∅</span>';
          } else if (f.box_count > 0) {
            pill = '<span class="cva-soft-badge cva-icon-mint">' + f.box_count + "</span>";
          }
          const cond = (f.condition || "day").replace(/_/g, " ");
          return (
            '<button type="button" class="cva-frame-item ' +
            isActive +
            '" data-frame-idx="' +
            idx +
            '">' +
            '<div class="text-truncate">' +
            '<div class="text-truncate">' +
            f.image_name +
            "</div>" +
            '<div class="cva-muted" style="font-size:0.7rem;">' +
            cond +
            "</div>" +
            "</div>" +
            pill +
            "</button>"
          );
        })
        .join("");

      frameListEl.querySelectorAll("[data-frame-idx]").forEach((btn) => {
        btn.addEventListener("click", function () {
          selectFrame(Number(btn.getAttribute("data-frame-idx")));
        });
      });
    }

    function renderBoxInspector() {
      if (boxCountEl) boxCountEl.textContent = String(boxes.length);
      if (!boxListEl) return;
      if (!boxes.length) {
        boxListEl.innerHTML = '<div class="cva-muted small py-2 text-center">—</div>';
        return;
      }
      boxListEl.innerHTML = boxes
        .map((b, idx) => {
          const cname = campusClasses[b.class_id] || String(b.class_id);
          const color = CLASS_COLORS[b.class_id] || "#3b82f6";
          const selStyle = idx === selectedBoxIdx ? "border-color: var(--cva-accent);" : "";
          return (
            '<div class="cva-gate-row py-1 px-2 mb-1" style="' +
            selStyle +
            '" data-box-row="' +
            idx +
            '">' +
            '<span class="d-inline-flex align-items-center gap-2 small">' +
            '<span class="cva-class-dot" style="background:' +
            color +
            '"></span>' +
            "<strong>" +
            cname +
            "</strong>" +
            "</span>" +
            '<button type="button" class="btn btn-sm py-0 px-1 cva-muted" data-remove-box="' +
            idx +
            '" title="Delete">×</button>' +
            "</div>"
          );
        })
        .join("");

      boxListEl.querySelectorAll("[data-box-row]").forEach((row) => {
        row.addEventListener("click", function (ev) {
          if (ev.target && ev.target.hasAttribute("data-remove-box")) return;
          selectedBoxIdx = Number(row.getAttribute("data-box-row"));
          drawCanvas();
          renderBoxInspector();
        });
      });
      boxListEl.querySelectorAll("[data-remove-box]").forEach((btn) => {
        btn.addEventListener("click", function (ev) {
          ev.stopPropagation();
          const rIdx = Number(btn.getAttribute("data-remove-box"));
          boxes.splice(rIdx, 1);
          if (selectedBoxIdx >= boxes.length) selectedBoxIdx = boxes.length - 1;
          drawCanvas();
          renderBoxInspector();
        });
      });
    }

    function drawCanvas() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      if (!loadedImg) {
        ctx.fillStyle = "#94a3b8";
        ctx.font = "14px Inter, system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(frames.length ? "Loading..." : "Sample or Upload Video ↑", canvas.width / 2, canvas.height / 2);
        return;
      }

      ctx.drawImage(loadedImg, 0, 0, canvas.width, canvas.height);

      boxes.forEach((b, idx) => {
        const x1 = (b.xc - b.w / 2) * canvas.width;
        const y1 = (b.yc - b.h / 2) * canvas.height;
        const bw = b.w * canvas.width;
        const bh = b.h * canvas.height;
        const color = CLASS_COLORS[b.class_id] || "#3b82f6";
        const isSel = idx === selectedBoxIdx;

        ctx.strokeStyle = isSel ? "#ffffff" : color;
        ctx.lineWidth = isSel ? 3 : 2;
        ctx.strokeRect(x1, y1, bw, bh);

        const label = campusClasses[b.class_id] || String(b.class_id);
        ctx.font = "600 12px Inter, system-ui, sans-serif";
        const tw = ctx.measureText(label).width + 10;
        const ly = Math.max(18, y1);
        ctx.fillStyle = color;
        ctx.fillRect(x1, ly - 18, tw, 18);
        ctx.fillStyle = "#ffffff";
        ctx.textAlign = "left";
        ctx.fillText(label, x1 + 5, ly - 5);
      });

      if (isDrawing && dragStart && dragCurrent) {
        const x = Math.min(dragStart.x, dragCurrent.x);
        const y = Math.min(dragStart.y, dragCurrent.y);
        const w = Math.abs(dragCurrent.x - dragStart.x);
        const h = Math.abs(dragCurrent.y - dragStart.y);
        ctx.strokeStyle = CLASS_COLORS[activeClassId] || "#3b82f6";
        ctx.setLineDash([5, 4]);
        ctx.lineWidth = 2;
        ctx.strokeRect(x, y, w, h);
        ctx.setLineDash([]);
      }
    }

    function selectFrame(idx) {
      if (idx < 0 || idx >= frames.length) {
        activeFrameIdx = -1;
        loadedImg = null;
        boxes = [];
        selectedBoxIdx = -1;
        if (activeFrameTitle) activeFrameTitle.textContent = "—";
        renderFrameQueue();
        renderBoxInspector();
        drawCanvas();
        return;
      }
      activeFrameIdx = idx;
      const f = frames[idx];
      boxes = (f.boxes || []).map((b) => ({
        class_id: Number(b.class_id),
        xc: Number(b.xc),
        yc: Number(b.yc),
        w: Number(b.w),
        h: Number(b.h),
      }));
      selectedBoxIdx = -1;
      if (activeFrameTitle) activeFrameTitle.textContent = f.image_name;
      if (conditionSelect) conditionSelect.value = f.condition || "day";
      if (hardNegCheck) hardNegCheck.checked = Boolean(f.is_hard_negative);

      loadedImg = null;
      drawCanvas();
      const img = new Image();
      img.onload = function () {
        if (img.naturalWidth > 0 && img.naturalHeight > 0) {
          canvas.width = 960;
          canvas.height = Math.round((960 * img.naturalHeight) / img.naturalWidth);
        }
        loadedImg = img;
        drawCanvas();
      };
      img.src = "/api/annotate/image/" + encodeURIComponent(f.image_name);

      renderFrameQueue();
      renderBoxInspector();
    }

    async function reloadFrames(keepImageName) {
      const res = await apiJson("/api/annotate/frames", "GET");
      if (!res.ok) return;
      frames = res.data.frames || [];
      if (!frames.length) {
        selectFrame(-1);
        return;
      }
      let nextIdx = 0;
      if (keepImageName) {
        const found = frames.findIndex((f) => f.image_name === keepImageName);
        if (found >= 0) nextIdx = found;
      }
      selectFrame(nextIdx);
    }

    function canvasPoint(ev) {
      const rect = canvas.getBoundingClientRect();
      const sx = canvas.width / Math.max(1, rect.width);
      const sy = canvas.height / Math.max(1, rect.height);
      return {
        x: Math.max(0, Math.min(canvas.width, (ev.clientX - rect.left) * sx)),
        y: Math.max(0, Math.min(canvas.height, (ev.clientY - rect.top) * sy)),
      };
    }

    canvas.addEventListener("mousedown", function (ev) {
      if (activeFrameIdx < 0 || !loadedImg) return;
      const pt = canvasPoint(ev);
      dragStart = pt;
      dragCurrent = pt;
      isDrawing = true;
    });

    canvas.addEventListener("mousemove", function (ev) {
      if (!loadedImg) return;
      const pt = canvasPoint(ev);
      if (coordsReadout) {
        coordsReadout.textContent =
          "[" + (pt.x / canvas.width).toFixed(2) + ", " + (pt.y / canvas.height).toFixed(2) + "]";
      }
      if (!isDrawing) return;
      dragCurrent = pt;
      drawCanvas();
    });

    window.addEventListener("mouseup", function (ev) {
      if (!isDrawing) return;
      isDrawing = false;
      const pt = canvasPoint(ev);
      const dx = Math.abs(pt.x - dragStart.x);
      const dy = Math.abs(pt.y - dragStart.y);

      if (dx < 8 && dy < 8) {
        const nx = pt.x / canvas.width;
        const ny = pt.y / canvas.height;
        let hit = -1;
        for (let i = boxes.length - 1; i >= 0; i--) {
          const b = boxes[i];
          if (
            nx >= b.xc - b.w / 2 &&
            nx <= b.xc + b.w / 2 &&
            ny >= b.yc - b.h / 2 &&
            ny <= b.yc + b.h / 2
          ) {
            hit = i;
            break;
          }
        }
        selectedBoxIdx = hit;
      } else {
        const x1 = Math.min(dragStart.x, pt.x) / canvas.width;
        const y1 = Math.min(dragStart.y, pt.y) / canvas.height;
        const x2 = Math.max(dragStart.x, pt.x) / canvas.width;
        const y2 = Math.max(dragStart.y, pt.y) / canvas.height;
        const w = Math.max(0.005, x2 - x1);
        const h = Math.max(0.005, y2 - y1);
        if (hardNegCheck && hardNegCheck.checked) hardNegCheck.checked = false;
        boxes.push({
          class_id: activeClassId,
          xc: Number((x1 + w / 2).toFixed(6)),
          yc: Number((y1 + h / 2).toFixed(6)),
          w: Number(w.toFixed(6)),
          h: Number(h.toFixed(6)),
        });
        selectedBoxIdx = boxes.length - 1;
      }
      dragStart = null;
      dragCurrent = null;
      drawCanvas();
      renderBoxInspector();
    });

    document.querySelectorAll("[data-class-id]").forEach((chip) => {
      chip.addEventListener("click", function () {
        activeClassId = Number(chip.getAttribute("data-class-id") || 0);
        document.querySelectorAll("[data-class-id]").forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        if (selectedBoxIdx >= 0 && selectedBoxIdx < boxes.length) {
          boxes[selectedBoxIdx].class_id = activeClassId;
          drawCanvas();
          renderBoxInspector();
        }
      });
    });

    document.querySelectorAll("[data-frame-filter]").forEach((chip) => {
      chip.addEventListener("click", function () {
        currentFilter = chip.getAttribute("data-frame-filter") || "all";
        document.querySelectorAll("[data-frame-filter]").forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        renderFrameQueue();
      });
    });

    function deleteSelectedBox() {
      if (selectedBoxIdx < 0 || selectedBoxIdx >= boxes.length) return;
      boxes.splice(selectedBoxIdx, 1);
      selectedBoxIdx = boxes.length ? Math.min(selectedBoxIdx, boxes.length - 1) : -1;
      drawCanvas();
      renderBoxInspector();
    }

    const deleteBoxBtn = document.getElementById("deleteBoxBtn");
    if (deleteBoxBtn) deleteBoxBtn.addEventListener("click", deleteSelectedBox);

    if (hardNegCheck) {
      hardNegCheck.addEventListener("change", function () {
        if (hardNegCheck.checked && boxes.length > 0) {
          boxes = [];
          selectedBoxIdx = -1;
          drawCanvas();
          renderBoxInspector();
        }
      });
    }

    const prevBtn = document.getElementById("prevFrameBtn");
    const nextBtn = document.getElementById("nextFrameBtn");
    if (prevBtn) prevBtn.addEventListener("click", () => activeFrameIdx > 0 && selectFrame(activeFrameIdx - 1));
    if (nextBtn)
      nextBtn.addEventListener(
        "click",
        () => activeFrameIdx >= 0 && activeFrameIdx < frames.length - 1 && selectFrame(activeFrameIdx + 1)
      );

    document.addEventListener("keydown", function (ev) {
      const tag = (document.activeElement && document.activeElement.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (ev.key === "Delete" || ev.key === "Backspace") {
        ev.preventDefault();
        deleteSelectedBox();
      } else if (ev.key === "ArrowLeft" && activeFrameIdx > 0) {
        selectFrame(activeFrameIdx - 1);
      } else if (ev.key === "ArrowRight" && activeFrameIdx < frames.length - 1) {
        selectFrame(activeFrameIdx + 1);
      }
    });

    const nativeInput = document.getElementById("extractNativeFps");
    const sampleInput = document.getElementById("extractSampleFps");
    const strideBadge = document.getElementById("computedStrideBadge");
    function updateStridePreview() {
      if (!nativeInput || !sampleInput || !strideBadge) return;
      const n = parseFloat(nativeInput.value) || 20;
      const s = parseFloat(sampleInput.value) || 3;
      strideBadge.textContent = "×" + Math.max(1, Math.round(n / Math.max(0.1, s)));
    }
    if (nativeInput) nativeInput.addEventListener("input", updateStridePreview);
    if (sampleInput) sampleInput.addEventListener("input", updateStridePreview);

    // Unified Sample handler: local file -> /api/annotate/extract, live stream/webcam -> /api/annotate/capture-source
    const extractForm = document.getElementById("extractFramesForm");
    if (extractForm) {
      extractForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        const rawSrc = (videoInput && videoInput.value.trim()) || "";
        const isLiveUri =
          rawSrc.startsWith("rtsp://") ||
          rawSrc.startsWith("http://") ||
          rawSrc.startsWith("https://") ||
          rawSrc.startsWith("webcam:") ||
          /^\d+$/.test(rawSrc);

        setFeedback("Sampling frames...", false);
        const cond = document.getElementById("extractConditionSelect").value;
        const pref = document.getElementById("extractPrefixInput").value || "gateA";
        const sFps = parseFloat(sampleInput.value) || 2.0;

        let res;
        if (isLiveUri) {
          res = await apiJson("/api/annotate/capture-source", "POST", {
            source_uri: rawSrc,
            sample_fps: sFps,
            max_frames: Math.max(1, Math.round(parseFloat(nativeInput.value) || 12)),
            camera_prefix: pref,
            condition: cond,
          });
        } else {
          res = await apiJson("/api/annotate/extract", "POST", {
            video_path: rawSrc,
            native_fps: parseFloat(nativeInput.value),
            sample_fps: sFps,
            camera_prefix: pref,
            condition: cond,
          });
        }

        if (!res.ok) {
          setFeedback(res.data.error || "Sampling failed", true);
          return;
        }
        const firstExtracted = (res.data.extracted_images || [])[0];
        await reloadFrames(firstExtracted);
        setFeedback("+" + (res.data.extracted_images || []).length + " frames", false);
      });
    }

    const autoCurrBtn = document.getElementById("autoLabelCurrentBtn");
    if (autoCurrBtn) {
      autoCurrBtn.addEventListener("click", async function () {
        if (activeFrameIdx < 0 || !frames[activeFrameIdx]) return;
        const currName = frames[activeFrameIdx].image_name;
        const scale = document.getElementById("autoModelScaleSelect").value;
        const conf = parseFloat(document.getElementById("autoConfInput").value) || 0.25;
        setFeedback("COCO " + scale + "...", false);
        const res = await apiJson("/api/annotate/auto-label", "POST", {
          images: [currName],
          model_scale: scale,
          conf_threshold: conf,
        });
        if (!res.ok) {
          setFeedback(res.data.error || "Auto-label error", true);
          return;
        }
        const preds = (res.data.predictions || {})[currName] || [];
        boxes = preds.map((b) => ({
          class_id: Number(b.class_id),
          xc: Number(b.xc),
          yc: Number(b.yc),
          w: Number(b.w),
          h: Number(b.h),
        }));
        if (hardNegCheck && boxes.length > 0) hardNegCheck.checked = false;
        drawCanvas();
        renderBoxInspector();
        setFeedback("COCO → " + boxes.length + " boxes", false);
      });
    }

    const autoBatchBtn = document.getElementById("autoLabelUnlabeledBtn");
    if (autoBatchBtn) {
      autoBatchBtn.addEventListener("click", async function () {
        const unlabeled = frames
          .filter((f) => f.box_count === 0 && !f.is_hard_negative)
          .map((f) => f.image_name);
        if (!unlabeled.length) {
          setFeedback("0 unlabeled", false);
          return;
        }
        const scale = document.getElementById("autoModelScaleSelect").value;
        const conf = parseFloat(document.getElementById("autoConfInput").value) || 0.25;
        setFeedback("Batch COCO (" + unlabeled.length + ")...", false);
        const res = await apiJson("/api/annotate/auto-label", "POST", {
          images: unlabeled,
          model_scale: scale,
          conf_threshold: conf,
        });
        if (!res.ok) {
          setFeedback(res.data.error || "Batch error", true);
          return;
        }
        const predsMap = res.data.predictions || {};
        for (const imgName of unlabeled) {
          const draft = predsMap[imgName] || [];
          const fObj = frames.find((x) => x.image_name === imgName);
          await apiJson("/api/annotate/save", "POST", {
            image_name: imgName,
            condition: (fObj && fObj.condition) || "day",
            is_hard_negative: false,
            boxes: draft,
          });
        }
        const keep = activeFrameIdx >= 0 ? frames[activeFrameIdx].image_name : null;
        await reloadFrames(keep);
        setFeedback("Labeled " + unlabeled.length + " frames", false);
      });
    }

    const saveBtn = document.getElementById("saveAnnotationBtn");
    if (saveBtn) {
      saveBtn.addEventListener("click", async function () {
        if (activeFrameIdx < 0 || !frames[activeFrameIdx]) return;
        const curr = frames[activeFrameIdx];
        const isHardNeg = Boolean(hardNegCheck && hardNegCheck.checked);
        const cond = conditionSelect ? conditionSelect.value : "day";
        const res = await apiJson("/api/annotate/save", "POST", {
          image_name: curr.image_name,
          condition: cond,
          is_hard_negative: isHardNeg,
          boxes: isHardNeg ? [] : boxes,
        });
        if (!res.ok) {
          setFeedback(res.data.error || "Save error", true);
          return;
        }
        await reloadFrames(curr.image_name);
        setFeedback("Saved ✓", false);
      });
    }

    const finBtn = document.getElementById("finalizeDatasetBtn");
    if (finBtn) {
      finBtn.addEventListener("click", async function () {
        setFeedback("Splitting...", false);
        const res = await apiJson("/api/annotate/finalize", "POST", {});
        if (!res.ok) {
          setFeedback(res.data.error || "Split error", true);
          return;
        }
        setFeedback(
          "Split ✓ (" +
            res.data.splits.train +
            " / " +
            res.data.splits.val +
            " / " +
            res.data.splits.test +
            ")",
          false
        );
      });
    }

    if (frames.length > 0) {
      selectFrame(0);
    } else {
      renderFrameQueue();
      renderBoxInspector();
      drawCanvas();
    }
  });
})();
