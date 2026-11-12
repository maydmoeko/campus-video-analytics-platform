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
      btn.textContent = normalized === "dark" ? "☀ Light" : "🌙 Dark";
      btn.setAttribute("aria-label", "Switch to " + (normalized === "dark" ? "light" : "dark") + " mode");
    }
    window.dispatchEvent(new CustomEvent("cva:themechange", { detail: { theme: normalized } }));
  }

  function getCsrfToken() {
    const meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute("content") : "";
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

  function startLivePolling() {
    const liveRoot = document.getElementById("liveTelemetryRoot");
    if (!liveRoot) return;

    async function refreshStats() {
      try {
        const resp = await fetch("/api/stats", { headers: { Accept: "application/json" } });
        if (!resp.ok) return;
        const s = await resp.json();

        const setTxt = (id, val) => {
          const el = document.getElementById(id);
          if (el) el.textContent = String(val);
        };
        setTxt("kpiTotalIn", s.total_in);
        setTxt("kpiTotalOut", s.total_out);
        setTxt("kpiActiveInside", s.active_inside);
        setTxt("kpiFps", Number(s.fps || 0).toFixed(1));
        setTxt("kpiLatency", Number(s.inference_ms || 0).toFixed(1) + " ms");
        setTxt("streamStatusBadge", (s.status || "idle").toUpperCase());

        if (s.counts_by_class) {
          Object.entries(s.counts_by_class).forEach(([clsName, dirs]) => {
            setTxt("cls-in-" + clsName, dirs.IN || 0);
            setTxt("cls-out-" + clsName, dirs.OUT || 0);
            setTxt("cls-tot-" + clsName, (dirs.IN || 0) + (dirs.OUT || 0));
          });
        }

        const tbody = document.getElementById("recentEventsBody");
        if (tbody && Array.isArray(s.recent_events)) {
          if (s.recent_events.length === 0) {
            tbody.innerHTML = '<tr><td colspan="5" class="text-center cva-muted py-3">No crossing events recorded yet.</td></tr>';
          } else {
            tbody.innerHTML = s.recent_events
              .slice(0, 10)
              .map((ev) => {
                const pill = ev.direction === "IN" ? "cva-pill-in" : "cva-pill-out";
                const ts = (ev.event_timestamp || "").replace("T", " ").slice(0, 19);
                return (
                  "<tr>" +
                  "<td>#" + ev.tracker_track_id + "</td>" +
                  '<td class="text-capitalize">' + ev.class_name + "</td>" +
                  '<td><span class="' + pill + '">' + ev.direction + "</span></td>" +
                  "<td>" + ev.line_name + "</td>" +
                  '<td class="cva-muted small">' + ts + "</td>" +
                  "</tr>"
                );
              })
              .join("");
          }
        }
      } catch (_err) {
        /* keep UI resilient on transient poll errors */
      }
    }

    setInterval(refreshStats, 1500);
  }

  function initReportsCharts() {
    const hourlyCanvas = document.getElementById("hourlyTrafficChart");
    const classCanvas = document.getElementById("classBreakdownChart");
    if (!hourlyCanvas || !classCanvas || typeof window.Chart === "undefined") return;

    const rawDataEl = document.getElementById("reportsInitialData");
    if (!rawDataEl) return;
    const stats = JSON.parse(rawDataEl.textContent || "{}");

    function chartColors() {
      const style = getComputedStyle(document.documentElement);
      return {
        text: style.getPropertyValue("--cva-text").trim() || "#0f172a",
        muted: style.getPropertyValue("--cva-muted").trim() || "#64748b",
        grid: style.getPropertyValue("--cva-chart-grid").trim() || "rgba(15,23,42,0.06)",
      };
    }

    const hourly = stats.hourly_counts || [];
    const labels = hourly.map((h) => (h.hour_utc || "").slice(11, 16) || h.hour_utc);
    const inVals = hourly.map((h) => h.IN || 0);
    const outVals = hourly.map((h) => h.OUT || 0);

    const byClass = stats.counts_by_class || {};
    const clsNames = Object.keys(byClass);
    const clsTotals = clsNames.map((k) => (byClass[k].IN || 0) + (byClass[k].OUT || 0));

    const c = chartColors();
    const hourlyChart = new window.Chart(hourlyCanvas, {
      type: "bar",
      data: {
        labels: labels.length ? labels : ["No Data"],
        datasets: [
          {
            label: "IN (Entries)",
            data: labels.length ? inVals : [0],
            backgroundColor: "#6ee7b7",
            borderColor: "#10b981",
            borderWidth: 1,
            borderRadius: 6,
          },
          {
            label: "OUT (Exits)",
            data: labels.length ? outVals : [0],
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
        labels: clsNames,
        datasets: [
          {
            data: clsTotals,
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

  function bindOperatorForms() {
    const streamForm = document.getElementById("startStreamForm");
    const streamMsg = document.getElementById("streamActionFeedback");
    const srcInput = document.getElementById("videoSourceInput");

    const livePresets = Array.from(document.querySelectorAll("[data-live-preset]"));
    if (livePresets.length && srcInput) {
      livePresets.forEach((btn) => {
        btn.addEventListener("click", function () {
          livePresets.forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          const mode = btn.getAttribute("data-live-preset");
          if (mode === "clip") {
            srcInput.placeholder = "data/raw/...";
            srcInput.focus();
          } else if (mode === "rtsp") {
            if (!srcInput.value.startsWith("rtsp://")) srcInput.value = "";
            srcInput.placeholder = "rtsp://camera-ip:554/stream1";
            srcInput.focus();
          } else if (mode === "webcam") {
            srcInput.value = "webcam:0";
            srcInput.placeholder = "webcam:0";
          } else if (mode === "phone") {
            if (!srcInput.value.startsWith("http")) srcInput.value = "";
            srcInput.placeholder = "http://192.168.1.50:8080/video";
            srcInput.focus();
          }
        });
      });
    }

    const liveUploadInput = document.getElementById("liveUploadInput");
    if (liveUploadInput) {
      liveUploadInput.addEventListener("change", async function () {
        const file = liveUploadInput.files && liveUploadInput.files[0];
        if (!file) return;
        if (streamMsg) streamMsg.textContent = "Uploading " + file.name + "...";
        const fd = new FormData();
        fd.append("video", file);
        try {
          const resp = await fetch("/api/media/upload", {
            method: "POST",
            headers: { "X-CSRF-Token": getCsrfToken() },
            body: fd,
          });
          const data = await resp.json().catch(() => ({}));
          if (!resp.ok) {
            if (streamMsg) streamMsg.textContent = "Upload error: " + (data.error || resp.status);
            return;
          }
          if (srcInput) srcInput.value = data.repo_path;
          const dl = document.getElementById("clipSuggestions");
          if (dl && data.repo_path) {
            const opt = document.createElement("option");
            opt.value = data.repo_path;
            dl.prepend(opt);
          }
          if (streamMsg) streamMsg.textContent = "Uploaded: " + data.repo_path;
        } catch (_err) {
          if (streamMsg) streamMsg.textContent = "Upload failed.";
        } finally {
          liveUploadInput.value = "";
        }
      });
    }

    if (streamForm) {
      streamForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        const res = await postJson("/api/pipeline/start", {
          video_source: srcInput ? srcInput.value : "",
        });
        if (streamMsg) {
          streamMsg.textContent = res.ok
            ? "Live: " + res.data.source_uri
            : "Error: " + (res.data.error || res.status);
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
        const payload = {
          scale: document.getElementById("trainScaleSelect").value,
          profile: profEl ? profEl.value : "campus_lighting",
          epochs: parseInt(document.getElementById("trainEpochsInput").value, 10),
          batch: parseInt(document.getElementById("trainBatchInput").value, 10),
          dry_run: document.getElementById("trainDryRunCheck").checked,
        };
        const res = await postJson("/api/train", payload);
        if (trainMsg) {
          trainMsg.textContent = res.ok
            ? "Training job (" + res.data.status + "): " + payload.scale + " · " + payload.profile + " FP32"
            : "Error (" + res.status + "): " + (res.data.error || "Busy");
        }
      });
    }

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
          const t1 = g.T1_dataset_hygiene || {};
          const t2 = g.T2_detection_and_illumination || {};
          const t3 = g.T3_tracking_and_fps_stress || {};
          const t4 = g.T4_counting_and_latency || {};
          gateResBox.innerHTML =
            '<div class="cva-gate-row"><span><strong>T1</strong> · Dataset Hygiene &amp; Split Leakage (' +
            (t1.session_split_overlaps || 0) +
            ")</span>" +
            badge(t1.passed) +
            "</div>" +
            '<div class="cva-gate-row"><span><strong>T2</strong> · Stratified mAP@0.5 (' +
            Number((t2.overall || {}).map50 || 0).toFixed(3) +
            ") · Hard-Neg FP (" +
            ((t2.hard_negative_audit || {}).false_positive_boxes || 0) +
            ")</span>" +
            badge(t2.passed) +
            "</div>" +
            '<div class="cva-gate-row"><span><strong>T3</strong> · ByteTrack MOTA (' +
            Number(t3.mota || 0).toFixed(1) +
            "%) · IDF1 (" +
            Number(t3.idf1 || 0).toFixed(1) +
            "%)</span>" +
            badge(t3.passed) +
            "</div>" +
            '<div class="cva-gate-row"><span><strong>T4</strong> · Gate Count Acc (' +
            Number(t4.overall_counting_accuracy_pct || 0).toFixed(1) +
            "%) · " +
            Number(t4.avg_fps || 0).toFixed(1) +
            " FPS</span>" +
            badge(t4.passed) +
            "</div>" +
            (d.overall_passed
              ? '<button type="button" id="promoteCertifiedBtn" class="cva-btn-charcoal w-100 justify-content-center mt-2">Promote Certified Model #' +
              candId +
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
  }

  function bindWorkspaceTabs() {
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

  document.addEventListener("DOMContentLoaded", function () {
    bindThemeToggle();
    bindSidebarSearch();
    bindWorkspaceTabs();
    startLivePolling();
    initReportsCharts();
    bindOperatorForms();
  });
})();
