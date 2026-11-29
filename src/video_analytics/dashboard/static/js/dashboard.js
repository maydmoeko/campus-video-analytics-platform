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

  function startLivePolling() {
    const liveRoot = document.getElementById("liveTelemetryRoot");
    if (!liveRoot) return;

    const pauseBtn = document.getElementById("toggleStreamPauseBtn");
    const fsBtn = document.getElementById("toggleFullscreenBtn");
    const streamImg = document.getElementById("liveStreamImg");
    const pausedOverlay = document.getElementById("streamPausedOverlay");
    let previewPaused = false;

    if (pauseBtn && streamImg) {
      pauseBtn.addEventListener("click", function () {
        previewPaused = !previewPaused;
        const baseSrc = streamImg.getAttribute("data-stream-src") || "/video_feed";
        if (previewPaused) {
          streamImg.removeAttribute("src");
          if (pausedOverlay) pausedOverlay.classList.remove("d-none");
          pauseBtn.textContent = "Resume";
        } else {
          streamImg.src = baseSrc + (baseSrc.includes("?") ? "&" : "?") + "_t=" + Date.now();
          if (pausedOverlay) pausedOverlay.classList.add("d-none");
          pauseBtn.textContent = "Pause";
        }
      });
    }

    if (fsBtn) {
      fsBtn.addEventListener("click", function () {
        const stage = document.getElementById("liveStreamStage") || streamImg;
        if (!stage) return;
        if (document.fullscreenElement) {
          document.exitFullscreen().catch(() => {});
        } else if (stage.requestFullscreen) {
          stage.requestFullscreen().catch(() => {});
        }
      });
    }

    let pollTimer = null;
    let isRunning = false;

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
        isRunning = String(s.status || "").toLowerCase() === "running";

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
        const srcEl = document.getElementById("hudActiveSource");
        if (srcEl) {
          const srcTxt = s.source_uri || "Standby";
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

        const tbody = document.getElementById("recentEventsBody");
        if (tbody && Array.isArray(s.recent_events)) {
          if (s.recent_events.length === 0) {
            tbody.innerHTML = '<tr><td colspan="5" class="text-center cva-muted py-3">No crossing events recorded yet.</td></tr>';
          } else {
            tbody.innerHTML = s.recent_events
              .slice(0, 10)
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
          }
        }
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
        const res = await postJson("/api/datasets/" + dsId + "/freeze", {});
        if (dsFeedback) {
          dsFeedback.textContent = res.ok
            ? "Frozen #" + dsId + " SHA-256=" + (res.data.manifest_sha256 || "").slice(0, 12)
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

  document.addEventListener("DOMContentLoaded", function () {
    initCustomSelects();
    bindThemeToggle();
    bindSidebarSearch();
    bindMobileSidebarDrawer();
    bindWorkspaceTabs();
    startLivePolling();
    initEventsExplorer();
    initReportsCharts();
    bindOperatorForms();
  });
})();
