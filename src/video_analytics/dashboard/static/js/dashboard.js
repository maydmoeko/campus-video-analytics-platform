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
    if (streamForm) {
      streamForm.addEventListener("submit", async function (ev) {
        ev.preventDefault();
        const srcInput = document.getElementById("videoSourceInput");
        const res = await postJson("/api/pipeline/start", {
          video_source: srcInput ? srcInput.value : "",
        });
        if (streamMsg) {
          streamMsg.textContent = res.ok
            ? "Started stream: " + res.data.source_uri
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
        const payload = {
          scale: document.getElementById("trainScaleSelect").value,
          epochs: parseInt(document.getElementById("trainEpochsInput").value, 10),
          batch: parseInt(document.getElementById("trainBatchInput").value, 10),
          dry_run: document.getElementById("trainDryRunCheck").checked,
        };
        const res = await postJson("/api/train", payload);
        if (trainMsg) {
          trainMsg.textContent = res.ok
            ? "Training job (" + res.data.status + "): " + payload.scale + " FP32"
            : "Error (" + res.status + "): " + (res.data.error || "Busy");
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
