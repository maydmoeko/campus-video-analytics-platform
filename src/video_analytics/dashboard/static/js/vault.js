/* Icon-First Project Data & Model Vault Controller (SPEC-004 + SPEC-007) */
(function () {
  "use strict";

  const SVG_PLAY =
    '<svg class="cva-icon-svg" width="12" height="12" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><polygon points="6 4 20 12 6 20 6 4"></polygon></svg>';
  const SVG_EDIT =
    '<svg class="cva-icon-svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M12 20h9"></path><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4Z"></path></svg>';
  const SVG_LIVE =
    '<svg class="cva-icon-svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><polygon points="5 3 19 12 5 21 5 3"></polygon></svg>';

  function getCsrfToken() {
    const meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute("content") : "";
  }

  function fmtSize(bytes) {
    const n = Number(bytes || 0);
    if (!n) return "—";
    if (n >= 1024 * 1024) return (n / (1024 * 1024)).toFixed(1) + " MB";
    if (n >= 1024) return Math.round(n / 1024) + " KB";
    return n + " B";
  }

  function escHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeRelUrl(u) {
    const s = String(u || "").trim();
    return s.startsWith("/") && !s.startsWith("//") ? s : "";
  }

  document.addEventListener("DOMContentLoaded", function () {
    const grid = document.getElementById("vaultGrid");
    const initEl = document.getElementById("vaultInitialData");
    if (!grid || !initEl) return;

    let state = JSON.parse(initEl.textContent || "{}");
    let currentCat = state.category || "raw_videos";
    let currentTier = state.tier || "all";
    let currentPage = state.page || 1;
    let currentQuery = "";

    const feedbackEl = document.getElementById("vaultFeedback");
    const pageReadout = document.getElementById("vaultPageReadout");
    const totalBadge = document.getElementById("vaultTotalBadge");
    const prevBtn = document.getElementById("vaultPrevBtn");
    const nextBtn = document.getElementById("vaultNextBtn");
    const searchInput = document.getElementById("vaultSearchInput");
    const uploadInput = document.getElementById("vaultUploadInput");
    const tierBar = document.getElementById("vaultTierBar");

    function setMsg(msg, isErr) {
      if (!feedbackEl) return;
      feedbackEl.textContent = msg || "";
      feedbackEl.classList.toggle("cva-text-danger", Boolean(isErr));
    }

    function openPreview(title, kind, mediaUrl) {
      const safeUrl = safeRelUrl(mediaUrl);
      if (!safeUrl) return;
      const modalEl = document.getElementById("vaultPreviewModal");
      const titleEl = document.getElementById("vaultModalTitle");
      const bodyEl = document.getElementById("vaultModalBody");
      if (!modalEl || !bodyEl || typeof window.bootstrap === "undefined") return;
      if (titleEl) titleEl.textContent = title;
      if (kind === "video") {
        bodyEl.innerHTML =
          '<video src="' +
          escHtml(safeUrl) +
          '" controls preload="metadata" style="width:100%;max-height:65vh;border-radius:10px;background:#0f172a;"></video>';
      } else {
        bodyEl.innerHTML =
          '<img src="' +
          escHtml(safeUrl) +
          '" alt="' +
          escHtml(title) +
          '" style="max-width:100%;max-height:65vh;border-radius:10px;">';
      }
      const m = window.bootstrap.Modal.getOrCreateInstance(modalEl);
      modalEl.addEventListener(
        "hidden.bs.modal",
        function () {
          bodyEl.innerHTML = "";
        },
        { once: true }
      );
      m.show();
    }

    function updateTierBar(data) {
      if (!tierBar) return;
      const isSplitCat =
        data.category === "train_data" ||
        data.category === "val_data" ||
        data.category === "test_data";
      tierBar.classList.toggle("d-none", !isSplitCat);
      if (!isSplitCat) return;
      const counts = data.tier_counts || {};
      tierBar.querySelectorAll("[data-vault-tier]").forEach((btn) => {
        const t = btn.getAttribute("data-vault-tier") || "all";
        btn.classList.toggle("active", t === (data.tier || "all"));
        if (t === "tracking_gt") {
          btn.classList.toggle("d-none", !counts.tracking_gt);
        }
        if (t === "campus6") {
          btn.textContent = "Campus6 (" + (counts.campus6 || 0) + ")";
        } else if (t === "legacy_crop") {
          btn.textContent = "Legacy Crops (" + (counts.legacy_crop || 0) + ")";
        } else if (t === "tracking_gt") {
          btn.textContent = "Tracking GT (" + (counts.tracking_gt || 0) + ")";
        } else {
          const allSum =
            (counts.campus6 || 0) + (counts.legacy_crop || 0) + (counts.tracking_gt || 0);
          btn.textContent = "All (" + allSum + ")";
        }
      });
    }

    function renderVault(data) {
      const summary = data.summary || {};
      Object.keys(summary).forEach((k) => {
        const badge = document.querySelector('[data-vault-count="' + k + '"]');
        if (badge) badge.textContent = String(summary[k]);
      });

      document.querySelectorAll("[data-vault-cat]").forEach((btn) => {
        btn.classList.toggle("active", btn.getAttribute("data-vault-cat") === data.category);
      });
      updateTierBar(data);

      const items = data.items || [];
      if (totalBadge) totalBadge.textContent = data.total + " items";
      if (pageReadout) pageReadout.textContent = data.page + " / " + data.total_pages;
      if (prevBtn) prevBtn.disabled = data.page <= 1;
      if (nextBtn) nextBtn.disabled = data.page >= data.total_pages;

      if (!items.length) {
        grid.innerHTML =
          '<div class="cva-card p-4 text-center cva-muted small" style="grid-column: 1 / -1;">No matching items in this category.</div>';
        return;
      }

      grid.innerHTML = items
        .map((it) => {
          const name = escHtml(it.name);
          const label = escHtml(it.display_label || it.name);
          const rpath = escHtml(it.repo_path);
          if (it.kind === "video") {
            const tag = it.source_group === "upload" ? "Upload" : "CCTV";
            const tagCls = it.source_group === "upload" ? "cva-icon-mint" : "cva-icon-sky";
            const posterSrc = escHtml(it.thumb_url || it.media_url);
            return (
              '<div class="cva-thumb-card">' +
              '<div class="cva-thumb-video-wrap" role="button" tabindex="0" aria-label="Preview video ' +
              name +
              '" data-preview-kind="video" data-preview-url="' +
              escHtml(safeRelUrl(it.media_url)) +
              '" data-preview-title="' +
              name +
              '" title="Click or press Enter to preview video">' +
              '<img class="cva-thumb-media" loading="lazy" decoding="async" src="' +
              escHtml(safeRelUrl(it.thumb_url || it.media_url)) +
              '" alt="' +
              name +
              '">' +
              '<span class="cva-play-badge-overlay" aria-hidden="true">' +
              SVG_PLAY +
              "</span>" +
              "</div>" +
              '<div class="p-2">' +
              '<div class="d-flex justify-content-between align-items-center gap-1 mb-1">' +
              '<span class="small fw-semibold text-truncate" title="' +
              rpath +
              '">' +
              label +
              "</span>" +
              '<span class="cva-soft-badge ' +
              tagCls +
              '">' +
              tag +
              "</span>" +
              "</div>" +
              '<div class="d-flex justify-content-between align-items-center gap-1">' +
              '<span class="cva-muted" style="font-size:0.72rem;">' +
              fmtSize(it.size_bytes) +
              "</span>" +
              '<div class="d-flex gap-1">' +
              '<a class="cva-action-pill" href="/data/annotation?clip=' +
              encodeURIComponent(it.repo_path) +
              '" title="Sample &amp; annotate this clip">' +
              SVG_EDIT +
              "<span>Annotate</span></a>" +
              '<a class="cva-action-pill" href="/?clip=' +
              encodeURIComponent(it.repo_path) +
              '" title="Open clip in Live view">' +
              SVG_LIVE +
              "<span>Live</span></a>" +
              "</div>" +
              "</div>" +
              "</div>" +
              "</div>"
            );
          }

          if (it.kind === "image") {
            const tierLabel = it.dataset_tier === "campus6" ? "Campus6" : it.dataset_tier === "legacy_crop" ? "Legacy" : (it.dataset_tier || "Image");
            const tierCls = it.dataset_tier === "campus6" ? "cva-icon-sky" : "cva-icon-lavender";
            const boxesBadge =
              it.box_count !== undefined
                ? it.is_hard_negative
                  ? '<span class="cva-soft-badge cva-icon-lavender" title="Hard-negative">Empty</span>'
                  : '<span class="cva-soft-badge cva-icon-mint" title="Bounding boxes">' +
                    escHtml(it.box_count) +
                    " box</span>"
                : "";
            const thumbSrc = escHtml(safeRelUrl(it.thumb_url || it.media_url));
            return (
              '<div class="cva-thumb-card">' +
              '<img class="cva-thumb-media" role="button" tabindex="0" aria-label="Preview image ' +
              name +
              '" loading="lazy" decoding="async" src="' +
              thumbSrc +
              '" alt="' +
              name +
              '" data-preview-kind="image" data-preview-url="' +
              escHtml(safeRelUrl(it.media_url)) +
              '" data-preview-title="' +
              name +
              '">' +
              '<div class="p-2">' +
              '<div class="d-flex justify-content-between align-items-center gap-1 mb-1">' +
              '<span class="small fw-semibold text-truncate" title="' +
              rpath +
              '">' +
              label +
              "</span>" +
              '<span class="cva-soft-badge ' +
              tierCls +
              '">' +
              escHtml(tierLabel) +
              "</span>" +
              "</div>" +
              '<div class="d-flex justify-content-between align-items-center gap-1">' +
              '<span class="cva-muted text-truncate" style="font-size:0.7rem;" title="' +
              rpath +
              '">' +
              name +
              "</span>" +
              boxesBadge +
              "</div>" +
              "</div>" +
              "</div>"
            );
          }

          // Pretrained / Trained / Artifact Card
          const badge = it.gate_certified
            ? '<span class="cva-soft-badge cva-icon-mint">Certified</span>'
            : it.cached_locally
            ? '<span class="cva-soft-badge cva-icon-sky">Cached</span>'
            : '<span class="cva-soft-badge cva-icon-lavender">Model</span>';
          const targetHref = it.kind === "pretrained_weight" ? "/data/annotation" : "/training";
          return (
            '<div class="cva-thumb-card p-3 d-flex flex-column justify-content-between">' +
            '<div class="d-flex justify-content-between align-items-start gap-2 mb-2">' +
            '<span class="fw-semibold small text-truncate" title="' +
            rpath +
            '">' +
            name +
            "</span>" +
            badge +
            "</div>" +
            '<div class="d-flex justify-content-between align-items-center">' +
            '<span class="cva-muted" style="font-size:0.72rem;">' +
            fmtSize(it.size_bytes) +
            "</span>" +
            '<a class="cva-action-pill" href="' +
            targetHref +
            '" title="Open tool">Open</a>' +
            "</div>" +
            "</div>"
          );
        })
        .join("");

      grid.querySelectorAll("[data-preview-url]").forEach((el) => {
        const triggerPreview = function () {
          openPreview(
            el.getAttribute("data-preview-title") || "",
            el.getAttribute("data-preview-kind") || "image",
            el.getAttribute("data-preview-url") || ""
          );
        };
        el.addEventListener("click", triggerPreview);
        el.addEventListener("keydown", function (ev) {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            triggerPreview();
          }
        });
      });
    }

    let vaultAbortCtrl = null;
    async function loadVault(cat, page, q, tier) {
      const effTier = tier !== undefined ? tier : currentTier;
      if (vaultAbortCtrl) vaultAbortCtrl.abort();
      vaultAbortCtrl = typeof AbortController !== "undefined" ? new AbortController() : null;
      const url =
        "/api/vault/assets?category=" +
        encodeURIComponent(cat) +
        "&page=" +
        page +
        "&per_page=24&q=" +
        encodeURIComponent(q || "") +
        "&tier=" +
        encodeURIComponent(effTier || "all");
      try {
        const resp = await fetch(url, {
          headers: { Accept: "application/json" },
          signal: vaultAbortCtrl ? vaultAbortCtrl.signal : undefined,
        });
        if (!resp.ok) {
          if (feedbackEl) {
            feedbackEl.textContent = resp.status === 401
              ? "Session expired (401). Sign in again to browse Data Vault."
              : "Failed to load Data Vault assets (" + resp.status + ").";
            feedbackEl.classList.add("cva-text-danger");
          }
          return;
        }
        if (feedbackEl) feedbackEl.classList.remove("cva-text-danger");
        state = await resp.json();
        currentCat = state.category;
        currentTier = state.tier || "all";
        currentPage = state.page;
        document.querySelectorAll("[data-vault-cat]").forEach((b) => {
          b.setAttribute("aria-pressed", String((b.getAttribute("data-vault-cat") || "") === currentCat));
        });
        renderVault(state);
      } catch (err) {
        if (err && err.name === "AbortError") return;
        if (feedbackEl) {
          feedbackEl.textContent = "Network error loading Data Vault assets.";
          feedbackEl.classList.add("cva-text-danger");
        }
      }
    }

    document.querySelectorAll("[data-vault-cat]").forEach((btn) => {
      btn.addEventListener("click", function () {
        const nextCat = btn.getAttribute("data-vault-cat") || "raw_videos";
        currentTier = "all";
        loadVault(nextCat, 1, currentQuery, "all");
      });
    });

    if (tierBar) {
      tierBar.querySelectorAll("[data-vault-tier]").forEach((btn) => {
        btn.addEventListener("click", function () {
          currentTier = btn.getAttribute("data-vault-tier") || "all";
          loadVault(currentCat, 1, currentQuery, currentTier);
        });
      });
    }

    if (prevBtn) {
      prevBtn.addEventListener("click", function () {
        if (currentPage > 1) loadVault(currentCat, currentPage - 1, currentQuery, currentTier);
      });
    }
    if (nextBtn) {
      nextBtn.addEventListener("click", function () {
        if (currentPage < (state.total_pages || 1)) loadVault(currentCat, currentPage + 1, currentQuery, currentTier);
      });
    }

    let qTimer = null;
    if (searchInput) {
      searchInput.addEventListener("input", function () {
        clearTimeout(qTimer);
        qTimer = setTimeout(function () {
          currentQuery = searchInput.value.trim();
          loadVault(currentCat, 1, currentQuery, currentTier);
        }, 200);
      });
    }

    if (uploadInput) {
      uploadInput.addEventListener("change", async function () {
        const f = uploadInput.files && uploadInput.files[0];
        if (!f) return;
        setMsg("Uploading " + f.name + "...", false);
        const fd = new FormData();
        fd.append("video", f);
        const resp = await fetch("/api/media/upload", {
          method: "POST",
          headers: { "X-CSRF-Token": getCsrfToken() },
          body: fd,
        });
        const data = await resp.json().catch(() => ({}));
        uploadInput.value = "";
        if (!resp.ok) {
          setMsg(data.error || "Upload failed", true);
          return;
        }
        setMsg("Uploaded: " + data.name + " (" + data.width + "×" + data.height + ")", false);
        await loadVault("raw_videos", 1, currentQuery, "all");
      });
    }

    renderVault(state);
  });
})();
