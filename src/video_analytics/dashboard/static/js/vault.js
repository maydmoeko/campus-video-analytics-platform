/* Icon-First Project Data & Model Vault Controller (SPEC-004) */
(function () {
  "use strict";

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
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  document.addEventListener("DOMContentLoaded", function () {
    const grid = document.getElementById("vaultGrid");
    const initEl = document.getElementById("vaultInitialData");
    if (!grid || !initEl) return;

    let state = JSON.parse(initEl.textContent || "{}");
    let currentCat = state.category || "raw_videos";
    let currentPage = state.page || 1;
    let currentQuery = "";

    const feedbackEl = document.getElementById("vaultFeedback");
    const pageReadout = document.getElementById("vaultPageReadout");
    const totalBadge = document.getElementById("vaultTotalBadge");
    const prevBtn = document.getElementById("vaultPrevBtn");
    const nextBtn = document.getElementById("vaultNextBtn");
    const searchInput = document.getElementById("vaultSearchInput");
    const uploadInput = document.getElementById("vaultUploadInput");

    function setMsg(msg, isErr) {
      if (!feedbackEl) return;
      feedbackEl.textContent = msg || "";
      feedbackEl.style.color = isErr ? "#dc2626" : "";
    }

    function openPreview(title, kind, mediaUrl) {
      const modalEl = document.getElementById("vaultPreviewModal");
      const titleEl = document.getElementById("vaultModalTitle");
      const bodyEl = document.getElementById("vaultModalBody");
      if (!modalEl || !bodyEl || typeof window.bootstrap === "undefined") return;
      if (titleEl) titleEl.textContent = title;
      if (kind === "video") {
        bodyEl.innerHTML =
          '<video src="' +
          escHtml(mediaUrl) +
          '" controls autoplay style="width:100%;max-height:65vh;border-radius:10px;background:#0f172a;"></video>';
      } else {
        bodyEl.innerHTML =
          '<img src="' +
          escHtml(mediaUrl) +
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

    function renderVault(data) {
      const summary = data.summary || {};
      Object.keys(summary).forEach((k) => {
        const badge = document.querySelector('[data-vault-count="' + k + '"]');
        if (badge) badge.textContent = String(summary[k]);
      });

      document.querySelectorAll("[data-vault-cat]").forEach((btn) => {
        btn.classList.toggle("active", btn.getAttribute("data-vault-cat") === data.category);
      });

      const items = data.items || [];
      if (totalBadge) totalBadge.textContent = data.total + " items";
      if (pageReadout) pageReadout.textContent = data.page + " / " + data.total_pages;
      if (prevBtn) prevBtn.disabled = data.page <= 1;
      if (nextBtn) nextBtn.disabled = data.page >= data.total_pages;

      if (!items.length) {
        grid.innerHTML =
          '<div class="cva-card p-4 text-center cva-muted small" style="grid-column: 1 / -1;">Empty</div>';
        return;
      }

      grid.innerHTML = items
        .map((it) => {
          const name = escHtml(it.name);
          const rpath = escHtml(it.repo_path);
          if (it.kind === "video") {
            const tag = it.source_group === "upload" ? "Upload" : "CCTV";
            const tagCls = it.source_group === "upload" ? "cva-icon-mint" : "cva-icon-sky";
            return (
              '<div class="cva-thumb-card">' +
              '<div class="cva-thumb-media cva-thumb-video" data-preview-kind="video" data-preview-url="' +
              escHtml(it.media_url) +
              '" data-preview-title="' +
              name +
              '" title="Preview video">' +
              '<span class="cva-play-circle">▶</span>' +
              "</div>" +
              '<div class="p-2">' +
              '<div class="d-flex justify-content-between align-items-center gap-1 mb-1">' +
              '<span class="small fw-semibold text-truncate" title="' +
              rpath +
              '">' +
              name +
              "</span>" +
              '<span class="cva-soft-badge ' +
              tagCls +
              '">' +
              tag +
              "</span>" +
              "</div>" +
              '<div class="d-flex justify-content-between align-items-center">' +
              '<span class="cva-muted" style="font-size:0.72rem;">' +
              fmtSize(it.size_bytes) +
              "</span>" +
              '<div class="d-flex gap-1">' +
              '<a class="cva-icon-action" href="/annotate?clip=' +
              encodeURIComponent(it.repo_path) +
              '" title="Annotate">✏</a>' +
              '<a class="cva-icon-action" href="/?clip=' +
              encodeURIComponent(it.repo_path) +
              '" title="Live Stream">▶</a>' +
              "</div>" +
              "</div>" +
              "</div>" +
              "</div>"
            );
          }

          if (it.kind === "image") {
            const boxesBadge =
              it.box_count !== undefined
                ? it.is_hard_negative
                  ? '<span class="cva-soft-badge cva-icon-lavender" title="Hard-negative">∅</span>'
                  : '<span class="cva-soft-badge cva-icon-mint" title="Bounding boxes">⊞ ' +
                    it.box_count +
                    "</span>"
                : '<span class="cva-soft-badge cva-icon-sky">' +
                  escHtml(it.dataset_tier || "img") +
                  "</span>";
            return (
              '<div class="cva-thumb-card">' +
              '<img class="cva-thumb-media" loading="lazy" src="' +
              escHtml(it.media_url) +
              '" alt="' +
              name +
              '" data-preview-kind="image" data-preview-url="' +
              escHtml(it.media_url) +
              '" data-preview-title="' +
              name +
              '">' +
              '<div class="p-2 d-flex justify-content-between align-items-center gap-1">' +
              '<span class="small text-truncate" title="' +
              rpath +
              '">' +
              name +
              "</span>" +
              boxesBadge +
              "</div>" +
              "</div>"
            );
          }

          // Pretrained / Trained / Artifact Card
          const badge = it.gate_certified
            ? '<span class="cva-soft-badge cva-icon-mint">Gate ✓</span>'
            : it.cached_locally
            ? '<span class="cva-soft-badge cva-icon-sky">Cached</span>'
            : '<span class="cva-soft-badge cva-icon-lavender">FP32</span>';
          const targetHref = it.kind === "pretrained_weight" ? "/annotate" : "/training";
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
            '<a class="cva-icon-action" href="' +
            targetHref +
            '" title="Open" aria-label="Open asset tool">Open</a>' +
            "</div>" +
            "</div>"
          );
        })
        .join("");

      grid.querySelectorAll("[data-preview-url]").forEach((el) => {
        el.addEventListener("click", function () {
          openPreview(
            el.getAttribute("data-preview-title") || "",
            el.getAttribute("data-preview-kind") || "image",
            el.getAttribute("data-preview-url") || ""
          );
        });
      });
    }

    async function loadVault(cat, page, q) {
      const url =
        "/api/vault/assets?category=" +
        encodeURIComponent(cat) +
        "&page=" +
        page +
        "&per_page=24&q=" +
        encodeURIComponent(q || "");
      const resp = await fetch(url, { headers: { Accept: "application/json" } });
      if (!resp.ok) return;
      state = await resp.json();
      currentCat = state.category;
      currentPage = state.page;
      renderVault(state);
    }

    document.querySelectorAll("[data-vault-cat]").forEach((btn) => {
      btn.addEventListener("click", function () {
        loadVault(btn.getAttribute("data-vault-cat") || "raw_videos", 1, currentQuery);
      });
    });

    if (prevBtn) {
      prevBtn.addEventListener("click", function () {
        if (currentPage > 1) loadVault(currentCat, currentPage - 1, currentQuery);
      });
    }
    if (nextBtn) {
      nextBtn.addEventListener("click", function () {
        if (currentPage < (state.total_pages || 1)) loadVault(currentCat, currentPage + 1, currentQuery);
      });
    }

    let qTimer = null;
    if (searchInput) {
      searchInput.addEventListener("input", function () {
        clearTimeout(qTimer);
        qTimer = setTimeout(function () {
          currentQuery = searchInput.value.trim();
          loadVault(currentCat, 1, currentQuery);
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
        await loadVault("raw_videos", 1, currentQuery);
      });
    }

    renderVault(state);
  });
})();

