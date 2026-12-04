# Security Policy (`SECURITY.md`)

## Supported Versions

| Version | Branch | Supported |
| :--- | :--- | :---: |
| `0.1.x` | `master` | Yes |

## Enforced Security Controls

1. **Authentication, RBAC & Brute-Force Lockout (`dashboard/auth.py`):**
   - Salted `scrypt` password hashing via Werkzeug (`ensure_user`).
   - Three-role RBAC (`Admin`, `Operator`, `Viewer`) enforced server-side via `@login_required` and `@roles_required(...)`.
   - Per-IP LRU-bounded rate limiting (`BoundedAuthThrottle`) + persistent per-user lockout (`HTTP 429` + `Retry-After`) after 5 failed attempts.
2. **Session, CSRF & HTTP Headers (`dashboard/config.py`, `dashboard/extensions.py`):**
   - Isolated `cva_session` cookie (`HttpOnly=True`, `SameSite=Lax`, `8h` lifetime, `Secure=True` in `ProductionConfig`).
   - Constant-time `hmac.compare_digest` CSRF verification on all state-mutating endpoints.
   - Strict `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, and production `Strict-Transport-Security`.
   - `wsgi.py` defaults `CVA_ENV=production` on port `5050` and fails closed if `FLASK_SECRET_KEY` is missing or `CHANGE_ME*`.
3. **Secret Management & File Permissions (`common/security.py`, `common/env_setup.py`):**
   - Salted `PBKDF2-HMAC-SHA256` (`600,000` iterations) + `AES-256-GCM` `ENC(v1$...)` secret encryption keyed by `APP_MASTER_KEY`.
   - `cva configure-env` writes `.env` with `0600` (`rw-------`) POSIX permissions; `DATABASE_URL` is passed to training subprocesses strictly via environment variables (never CLI `argv`).
   - Database constraint `ck_cameras_rtsp_url_no_credentials` rejects `user:pass@` in `cameras.rtsp_url`.
4. **Input, Path & SSRF Defenses:**
   - Repo-relative path confinement (`common/paths.py`, `ServiceContext.resolve_repo_rel_path`, `DataVaultService`) blocks path traversal and symlink escapes.
   - DNS-resolved SSRF allowlists (`CAMERA_ALLOWED_HOSTS`, `CAMERA_ALLOWED_CIDRS`) protect live stream capture.
   - All client-side DOM interpolations escape `&`, `<`, `>`, `"`, and `'` (`&#39;`), and CSV exports neutralize spreadsheet formula prefixes (`=`, `+`, `-`, `@`).

## Reporting a Vulnerability

Do **not** open public GitHub issues containing exploit details or live campus network addresses. Report security findings privately to **May D** (`maydmoeko@gmail.com`) with reproduction steps using synthetic inputs only.
