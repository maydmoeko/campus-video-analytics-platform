"""Salted authenticated secret encryption (`ENC(v1$...)`) & standalone `main()` CLI.

Inspired by Enterprise Java Jasypt (`ENC(...)`), this module encrypts sensitive
configuration values (such as the PostgreSQL password in `.env`) using:
  * 16-byte cryptographically random salt (`os.urandom(16)`) per encryption
  * `PBKDF2-HMAC-SHA256` (`600,000` iterations) key derivation from `APP_MASTER_KEY`
  * `AES-256-GCM` authenticated encryption (`12`-byte random nonce + `16`-byte GCM tag)

Run standalone from the repository root (like a Java `main` class):
    .venv\\Scripts\\python.exe -m video_analytics.common.security
    .venv\\Scripts\\python.exe scripts/encrypt_secret.py
    .venv\\Scripts\\python.exe scripts/encrypt_secret.py --verify "ENC(v1$...)"
"""

from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import os
import sys
from pathlib import Path
from video_analytics.common.paths import get_repo_root, read_dotenv_values

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ENC_PREFIX = "ENC(v1$"
ENC_SUFFIX = ")"
MASTER_KEY_ENV_VAR = "APP_MASTER_KEY"

_SALT_LEN = 16
_NONCE_LEN = 12
_KEY_LEN = 32
_GCM_TAG_LEN = 16
_PBKDF2_ITERATIONS = 600_000
_AAD = b"v1"
_MIN_MASTER_KEY_LEN = 8


class SecretDecryptionError(ValueError):
    """Raised when an `ENC(...)` secret cannot be decrypted or verified."""


def is_encrypted_secret(value: str | None) -> bool:
    """Return True if `value` is wrapped in `ENC(...)`."""
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    return stripped.startswith("ENC(") and stripped.endswith(ENC_SUFFIX)


def _derive_aes256_key(master_key: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac(
        "sha256",
        master_key.encode("utf-8"),
        salt,
        _PBKDF2_ITERATIONS,
        dklen=_KEY_LEN,
    )


def encrypt_secret(plaintext: str, master_key: str) -> str:
    """Encrypt `plaintext` with a fresh random salt + nonce into URL-safe `ENC(v1$...)`."""
    if not plaintext:
        raise ValueError("Plaintext secret to encrypt must not be empty.")
    if not master_key or len(master_key.strip()) < _MIN_MASTER_KEY_LEN:
        raise ValueError(
            f"Master key must be at least {_MIN_MASTER_KEY_LEN} characters long."
        )

    salt = os.urandom(_SALT_LEN)
    nonce = os.urandom(_NONCE_LEN)
    key = _derive_aes256_key(master_key.strip(), salt)
    ciphertext_and_tag = AESGCM(key).encrypt(nonce, plaintext.encode("utf-8"), _AAD)

    payload = salt + nonce + ciphertext_and_tag
    encoded = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    return f"{ENC_PREFIX}{encoded}{ENC_SUFFIX}"


def decrypt_secret(
    token: str,
    master_key: str | None = None,
    *,
    env_file: str | Path | None = None,
) -> str:
    """Decrypt and authenticate an `ENC(v1$...)` token using `master_key` or `APP_MASTER_KEY`."""
    if not isinstance(token, str):
        raise SecretDecryptionError("Encrypted token must be a string.")

    cleaned = token.strip()
    if not (cleaned.startswith(ENC_PREFIX) and cleaned.endswith(ENC_SUFFIX)):
        raise SecretDecryptionError(
            "Unsupported or malformed ENC(...) token; expected format 'ENC(v1$<payload>)'."
        )

    if master_key is not None:
        effective_key = master_key.strip()
    else:
        target_env = Path(env_file) if env_file is not None else (_repo_root() / ".env")
        effective_key = (
            os.environ.get(MASTER_KEY_ENV_VAR, "").strip()
            or str(read_dotenv_values(target_env).get(MASTER_KEY_ENV_VAR) or "").strip()
        )
    if not effective_key:
        raise SecretDecryptionError(
            f"Missing {MASTER_KEY_ENV_VAR} environment variable required to decrypt ENC(...) secret."
        )

    b64_body = cleaned[len(ENC_PREFIX) : -len(ENC_SUFFIX)]
    if not b64_body:
        raise SecretDecryptionError("Encrypted ENC(v1$...) payload is empty.")

    padding = "=" * ((-len(b64_body)) % 4)
    try:
        raw = base64.urlsafe_b64decode(b64_body + padding)
    except Exception as exc:
        raise SecretDecryptionError("Invalid Base64 encoding inside ENC(v1$...) token.") from exc

    # Reject non-canonical trailing bits in unpadded Base64
    canonical_b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    if canonical_b64 != b64_body:
        raise SecretDecryptionError("Corrupted Base64 payload inside ENC(v1$...) token.")

    if len(raw) <= _SALT_LEN + _NONCE_LEN + _GCM_TAG_LEN:
        raise SecretDecryptionError("Truncated ciphertext inside ENC(v1$...) token.")

    salt = raw[:_SALT_LEN]
    nonce = raw[_SALT_LEN : _SALT_LEN + _NONCE_LEN]
    ciphertext_and_tag = raw[_SALT_LEN + _NONCE_LEN :]

    key = _derive_aes256_key(effective_key, salt)
    try:
        plaintext_bytes = AESGCM(key).decrypt(nonce, ciphertext_and_tag, _AAD)
        return plaintext_bytes.decode("utf-8")
    except (InvalidTag, UnicodeDecodeError) as exc:
        raise SecretDecryptionError(
            f"Failed to decrypt ENC(...) secret: wrong {MASTER_KEY_ENV_VAR} or tampered ciphertext."
        ) from exc


def decrypt_if_encrypted(
    value: str,
    master_key: str | None = None,
    *,
    env_file: str | Path | None = None,
) -> str:
    """Return decrypted plaintext if `value` is `ENC(...)`, otherwise return `value` as-is."""
    if is_encrypted_secret(value):
        return decrypt_secret(value, master_key=master_key, env_file=env_file)
    return value


def _repo_root():
    return get_repo_root()


def _resolve_or_prompt_master_key(*, confirm: bool) -> str:
    env_key = (
        os.environ.get(MASTER_KEY_ENV_VAR, "").strip()
        or str(read_dotenv_values(_repo_root() / ".env").get(MASTER_KEY_ENV_VAR) or "").strip()
    )
    if env_key:
        if len(env_key) < _MIN_MASTER_KEY_LEN:
            raise ValueError(
                f"{MASTER_KEY_ENV_VAR} must be at least {_MIN_MASTER_KEY_LEN} characters long."
            )
        return env_key

    entered = getpass.getpass(
        f"Enter {MASTER_KEY_ENV_VAR} (min {_MIN_MASTER_KEY_LEN} chars, typing hidden): "
    ).strip()
    if len(entered) < _MIN_MASTER_KEY_LEN:
        raise ValueError(
            f"{MASTER_KEY_ENV_VAR} must be at least {_MIN_MASTER_KEY_LEN} characters long."
        )
    if confirm:
        repeated = getpass.getpass(f"Confirm {MASTER_KEY_ENV_VAR} (typing hidden): ").strip()
        if entered != repeated:
            raise ValueError(f"{MASTER_KEY_ENV_VAR} confirmation did not match.")
    return entered


def main(argv: list[str] | None = None) -> int:
    """Standalone CLI entry point (runs like a Java `public static void main` program)."""
    parser = argparse.ArgumentParser(
        prog="encrypt_secret",
        description=(
            "Encrypt a database/application password with random 16-byte salt + "
            "PBKDF2-HMAC-SHA256 + AES-256-GCM into an ENC(v1$...) token for .env."
        ),
    )
    parser.add_argument(
        "--verify",
        metavar="ENC_TOKEN",
        default=None,
        help="Verify that an existing ENC(v1$...) token decrypts cleanly without printing the secret.",
    )
    args = parser.parse_args(argv)

    try:
        if args.verify is not None:
            master_key = _resolve_or_prompt_master_key(confirm=False)
            decrypted = decrypt_secret(args.verify, master_key=master_key)
            print(
                f"Verified: ENC(...) token decrypted successfully (secret length={len(decrypted)} chars)."
            )
            return 0

        master_key = _resolve_or_prompt_master_key(confirm=True)
        secret_1 = getpass.getpass("Enter password to encrypt (typing hidden): ")
        secret_2 = getpass.getpass("Confirm password to encrypt (typing hidden): ")
        if not secret_1:
            print("Error: Password to encrypt must not be empty.", file=sys.stderr)
            return 1
        if secret_1 != secret_2:
            print("Error: Password confirmation did not match.", file=sys.stderr)
            return 1

        token = encrypt_secret(secret_1, master_key)
        print("\nEncrypted token (paste into .env):")
        print(token)
        print("\nExample DATABASE_URL entry in .env:")
        print(f"DATABASE_URL=postgresql+psycopg2://postgres:{token}@127.0.0.1:5445/campus_monitoring_system")
        return 0
    except (ValueError, SecretDecryptionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ENC_PREFIX",
    "ENC_SUFFIX",
    "MASTER_KEY_ENV_VAR",
    "SecretDecryptionError",
    "decrypt_if_encrypted",
    "decrypt_secret",
    "encrypt_secret",
    "is_encrypted_secret",
    "main",
]

