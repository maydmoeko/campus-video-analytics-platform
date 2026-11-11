"""[REQ-CVA-11] Unit & security tests for salted AES-256-GCM secret encryption (`ENC(v1$...)`),
standalone `main()` CLI runner, and transparent `DATABASE_URL` decryption in `storage/session.py`.
"""

from __future__ import annotations

import pytest
from sqlalchemy.engine import make_url

from video_analytics.common.security import (
    ENC_PREFIX,
    SecretDecryptionError,
    decrypt_if_encrypted,
    decrypt_secret,
    encrypt_secret,
    is_encrypted_secret,
    main as encrypt_cli_main,
)
from video_analytics.storage.session import resolve_database_url

SYNTHETIC_MASTER_KEY = "unit-test-master-key-not-a-real-secret-2026"
URL_RESERVED_CHARS = set("@:/%#?=&+")


def test_req_cva_11_random_salt_produces_distinct_url_safe_tokens() -> None:
    """[REQ-CVA-11a] Same password encrypted twice yields distinct URL-safe ENC(v1$...) tokens."""
    raw_password = "P@ss:w0rd#2026/%!Complex?Value=1"

    token_1 = encrypt_secret(raw_password, SYNTHETIC_MASTER_KEY)
    token_2 = encrypt_secret(raw_password, SYNTHETIC_MASTER_KEY)

    assert token_1 != token_2
    assert token_1.startswith(ENC_PREFIX) and token_1.endswith(")")
    assert token_2.startswith(ENC_PREFIX) and token_2.endswith(")")
    assert is_encrypted_secret(token_1)
    assert not is_encrypted_secret(raw_password)

    # Payload inside ENC(v1$...) must not contain URL-breaking characters
    inner_1 = token_1[len(ENC_PREFIX) : -1]
    assert not (URL_RESERVED_CHARS & set(inner_1))

    assert decrypt_secret(token_1, SYNTHETIC_MASTER_KEY) == raw_password
    assert decrypt_secret(token_2, SYNTHETIC_MASTER_KEY) == raw_password
    assert decrypt_if_encrypted(raw_password, SYNTHETIC_MASTER_KEY) == raw_password


def test_req_cva_11_wrong_master_key_or_tampered_payload_rejected() -> None:
    """[REQ-CVA-11a] Wrong master key, malformed wrapper, or 1-char tamper raises SecretDecryptionError."""
    token = encrypt_secret("db-secret-value", SYNTHETIC_MASTER_KEY)

    with pytest.raises(SecretDecryptionError):
        decrypt_secret(token, "wrong-master-key")

    # Flip one character inside the base64 payload (GCM tag / ciphertext tamper)
    idx = len(token) - 4
    flipped_char = "A" if token[idx] != "A" else "B"
    tampered = token[:idx] + flipped_char + token[idx + 1 :]
    with pytest.raises(SecretDecryptionError):
        decrypt_secret(tampered, SYNTHETIC_MASTER_KEY)

    with pytest.raises(SecretDecryptionError):
        decrypt_secret("ENC(v99$invalidversion)", SYNTHETIC_MASTER_KEY)


def test_req_cva_11_resolve_database_url_decrypts_enc_password_in_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[REQ-CVA-11c] resolve_database_url decrypts ENC(...) password and URL-encodes special chars."""
    raw_pw = "MyP@ss:w0rd#99/db"
    enc_pw = encrypt_secret(raw_pw, SYNTHETIC_MASTER_KEY)
    enc_url = f"postgresql+psycopg2://postgres:{enc_pw}@localhost:5432/campus_analytics"

    # Missing APP_MASTER_KEY must fail explicitly rather than sending ENC(...) to PostgreSQL
    monkeypatch.delenv("APP_MASTER_KEY", raising=False)
    with pytest.raises(SecretDecryptionError, match="APP_MASTER_KEY"):
        resolve_database_url(enc_url)

    # With APP_MASTER_KEY set, decrypted password (including @, :, #, /) is safely embedded
    monkeypatch.setenv("APP_MASTER_KEY", SYNTHETIC_MASTER_KEY)
    resolved = resolve_database_url(enc_url)
    assert "ENC(" not in resolved

    parsed = make_url(resolved)
    assert parsed.get_backend_name() == "postgresql"
    assert parsed.username == "postgres"
    assert parsed.password == raw_pw
    assert parsed.host == "localhost"
    assert parsed.port == 5432
    assert parsed.database == "campus_analytics"


def test_req_cva_11_cli_main_encrypt_and_verify_modes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """[REQ-CVA-11b] Standalone main() encrypts via hidden prompt and verifies ENC(...) token."""
    monkeypatch.setenv("APP_MASTER_KEY", SYNTHETIC_MASTER_KEY)
    prompts = iter(["SuperSecret#DB2026", "SuperSecret#DB2026"])
    monkeypatch.setattr("getpass.getpass", lambda _prompt="": next(prompts))

    rc = encrypt_cli_main([])
    assert rc == 0
    out_lines = [line.strip() for line in capsys.readouterr().out.splitlines() if line.strip()]
    enc_tokens = [line for line in out_lines if line.startswith("ENC(v1$") and line.endswith(")")]
    assert len(enc_tokens) == 1
    token = enc_tokens[0]
    assert decrypt_secret(token, SYNTHETIC_MASTER_KEY) == "SuperSecret#DB2026"

    # Verify mode checks decryption without printing plaintext secret
    rc_verify = encrypt_cli_main(["--verify", token])
    assert rc_verify == 0
    verify_out = capsys.readouterr().out
    assert "SuperSecret#DB2026" not in verify_out
    assert "Verified" in verify_out

