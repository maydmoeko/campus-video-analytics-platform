"""Portable SQLAlchemy 2.0 base class, UTCDateTime type, mixins, and view SQL (`[REQ-011-01]`)."""

from __future__ import annotations

from datetime import datetime, timezone
import re

from sqlalchemy import BigInteger, DateTime, Integer, String, TypeDecorator, func
from sqlalchemy.dialects.postgresql import INET, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import JSON

JSONType = JSON().with_variant(JSONB(), "postgresql")
InetType = String(45).with_variant(INET(), "postgresql")
# SQLite only auto-increments a column declared exactly INTEGER PRIMARY KEY.
BigIntPK = BigInteger().with_variant(Integer(), "sqlite")

COUNT_VALIDATIONS_VIEW_SQL = """
CREATE VIEW v_count_validations AS
SELECT
    validation_id,
    run_id,
    class_id,
    direction,
    manual_ground_truth_count,
    system_output_count,
    created_at,
    CASE
        WHEN manual_ground_truth_count <= 0 THEN NULL
        WHEN (1.0 - ABS(manual_ground_truth_count - system_output_count) * 1.0
                    / manual_ground_truth_count) * 100.0 < 0.0 THEN 0.0
        ELSE (1.0 - ABS(manual_ground_truth_count - system_output_count) * 1.0
                    / manual_ground_truth_count) * 100.0
    END AS accuracy_pct
FROM count_validations
""".strip()

_URL_CREDENTIALS = re.compile(r"^\w+://[^/@]*@")


class UTCDateTime(TypeDecorator):
    """TIMESTAMPTZ that always reads/writes timezone-aware UTC datetimes."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("naive datetime not allowed; use timezone-aware UTC")
        return value.astimezone(timezone.utc)

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        if value.tzinfo is None:  # SQLite returns naive values
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class CreatedMixin:
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, server_default=func.now(), nullable=False
    )


class TimestampMixin(CreatedMixin):
    modified_at: Mapped[datetime] = mapped_column(
        UTCDateTime,
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class SoftDeleteMixin:
    deleted_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)

    @property
    def is_deleted(self) -> bool:
        return self.deleted_at is not None

    def soft_delete(self) -> None:
        self.deleted_at = utcnow()

    def restore(self) -> None:
        self.deleted_at = None

    @classmethod
    def not_deleted(cls):
        """Filter clause: select(Camera).where(Camera.not_deleted())."""
        return cls.deleted_at.is_(None)


def _is_relative_path(value: str) -> bool:
    return not value.startswith("/") and ":" not in value


def _require_relative_or_none(value: str | None, field_name: str) -> str | None:
    if value is not None and not _is_relative_path(value):
        raise ValueError(f"{field_name} must be a relative path, got {value!r}")
    return value


__all__ = [
    "Base",
    "BigIntPK",
    "COUNT_VALIDATIONS_VIEW_SQL",
    "CreatedMixin",
    "InetType",
    "JSONType",
    "SoftDeleteMixin",
    "TimestampMixin",
    "UTCDateTime",
    "_URL_CREDENTIALS",
    "_is_relative_path",
    "_require_relative_or_none",
    "utcnow",
]
