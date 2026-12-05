"""Domain 0 RBAC repository: roles, users, login lookups, and lockout resets (`[REQ-011-02]`)."""

from __future__ import annotations

from sqlalchemy import func, select

from video_analytics.storage.models import Role, User
from video_analytics.storage.repositories.base import BaseRepository


class RbacRepository(BaseRepository):
    """Data-access methods for `roles` and `users`."""

    def get_role_by_name(self, role_name: str) -> Role | None:
        """Fetch an RBAC `Role` by exact `role_name`."""
        return self.session.scalar(select(Role).where(Role.role_name == role_name))

    def list_roles(self) -> list[Role]:
        """List all RBAC roles ordered by `role_id`."""
        return list(
            self.session.scalars(select(Role).order_by(Role.role_id.asc())).all()
        )

    def get_active_user_by_id(self, user_id: int) -> User | None:
        """Fetch a non-deleted `User` by primary key."""
        user = self.session.get(User, int(user_id))
        if user is None or user.deleted_at is not None:
            return None
        return user

    def get_active_user_by_username(self, username: str) -> User | None:
        """Fetch a non-deleted `User` by case-insensitive `username`."""
        return self.session.scalar(
            select(User).where(
                func.lower(User.username) == username.strip().lower(),
                User.not_deleted(),
            )
        )

    def get_active_user_with_role_by_username(
        self, username: str
    ) -> tuple[User, str] | None:
        """Fetch an active, non-deleted `(User, role_name)` pair for login authentication."""
        stmt = (
            select(User, Role.role_name)
            .join(Role, User.role_id == Role.role_id)
            .where(
                func.lower(User.username) == username.strip().lower(),
                User.not_deleted(),
                User.is_active.is_(True),
            )
        )
        row = self.session.execute(stmt).first()
        if row is None:
            return None
        return row[0], str(row[1])

    def get_active_user_with_role_by_id(self, user_id: int) -> tuple[User, str] | None:
        """Fetch an active, non-deleted `(User, role_name)` pair for session hydration."""
        stmt = (
            select(User, Role.role_name)
            .join(Role, User.role_id == Role.role_id)
            .where(
                User.user_id == int(user_id),
                User.not_deleted(),
                User.is_active.is_(True),
            )
        )
        row = self.session.execute(stmt).first()
        if row is None:
            return None
        return row[0], str(row[1])

    def list_active_users(self) -> list[User]:
        """List all non-deleted `User` accounts ordered by `user_id`."""
        return list(
            self.session.scalars(
                select(User).where(User.not_deleted()).order_by(User.user_id.asc())
            ).all()
        )

    def upsert_user(
        self,
        *,
        username: str,
        email: str,
        password_hash: str,
        role_name: str,
    ) -> User:
        """Create or update a non-deleted `User` bound to `role_name`."""
        role = self.get_role_by_name(role_name)
        if role is None:
            raise ValueError(
                f"Role {role_name!r} not found. Seed roles via `cva seed` or `flask seed` first."
            )
        existing = self.get_active_user_by_username(username)
        if existing is None:
            user = User(
                role_id=role.role_id,
                username=username,
                email=email,
                password_hash=password_hash,
                is_active=True,
            )
            self.session.add(user)
        else:
            existing.role_id = role.role_id
            existing.email = email
            existing.password_hash = password_hash
            existing.is_active = True
            user = existing
        self.session.flush()
        return user

    def reset_user_lockout(self, user_id: int) -> User:
        """Reset `failed_login_attempts` and `locked_until` on a non-deleted `User`."""
        user = self.get_active_user_by_id(user_id)
        if user is None:
            raise ValueError(f"user_id={user_id} not found")
        user.failed_login_attempts = 0
        user.locked_until = None
        self.session.flush()
        return user
