"""reduce dashboard authorization to the Admin role

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-10

Existing Operator and Viewer accounts are disabled and reassigned to Admin before
their role rows are removed. They must be explicitly re-enabled by an Admin.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    is_sqlite = op.get_context().dialect.name == "sqlite"
    if is_sqlite:
        op.execute("PRAGMA foreign_keys=OFF")
    bind = op.get_bind()
    admin_id = bind.execute(
        sa.text("SELECT role_id FROM roles WHERE role_name = 'Admin'")
    ).scalar_one_or_none()
    if admin_id is None:
        raise RuntimeError("Cannot apply Admin-only roles migration: Admin role is missing.")

    bind.execute(
        sa.text(
            "UPDATE users SET is_active = :inactive, role_id = :admin_id "
            "WHERE role_id IN (SELECT role_id FROM roles WHERE role_name <> 'Admin')"
        ),
        {"inactive": False, "admin_id": admin_id},
    )
    bind.execute(sa.text("DELETE FROM roles WHERE role_name <> 'Admin'"))

    with op.batch_alter_table("roles") as batch_op:
        batch_op.drop_constraint("ck_roles_role_name", type_="check")
        batch_op.create_check_constraint("ck_roles_role_name", "role_name = 'Admin'")
    if is_sqlite:
        op.execute("PRAGMA foreign_keys=ON")


def downgrade() -> None:
    # Historical roles can be restored, but prior account role assignments cannot;
    # affected accounts remain inactive and assigned to Admin for safe rollback.
    is_sqlite = op.get_context().dialect.name == "sqlite"
    if is_sqlite:
        op.execute("PRAGMA foreign_keys=OFF")
    with op.batch_alter_table("roles") as batch_op:
        batch_op.drop_constraint("ck_roles_role_name", type_="check")
        batch_op.create_check_constraint(
            "ck_roles_role_name", "role_name IN ('Admin', 'Operator', 'Viewer')"
        )
    bind = op.get_bind()
    bind.execute(
        sa.text(
            "INSERT INTO roles (role_name, description) "
            "VALUES ('Operator', 'Legacy role restored by migration downgrade')"
        )
    )
    bind.execute(
        sa.text(
            "INSERT INTO roles (role_name, description) "
            "VALUES ('Viewer', 'Legacy role restored by migration downgrade')"
        )
    )
    if is_sqlite:
        op.execute("PRAGMA foreign_keys=ON")
