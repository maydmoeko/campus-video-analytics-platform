# ADR 0006: Restrict Dashboard Accounts to Admin

- **Status:** Accepted
- **Date:** 2026-12-10

## Decision

The project has one dashboard role: `Admin`. Login-protected routes, user
provisioning, seeded roles, and UI role controls all enforce this policy.

Alembic migration `0006` deactivates existing non-Admin accounts, moves their
foreign keys to the Admin role, removes the old role rows, and narrows the role
constraint. The migration does not grant those accounts access: an Admin must
explicitly re-provision or re-enable each account.

## Consequences

- All authenticated dashboard routes are Admin-only, including routes formerly
  guarded only by login or accessible to Operator.
- `create-user` accepts only `--role Admin`; environment bootstrapping provisions
  only the Admin account.
- Migration `0002` remains unchanged so historical databases can still be
  upgraded. `0006` removes the old roles from the live schema.
- Downgrading `0006` restores the historical role definitions but cannot restore
  the original role assignments. Accounts affected by the migration stay
  inactive and assigned to Admin.
