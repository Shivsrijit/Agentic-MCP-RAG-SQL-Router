# Architecture & Implementation Decisions

This document records deviations from `AGENT_BUILD_SPEC.md`, API adaptations for installed library versions, and choices made where the spec left ambiguity.

## Phase 0: Scaffold
- **Package management**: `uv` was not pre-installed on the host environment, so `pip` with `pyproject.toml` and a local `.venv` is used (explicitly permitted by Section 2 of the spec).
- **Spec preservation**: `README.md` initially contained the build spec; it was copied to `AGENT_BUILD_SPEC.md` so the human-facing `README.md` can replace it in Phase 13 without losing the spec.
- **Default `EMBED_DIM` in `FAKE_MODELS=1` mode**: When `FAKE_MODELS=1` and `EMBED_DIM` is unset or empty, `Settings` defaults `embed_dim` to `768`. When `FAKE_MODELS=0`, `EMBED_DIM`, `GEMINI_API_KEY`, `GEMINI_CHAT_MODEL`, `GEMINI_EMBED_MODEL`, and `APP_API_KEY` are strictly required at startup.

## Phase 1: Database and seed data
- **Idempotent role creation**: `db/init.sql` wraps `CREATE ROLE readonly_agent` in a `DO $$ ... $$` existence check and uses `CREATE TABLE IF NOT EXISTS` so re-running against an existing DB is safe, while still granting read-only permissions and setting `default_transaction_read_only = on` and `statement_timeout = '5s'`.
- **Seed testability**: `db/seed.py` separates pure `generate_seed_data()` from `seed_database()` so data distribution invariants (Section 6.2) are verified offline via `tests/test_seed_data.py`. Docker / PostgreSQL is not installed on the build host, so live `docker compose up` and DB permission checks are deferred to an environment with Docker.

