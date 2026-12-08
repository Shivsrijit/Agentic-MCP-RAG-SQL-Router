# Architecture & Implementation Decisions

This document records deviations from `AGENT_BUILD_SPEC.md`, API adaptations for installed library versions, and choices made where the spec left ambiguity.

## Phase 0: Scaffold
- **Package management**: `uv` was not pre-installed on the host environment, so `pip` with `pyproject.toml` and a local `.venv` is used (explicitly permitted by Section 2 of the spec).
- **Spec preservation**: `README.md` initially contained the build spec; it was copied to `AGENT_BUILD_SPEC.md` so the human-facing `README.md` can replace it in Phase 13 without losing the spec.
- **Default `EMBED_DIM` in `FAKE_MODELS=1` mode**: When `FAKE_MODELS=1` and `EMBED_DIM` is unset or empty, `Settings` defaults `embed_dim` to `768`. When `FAKE_MODELS=0`, `EMBED_DIM`, `GEMINI_API_KEY`, `GEMINI_CHAT_MODEL`, `GEMINI_EMBED_MODEL`, and `APP_API_KEY` are strictly required at startup.
