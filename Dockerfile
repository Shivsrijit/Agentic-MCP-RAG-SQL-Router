# Shared Python base image for `backend`, `sql-mcp`, and `rag-mcp`.
# Each service overrides CMD in docker-compose.yml.

FROM python:3.12-slim AS builder

WORKDIR /build
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml ./
COPY backend ./backend
RUN pip install --no-cache-dir --prefix=/install .

FROM python:3.12-slim AS runtime

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/usr/local/bin:$PATH"

RUN useradd --create-home --shell /bin/bash appuser
COPY --from=builder /install /usr/local
COPY backend ./backend
COPY docs/sample_pdfs ./docs/sample_pdfs

RUN mkdir -p /app/data/docs && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000 8001 8002
CMD ["uvicorn", "backend.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
