FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=18420 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --create-home --shell /usr/sbin/nologin appuser

COPY pyproject.toml ./
COPY uv.lock ./
COPY src ./src

RUN uv sync --frozen --no-dev --no-editable \
    && mkdir -p /tmp/ai-ingest-spool \
    && chown -R appuser:appgroup /app /tmp/ai-ingest-spool

USER appuser

EXPOSE 18420

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; p = os.getenv('PORT', '18420'); urllib.request.urlopen(f'http://127.0.0.1:{p}/health/live', timeout=3)"]

CMD ["python", "-m", "ai.serve"]
