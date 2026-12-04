FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
ARG PIP_TRUSTED_HOST=""
ARG INSTALL_SEMANTIC=0
WORKDIR /app
RUN python -m venv /opt/venv
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY benchmarks ./benchmarks
RUN if [ "$INSTALL_SEMANTIC" = "1" ]; then \
      PIP_TRUSTED_HOST="$PIP_TRUSTED_HOST" /opt/venv/bin/pip install '.[semantic]'; \
    else \
      PIP_TRUSTED_HOST="$PIP_TRUSTED_HOST" /opt/venv/bin/pip install .; \
    fi

FROM python:3.12-slim AS runtime

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app
RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home appuser \
    && mkdir -p /app/data \
    && chown -R 10001:10001 /app/data
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=10001:10001 /app/src /app/src
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=3)" || exit 1
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
