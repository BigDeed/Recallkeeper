# Multi-stage air-gapped container build for Recallkeeper MCP.
# Set --build-arg PREBAKE_EMBEDDINGS=0 to skip baking the ONNX model
# (for example when using RECALLKEEPER_EMBEDDING_PROVIDER=http or disabled).

FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.6 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src

RUN uv sync --frozen --no-dev --no-editable

ARG PREBAKE_EMBEDDINGS=1
ENV FASTEMBED_CACHE_PATH=/opt/fastembed_cache

RUN mkdir -p /opt/fastembed_cache && \
    if [ "${PREBAKE_EMBEDDINGS}" = "1" ]; then \
      /app/.venv/bin/python -c "from fastembed import TextEmbedding; list(TextEmbedding(model_name='BAAI/bge-small-en-v1.5', cache_dir='/opt/fastembed_cache').embed(['warmup']))"; \
    fi && \
    chmod -R a+rX /opt/fastembed_cache

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:${PATH}" \
    RECALLKEEPER_DATA_DIR=/data \
    RECALLKEEPER_HOST=0.0.0.0 \
    RECALLKEEPER_PORT=47840 \
    FASTEMBED_CACHE_PATH=/opt/fastembed_cache \
    HF_HUB_OFFLINE=1

RUN groupadd --gid 10001 recallkeeper && \
    useradd --uid 10001 --gid 10001 --create-home --home-dir /home/recallkeeper --shell /usr/sbin/nologin recallkeeper && \
    mkdir -p /data && \
    chown 10001:10001 /data && \
    chmod 0700 /data

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /opt/fastembed_cache /opt/fastembed_cache

VOLUME ["/data"]
EXPOSE 47840
USER 10001:10001

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:47840/livez', timeout=4).status == 200 else 1)"]

ENTRYPOINT ["recallkeeper"]
CMD ["serve"]
