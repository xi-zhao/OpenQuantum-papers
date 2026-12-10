# Multi-stage deterministic build: Web Optical Bench Studio + Headless Python RLVR Engine & MCP

FROM node:22-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS runtime
WORKDIR /build
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LIANGGUANG_DATA_DIR=/app/data

COPY pyproject.toml README.md LICENSE hatch_build.py ./
COPY data/benchmarks/ ./data/benchmarks/
COPY liangguang/ ./liangguang/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

RUN pip install --no-cache-dir . && mkdir -p /app/data/trajectories /app/data/exports /app/data/benchmarks

WORKDIR /app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"

CMD ["liangguang", "serve", "--host", "0.0.0.0", "--port", "8000"]
