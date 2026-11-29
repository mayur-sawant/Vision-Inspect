# VisionInspect API - production image (CPU inference with ONNX Runtime).
# Build from the repository root:
#   docker build -f backend/Dockerfile -t visioninspect-api .
# No torch, no training code, no dataset and no model binaries are included;
# models are mounted (local) or downloaded from the Hugging Face Hub at startup.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY backend/requirements.txt backend/requirements.txt
RUN pip install -r backend/requirements.txt

COPY backend/__init__.py backend/__init__.py
COPY backend/app backend/app

# Unprivileged runtime user; the only writable location is the artifact cache.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /tmp/visioninspect-artifacts \
    && chown -R appuser:appuser /tmp/visioninspect-artifacts
USER appuser

ENV APP_ENV=production \
    PORT=8080 \
    MODEL_LOCAL_PATH=/tmp/visioninspect-artifacts \
    MODEL_DEVICE=cpu \
    HF_HUB_DISABLE_TELEMETRY=1

EXPOSE 8080

# Used by Docker / docker-compose. Cloud Run uses its own startup probe on $PORT.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT','8080'), timeout=4)" || exit 1

# Shell form so $PORT (injected by Cloud Run) is expanded; exec for clean signal handling.
CMD exec uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT} --workers 1 --proxy-headers --forwarded-allow-ips="*"
