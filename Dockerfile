# syntax=docker/dockerfile:1
# DriveSentinel inference API (CPU-only).
#   docker build -t drive-sentinel .
#   docker run --rm -p 8080:8080 --cpus 2 drive-sentinel

# ---- builder: resolve wheels into an isolated virtualenv -------------------
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt /tmp/requirements.txt
# CPU-only torch wheel first (avoids pulling ~2 GB of CUDA libraries),
# then the rest of the runtime requirements (torch is already satisfied).
RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r /tmp/requirements.txt

# ---- runtime ---------------------------------------------------------------
FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="drive-sentinel" \
      org.opencontainers.image.description="Multimodal (video + telemetry) driving anomaly detection API" \
      org.opencontainers.image.source="https://github.com/NehaDas25/Senitel-Driving" \
      org.opencontainers.image.licenses="MIT"

# libglib2.0-0 is needed by opencv-python-headless for video decoding.
RUN apt-get update && \
    apt-get install -y --no-install-recommends libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

RUN groupadd --system --gid 10001 app && \
    useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app

COPY --from=builder /opt/venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    DRIVESENTINEL_NUM_THREADS=2 \
    DRIVESENTINEL_CKPT=/app/checkpoints/best.pt \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app
COPY --chown=app:app src ./src
COPY --chown=app:app configs ./configs
COPY --chown=app:app scripts ./scripts
COPY --chown=app:app checkpoints/best.pt ./checkpoints/best.pt

USER app

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "drive_sentinel.serving.app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
