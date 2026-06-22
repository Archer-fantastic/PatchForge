# Light-MLLMAD service image (CPU). For GPU, use the nvidia/cuda base + torch cuXX wheel.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=0

WORKDIR /app

# System deps for opencv-headless + pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first (better layer caching)
COPY requirements.txt pyproject.toml ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy source
COPY light_mllmad ./light_mllmad
COPY configs ./configs
COPY prototypes ./prototypes

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["python", "-m", "light_mllmad.serving.app", "--host", "0.0.0.0", "--port", "8000"]
