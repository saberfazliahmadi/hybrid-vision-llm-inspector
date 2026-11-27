# CPU-only image for the FastAPI service and the Streamlit demo.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg

# libglib2.0-0: runtime library for opencv-python-headless (headless needs no libGL).
# curl: container health check.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch: install torch first from the CPU wheel index and keep that index
# available for the package install, so no multi-GB CUDA wheels are pulled from PyPI.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --index-url ${TORCH_INDEX} torch torchvision

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --extra-index-url ${TORCH_INDEX} .

COPY app ./app
COPY benchmarks ./benchmarks
COPY docs ./docs
# Pre-packaged benchmarked checkpoints (~2.7 MB) and metrics.
COPY artifacts ./artifacts

RUN useradd --create-home --uid 1000 inspector && chown -R inspector /app
USER inspector

ENV INSPECTOR_ARTIFACTS_DIR=/app/artifacts
EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "vision_llm_inspector.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
