# syntax=docker/dockerfile:1
# CPU-only headless image for the detection/tracking CLI.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# libglib2.0-0 is required by OpenCV even in the headless build.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# CPU wheels of torch/torchvision (much smaller than the default CUDA wheels).
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY requirements-cli.txt .
# Ultralytics depends on opencv-python (GUI build); swap it for the headless build.
RUN pip install -r requirements-cli.txt \
    && pip uninstall -y opencv-python opencv-python-headless \
    && pip install "opencv-python-headless>=4.10,<5" \
    && python -c "import cv2, torch; assert hasattr(cv2, 'VideoCapture'); print('cv2', cv2.__version__, 'torch', torch.__version__)"

COPY core/ core/
COPY config.yaml ./
COPY models/my_model.pt models/my_model.pt

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /data /tmp/ultralytics /tmp/matplotlib \
    && chown -R app:app /app /data /tmp/ultralytics /tmp/matplotlib
USER app

ENTRYPOINT ["python", "-m", "core.cli"]
CMD ["--help"]
