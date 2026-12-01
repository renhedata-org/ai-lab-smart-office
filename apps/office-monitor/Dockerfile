FROM node:22-bookworm-slim AS frontend-builder

WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CUDA_VISIBLE_DEVICES="" \
    TZ=Asia/Shanghai \
    DATA_DIR=/data \
    MODELS_DIR=/app/models

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    ca-certificates \
    libgl1 \
    libglib2.0-0 \
    tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -r /app/requirements.txt

RUN mkdir -p /app/models /data \
    && curl -fsSL -L "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx" \
       -o /app/models/silero_vad.onnx \
    && curl -fsSL -L "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt" \
       -o /tmp/yolo11s.pt \
    && python3 -c "from ultralytics import YOLO; m = YOLO('/tmp/yolo11s.pt'); out = m.export(format='onnx', imgsz=960, dynamic=True); import shutil; shutil.move(str(out), '/app/models/yolo11s.onnx')" \
    && rm -f /tmp/yolo11s.pt

COPY app /app/app
COPY --from=frontend-builder /frontend/dist /app/static

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=8s --start-period=25s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/api/health >/dev/null || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
