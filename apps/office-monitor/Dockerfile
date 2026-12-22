FROM node:22-bookworm-slim AS frontend-builder

WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# Export/download-only stage: torch + ultralytics never reach the runtime image.
FROM python:3.12-slim AS model-builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CUDA_VISIBLE_DEVICES=""

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir \
       "ultralytics>=8.3.0,<9.0.0" \
       "onnx>=1.16.0,<2.0.0" \
       "onnxruntime>=1.19.2,<2.0.0" \
       onnxslim

RUN mkdir -p /app/models/face /app/models/reid \
    && curl -fsSL -L "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx" \
       -o /app/models/silero_vad.onnx \
    && curl -fsSL -L "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt" \
       -o /tmp/yolo11s.pt \
    && cd /tmp \
    && python3 -c "from ultralytics import YOLO; m = YOLO('/tmp/yolo11s.pt'); out = m.export(format='onnx', imgsz=960, dynamic=True); import shutil; shutil.move(str(out), '/app/models/yolo11s.onnx')" \
    && rm -f /tmp/yolo11s.pt \
    && curl -fsSL -L "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-pose.pt" \
       -o /tmp/yolo11s-pose.pt \
    && python3 -c "from ultralytics import YOLO; m = YOLO('/tmp/yolo11s-pose.pt'); out = m.export(format='onnx', imgsz=640, dynamic=True); import shutil; shutil.move(str(out), '/app/models/yolo11s-pose.onnx')" \
    && rm -f /tmp/yolo11s-pose.pt

# Fire/smoke detector: YOLOX-tiny trained on D-Fire (Apache-2.0)
RUN curl -fsSL -L "https://github.com/PacifAIst/survany/releases/download/fire-smoke-yolox-tiny-v1/fire_smoke_yolox_tiny.onnx" \
       -o /app/models/fire_smoke_yolox_tiny.onnx \
    && echo "808ce9b61dcc389758893cefd178d12ca60c9dfc0367695a0e1781c260757912  /app/models/fire_smoke_yolox_tiny.onnx" | sha256sum -c -

# SenseVoice: second recognizer that rates how trustworthy each transcript is
RUN mkdir -p /app/models/sense_voice \
    && curl -fsSL -L "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2" \
       -o /tmp/sense_voice.tar.bz2 \
    && python3 -c "import tarfile; t = tarfile.open('/tmp/sense_voice.tar.bz2'); [open('/app/models/sense_voice/' + m.name.rsplit('/', 1)[-1], 'wb').write(t.extractfile(m).read()) for m in t if m.name.endswith(('/model.int8.onnx', '/tokens.txt', '/LICENSE'))]" \
    && rm -f /tmp/sense_voice.tar.bz2

RUN curl -fsSL -L "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip" -o /tmp/buffalo_s.zip \
    && curl -fsSL -L "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip" -o /tmp/buffalo_l.zip \
    && python3 -c "exec('import zipfile\nfor zp, name in ((\"/tmp/buffalo_s.zip\", \"det_500m.onnx\"), (\"/tmp/buffalo_l.zip\", \"w600k_r50.onnx\")):\n    z = zipfile.ZipFile(zp)\n    member = next(n for n in z.namelist() if n.rsplit(\"/\", 1)[-1] == name)\n    open(f\"/app/models/face/{name}\", \"wb\").write(z.read(member))')" \
    && rm -f /tmp/buffalo_s.zip /tmp/buffalo_l.zip \
    && curl -fsSL -L "https://huggingface.co/opencv/person_reid_youtureid/resolve/main/person_reid_youtu_2021nov.onnx" \
       -o /app/models/reid/youtu_reid.onnx

FROM python:3.12-slim

# NVIDIA_DRIVER_CAPABILITIES: "video" mounts the driver's NVDEC/NVENC libraries for FFmpeg.
# Which GPU is visible is left to the container runtime (compose `deploy.resources` / Coolify GPU setting).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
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
ARG PIP_INDEX_URL=""
RUN pip install --no-cache-dir --default-timeout=120 --retries=5 -i "${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}" --extra-index-url https://pypi.org/simple -r /app/requirements.txt

RUN mkdir -p /data
COPY --from=model-builder /app/models /app/models

COPY app /app/app
COPY --from=frontend-builder /frontend/dist /app/static

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=8s --start-period=25s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/api/health >/dev/null || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
