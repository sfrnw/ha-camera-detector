FROM python:3.13-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir "numpy<3" onnxruntime opencv-python-headless paho-mqtt

WORKDIR /app
RUN mkdir -p /app/models \
    && curl -fsSL -o /app/models/yolox_tiny.onnx \
       https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx

COPY app /app/app

CMD ["nice", "-n", "10", "python", "-u", "-m", "app.main"]
