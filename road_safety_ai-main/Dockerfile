# Dockerfile — TEKNOFEST 2026 Yol Güvenliği AI
# Base Image (TEKNOFEST SPEC): nvidia/cuda:12.1.0-base-ubuntu22.04
FROM nvidia/cuda:12.1.0-base-ubuntu22.04

# Ortam değişkenleri
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /app

# ── Sistem paketleri ──────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    ffmpeg \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── TEKNOFEST Spec dizin yapısı ───────────────────────────────────────────
RUN mkdir -p /app/data/input \
             /app/data/output \
             /app/models \
             /app/config \
             /app/utils

# ── Python bağımlılıkları (build aşamasında — çalışma anında internet yok) ─
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# ── Model ağırlıkları ─────────────────────────────────────────────────────
# models/ klasörü: renk_modeli.pt, best.pt, face_landmarker.task, hand_landmarker.task
COPY models/ /app/models/

# Ana model ağırlıkları (proje kökünden)
COPY yolov8n.pt  /app/models/yolov8n.pt
COPY rtdetr-l.pt /app/models/rtdetr-l.pt

# ── Kaynak kod ────────────────────────────────────────────────────────────
COPY config/   /app/config/
COPY utils/    /app/utils/
COPY *.py      /app/

# ── Giriş noktası ─────────────────────────────────────────────────────────
# docker run ... otomatik olarak main.py'ı başlatır
# /app/data/input/video.mp4 → /app/data/output/results.json
CMD ["python3", "main.py"]
