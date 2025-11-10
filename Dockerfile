FROM python:3.11-slim

# 1) Cài deps hệ thống: ffmpeg (convert webm->wav), libsndfile1 (soundfile), build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 2) Gỡ TensorFlow stable nếu có, cài tf-nightly
RUN pip install --no-cache-dir --upgrade pip \
 && pip uninstall -y tensorflow keras || true \
 && pip install --no-cache-dir tf-nightly-cpu==2.21.0.dev20250920 tensorflow-hub==0.16.1

# 3) Copy requirements và cài
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy code + models (labels/stats + head onnx)
COPY ./app/ ./

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host","0.0.0.0", "--port","8000", "--workers","1"]
