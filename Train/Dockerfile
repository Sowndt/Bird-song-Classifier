# TensorFlow 2.15 GPU + CUDA 12 + cuDNN
FROM tensorflow/tensorflow:2.15.0-gpu

# Cài thêm package hệ thống cho audio
RUN apt-get update && apt-get install -y \
    build-essential \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Cài thư viện Python bổ sung
RUN pip install --no-cache-dir \
    "tensorflow-hub==0.16.1" \
    librosa \
    soundfile \
    numpy \
    pandas \
    scikit-learn \
    pyarrow \
    fastparquet \
    jupyter \
    onnxruntime \
    scipy


COPY src/ /app

CMD ["jupyter", "notebook", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]
