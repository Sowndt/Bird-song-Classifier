# Bird-song Classifier

## Introduction

This project is an API system built with FastAPI to classify bird species based on their vocalization recordings. The system is designed for production deployment, containerized with Docker, and optimized for inference speed.

---

## Technology Stack

The system utilizes the following core technologies:

### Training Stack
* **PyTorch:** For training the MLP classifier head.
* **MLflow:** For experiment tracking, logging metrics, and model management.
* **Scikit-learn:** For data preprocessing, specifically PCA and Standardization.
* **Librosa / Soundfile / Audiomentations:** For audio processing and data augmentation.
* **Parquet:** As the data format for storing pre-computed embeddings.

### Deployment (API) Stack
* **FastAPI:** For building the high-performance production API.
* **Docker:** For containerization and deployment.
* **TensorFlow Hub:** To load Google's Perch model for feature extraction during inference.
* **ONNX Runtime:** For high-performance execution of the classifier head.

---

## Model Training

The final classifier (or "head") is trained offline before deployment. The process is as follows:

1.  **Feature Extraction:** All audio clips (5-second chunks) are passed through the Google Perch model to extract 1280-dimension embeddings. These are stored, often in Parquet format.
2.  **Data Augmentation:** A "hard" validation set is created by applying augmentations like background noise, pitch shifting, and time stretching to the clean audio.
3.  **Dimensionality Reduction:** PCA is applied to the 1280D embeddings to reduce them to 100 dimensions.
4.  **Training:** A simple MLP (Multi-Layer Perceptron) head is trained using PyTorch on the 100-dimension embeddings.
5.  **Tracking:** MLflow is used to log metrics (Accuracy, F1, AUC), parameters, and models for each experiment.
6.  **Export:** The trained PyTorch model is converted to the **ONNX** format for efficient inference during deployment.

---

## Inference Architecture and Processing Pipeline

The deployed API performs real-time classification using the following pipeline:

1.  **Audio Ingestion:** The API receives an audio file (e.g., WAV, WEBM) via the `/predict` endpoint.
2.  **Preprocessing:** The input audio is standardized:
    * Converted to mono channel.
    * Resampled to 32kHz.
    * Ensured to a standard 5-second length (160,000 samples) through cropping or padding.
3.  **Feature Extraction:** The **Perch 1 SavedModel** (from Google) converts the 5-second audio clip into a 1280-dimension feature vector.
4.  **Dimensionality Reduction:** The pre-trained **PCA** model reduces the vector from 1280 to 100 dimensions.
5.  **Standardization:** The 100-dimension vector is normalized using a pre-trained StandardScaler.
6.  **Classification:** The final 100-dimension vector is fed into the classifier head (in **ONNX** format) to output the species prediction.

---

## Optimizations

The system is optimized for production using the following techniques:

* **ONNX Runtime:** The classifier head uses ONNX for faster inference compared to PyTorch or TensorFlow.
* **Model Warm-up:** All models (Perch, PCA, Scaler, and the ONNX head) are loaded and compiled once at API startup.
* **Global Models:** Models are loaded as global variables to avoid reloading on every request.

---

## API Endpoints

The system provides the following endpoints:

* `GET /healthz`: A health check endpoint for the service.
* `POST /predict`: The main classification endpoint. The user uploads an audio file and receives a JSON response containing `label_chim` (the predicted bird species) and `timing_ms` (processing time).

---

## Deployment

The application is designed to run as a Docker container and listens on port 8000.#
