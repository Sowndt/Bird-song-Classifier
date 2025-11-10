# main.py
import os, time, json
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from pydub import AudioSegment
import io
from fastapi import FastAPI, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse
import tensorflow_hub as hub
import tensorflow as tf
import onnxruntime as ort
start = time.time()
# ====== Cấu hình ======


PERCH_HANDLE    = os.environ.get("PERCH_HANDLE", "https://www.kaggle.com/models/google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu/1")
Perch_1_path = r"/app/Perch1"
# (Nếu bạn buộc dùng Kaggle handle, set env PERCH_HANDLE=.../kaggle/..., nhưng KHÔNG warmup khi start)
ORT_PROVIDERS = ["CPUExecutionProvider"]
ONNX_HEAD_PATH  = r"/app/model_v4/head_model.onnx"
LABEL_MAP_JSON  = r"/app/model_v4/label_mapping.json"
NORM_STATS_JSON = r"/app/model_v4/standardize_stats.json"
pca = joblib.load(r"/app/model_v4/pca_artifacts/pca.pkl")
scaler = joblib.load(r"/app/model_v4/pca_artifacts/scaler.pkl")
EXPECTED_SR      = 32000
EXPECTED_SECONDS = 5.0
EXPECTED_SAMPLES = int(EXPECTED_SR * EXPECTED_SECONDS)



# ====== Helpers ======
def to_mono(wav: np.ndarray) -> np.ndarray:
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    return wav

def ensure_32k_5s(wav: np.ndarray, sr: int) -> np.ndarray:
    wav = to_mono(wav)
    if sr != EXPECTED_SR:
        wav = resample_poly(wav, EXPECTED_SR, sr)
    if len(wav) > EXPECTED_SAMPLES:
        wav = wav[:EXPECTED_SAMPLES]
    elif len(wav) < EXPECTED_SAMPLES:
        wav = np.pad(wav, (0, EXPECTED_SAMPLES - len(wav)), mode="constant")
    return wav.astype(np.float32)

def softmax(x: np.ndarray, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    ex = np.exp(x)
    return ex / ex.sum(axis=axis, keepdims=True)


def load_label_map(path):
    with open(path, "r", encoding="utf-8") as f:
        mp = json.load(f)
    return {int(k): v for k, v in mp.items()}

def load_norm_stats(path):
    with open(path, "r", encoding="utf-8") as f:
        js = json.load(f)
    mean = np.asarray(js["mean"], dtype=np.float32)
    std = np.asarray(js["std"], dtype=np.float32)
    std[std < 1e-8] = 1e-8
    return mean, std


def standardize_apply(X: np.ndarray, mean: np.ndarray, std: np.ndarray):
    return ((X - mean) / std).astype(np.float32)


class PerchTFEmbedder:
    def __init__(self):
        import tensorflow as tf
        self.model = tf.saved_model.load(str(Perch_1_path))

        # Ưu tiên signature 'embedding' trước
        if "embedding" in self.model.signatures:
            self.fn = self.model.signatures["embedding"]
            print("[PerchTF] Using 'embedding' signature")
        else:
            self.fn = self.model.signatures["serving_default"]
            print("[PerchTF] Using 'serving_default' signature")

        # Lấy input key
        in_sig = self.fn.structured_input_signature[1]
        self.input_key = next(iter(in_sig.keys()))  # -> 'inputs'

        # Lấy output key - ưu tiên 'embedding'
        out_sig = self.fn.structured_outputs
        if "embedding" in out_sig:
            self.output_key = "embedding"
        else:
            # Kiểm tra các key khác có thể là embedding
            possible_embedding_keys = [key for key in out_sig.keys()
                                       if 'embed' in key.lower() or 'feature' in key.lower()]
            if possible_embedding_keys:
                self.output_key = possible_embedding_keys[1]
            else:
                self.output_key = next(iter(out_sig.keys()))
        print(
            f"[PerchTF] input_key='{self.input_key}' | output_key='{self.output_key}' | all_outputs={list(out_sig.keys())}")

        # Kiểm tra kích thước output để đảm bảo lấy đúng embedding
        test_input = tf.zeros((1, EXPECTED_SAMPLES), dtype=tf.float32)
        test_output = self.fn(**{self.input_key: test_input})
        embedding_shape = test_output[self.output_key].shape
        print(f"[PerchTF] Embedding shape: {embedding_shape}")

        # Đảm bảo là embedding 1280D, không phải logits
        if embedding_shape[-1] != 1280:
            print(f"[WARNING] Expected 1280D embedding, got {embedding_shape[-1]}D")
            # Nếu không phải 1280D, thử tìm output khác
            for key, tensor in test_output.items():
                if tensor.shape[-1] == 1280:
                    self.output_key = key
                    print(f"[PerchTF] Found 1280D embedding at key: '{key}'")
                    break

    def __call__(self, batch_wave: np.ndarray) -> np.ndarray:
        x = tf.convert_to_tensor(batch_wave, dtype=tf.float32)
        outs = self.fn(**{self.input_key: x})
        y = outs[self.output_key].numpy()

        # Đảm bảo output có shape đúng (batch_size, 1280)
        if y.shape[-1] != 1280:
            raise ValueError(
                f"Expected 1280D embedding, got {y.shape[-1]}D. This might be logits instead of embeddings.")

        return y.astype(np.float32)


# ============== Head ONNX inference ==============
def run_head_ort(ort_sess: ort.InferenceSession, feats: np.ndarray):
    """
    feats: (B, D) hoặc (D,)
    return: logits ndarray (B, C)
    """
    if feats.ndim == 1:
        feats = feats[None, :]
    inp_name = ort_sess.get_inputs()[0].name
    outputs = ort_sess.run(None, {inp_name: feats.astype(np.float32)})
    # outputs thường là list/tuple, phần tử 0 là logits
    logits = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
    logits = np.asarray(logits, dtype=np.float32)
    if logits.ndim == 1:
        logits = logits[None, :]  # đảm bảo 2D
    return logits


def topk_from_probs(probs_row: np.ndarray, id2name: dict[int, str], k=5):
    idx = np.argsort(-probs_row)[:k]
    return [(id2name.get(int(i), str(i)), float(probs_row[i])) for i in idx]

# ====== Global models (loaded during warm up) ======
global_perch = None
global_head_sess = None
global_mean = None
global_std = None
global_id2name = None
# ====== Warm up function ======
def warm_up_models():
    """Load và warm up tất cả models khi khởi động server"""
    global global_perch, global_head_sess, global_mean, global_std, global_id2name

    print("🔥 Bắt đầu warm up models...")
    warmup_start = time.time()

    try:
        # Load Perch model
        print("📊 Đang load Perch TensorFlow model...")
        global_perch = PerchTFEmbedder()

        # Load Head ONNX model
        print("🧠 Đang load Head ONNX model...")
        global_head_sess = ort.InferenceSession(str(ONNX_HEAD_PATH), providers=ORT_PROVIDERS)

        # Load normalization stats
        print("📈 Đang load normalization stats...")
        global_mean, global_std = load_norm_stats(NORM_STATS_JSON)

        # Load label mapping
        print("🏷️ Đang load label mapping...")
        global_id2name = load_label_map(LABEL_MAP_JSON)

        # Warm up với dummy data để compile graph
        print("🚀 Warm up với dummy inference...")
        dummy_wave = np.random.randn(1, EXPECTED_SAMPLES).astype(np.float32)

        # Test Perch embedding
        dummy_emb = global_perch(dummy_wave)
        dummy_emb = scaler.transform(dummy_emb)  # scaler
        dummy_emb = pca.transform(dummy_emb)
        # Test Head model
        dummy_feats = standardize_apply(dummy_emb, global_mean, global_std)
        _ = run_head_ort(global_head_sess, dummy_feats)

        warmup_time = time.time() - warmup_start
        print(f"✅ Warm up hoàn thành trong {warmup_time:.2f}s!")

    except Exception as e:
        print(f"❌ Lỗi khi warm up models: {e}")
        raise e


# ====== FastAPI ======
app = FastAPI(title="Bird API (lazy Perch like Run.py)", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# Warm up khi khởi động
@app.on_event("startup")
async def startup_event():
    warm_up_models()


@app.get("/healthz")
def healthz():
    ok = True
    try:
        # Check nếu models đã được load
        if global_perch is None or global_head_sess is None:
            ok = False
    except Exception:
        ok = False
    return {"ok": ok, "models_loaded": global_perch is not None and global_head_sess is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...), topk: int = Query(5, ge=1, le=20)):
    # Sử dụng global models thay vì tạo mới
    if global_perch is None or global_head_sess is None:
        return JSONResponse({"error": "Models chưa được load. Vui lòng thử lại sau."}, status_code=503)

    data = await file.read()
    filename = file.filename.lower()
    if filename.endswith(".webm") or file.content_type == "audio/webm":
        audio = AudioSegment.from_file(io.BytesIO(data), format="webm")
        wav_io = io.BytesIO()
        audio.export(wav_io, format="wav")
        wav_io.seek(0)
        audio, sr = sf.read(wav_io, dtype="float32", always_2d=False)
        wav_io.close()

    else:
        wav_io = io.BytesIO(data)
        audio, sr = sf.read(wav_io, dtype="float32", always_2d=False)
        wav_io.close()

    wave_5s = ensure_32k_5s(audio, sr)
    wave_batch = wave_5s[None, :]
    t0 = time.time()
    t_emb0 = time.time()

    # Sử dụng global models
    emb = global_perch(wave_batch)  # (B, 1536)
    t_emb1 = time.time()
    emb = scaler.transform(emb)  # scaler
    emb = pca.transform(emb)
    # 4.3 Standardize + Head ONNX
    feats = standardize_apply(emb, global_mean, global_std)  # (1, 1536)
    logits = run_head_ort(global_head_sess, feats)  # (1, C)
    probs = softmax(logits, axis=1)[0]  # (C,)

    # Top-K kết quả
    top_idx = np.argsort(-probs)[:topk]
    topk_list = [
        {"label": global_id2name.get(int(i), str(int(i))), "prob": float(probs[int(i)])}
        for i in top_idx
    ]
    best_i = int(top_idx[0])
    best_label = global_id2name.get(best_i, str(best_i))
    best_prob = float(probs[best_i])
    best_label = global_id2name.get(best_i, str(best_i))
    best_prob = float(probs[best_i])
    print(f" → Pred: {best_label.split('__')[0]} ({best_prob:.3f})")
    for i in top_idx:
        name = global_id2name.get(int(i), str(i))
        print(f"    - {name:30s} : {probs[i]:.3f}")

    print(f"[Embed] time: {(t_emb1 - t_emb0) * 1000:.1f} ms (batch=1)")
    print(f"[DONE]  total: {(time.time() - t0):.2f} s for 1 file")

    return JSONResponse({
        "label_chim": best_label.split('__')[0],
        "timing_ms": {"totaltime": int((time.time() - t0) * 1000)}
    })


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=False, workers=1)
