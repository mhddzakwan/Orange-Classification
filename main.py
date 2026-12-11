import ast
import io
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from PIL import Image, ImageOps

app = FastAPI(title="YOLO11 Jeruk Classifier API")

# Load model ONNX sekali saat server menyala
session = ort.InferenceSession("best.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
input_shape = session.get_inputs()[0].shape
IMG_SIZE = int(input_shape[2]) if isinstance(input_shape[2], int) else 224

# Baca nama kelas otomatis dari metadata ONNX (fallback sesuai urutan alfabet)
meta = session.get_modelmeta().custom_metadata_map
if "names" in meta:
    CLASS_NAMES = ast.literal_eval(meta["names"])
else:
    CLASS_NAMES = {0: "busuk", 1: "matang", 2: "mentah"}


def preprocess(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = ImageOps.fit(img, (IMG_SIZE, IMG_SIZE), method=Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
    return np.expand_dims(arr, axis=0)  # NCHW (1, 3, 224, 224)


@app.get("/health")
def health():
    return {"status": "ok", "classes": CLASS_NAMES}


@app.post("/predict")
async def predict(request: Request):
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Body gambar kosong")

    try:
        tensor = preprocess(body)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Gambar tidak valid: {e}")

    outputs = session.run(None, {input_name: tensor})[0][0]

    # Pastikan output berupa probabilitas 0..1
    if outputs.min() < 0.0 or outputs.max() > 1.01:
        exp = np.exp(outputs - np.max(outputs))
        probs = exp / exp.sum()
    else:
        probs = outputs

    top_idx = int(np.argmax(probs))
    return {
        "kelas": CLASS_NAMES[top_idx],
        "confidence": round(float(probs[top_idx]), 4),
        "probs": {CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(len(probs))},
    }