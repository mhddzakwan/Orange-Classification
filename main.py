import ast
import io
import os
import uuid
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from PIL import Image, ImageOps

app = FastAPI(title="YOLO11 Jeruk Classifier API")

MODEL_PATH = Path(__file__).resolve().parent / "best.onnx"
session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
input_shape = session.get_inputs()[0].shape
IMG_SIZE = int(input_shape[2]) if isinstance(input_shape[2], int) else 224

meta = session.get_modelmeta().custom_metadata_map
if "names" in meta:
    CLASS_NAMES = ast.literal_eval(meta["names"])
else:
    CLASS_NAMES = {0: "busuk", 1: "matang", 2: "mentah"}

SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")
SUPABASE_BUCKET = os.getenv("SUPABASE_BUCKET", "orange-images")


def preprocess(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = ImageOps.fit(img, (IMG_SIZE, IMG_SIZE), method=Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


def upload_to_supabase(image_bytes: bytes, kelas: str):
    if not SUPABASE_URL or not SUPABASE_KEY:
        return None, "SUPABASE_URL / SUPABASE_KEY belum diatur"

    wib = timezone(timedelta(hours=7))
    ts = datetime.now(wib).strftime("%Y%m%d_%H%M%S")
    file_path = f"{kelas}/{ts}_{uuid.uuid4().hex[:6]}.jpg"
    upload_url = f"{SUPABASE_URL}/storage/v1/object/{SUPABASE_BUCKET}/{file_path}"

    req = urllib.request.Request(
        upload_url,
        data=image_bytes,
        method="POST",
        headers={
            "Authorization": f"Bearer {SUPABASE_KEY}",
            "apikey": SUPABASE_KEY,
            "Content-Type": "image/jpeg",
            "x-upsert": "true",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status in (200, 201):
                public_url = f"{SUPABASE_URL}/storage/v1/object/public/{SUPABASE_BUCKET}/{file_path}"
                return public_url, None
            return None, f"HTTP {resp.status}"
    except Exception as e:
        return None, str(e)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "classes": CLASS_NAMES,
        "supabase_configured": bool(SUPABASE_URL and SUPABASE_KEY),
    }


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
    if outputs.min() < 0.0 or outputs.max() > 1.01:
        exp = np.exp(outputs - np.max(outputs))
        probs = exp / exp.sum()
    else:
        probs = outputs

    top_idx = int(np.argmax(probs))
    kelas = CLASS_NAMES[top_idx]
    confidence = round(float(probs[top_idx]), 4)

    image_url, storage_error = upload_to_supabase(body, kelas)

    result = {
        "kelas": kelas,
        "confidence": confidence,
        "probs": {CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(len(probs))},
        "image_url": image_url,
    }
    if storage_error:
        result["storage_error"] = storage_error
    return result
