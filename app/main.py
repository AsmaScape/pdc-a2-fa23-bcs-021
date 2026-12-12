"""Food-101 classifier web service (PDC Assignment 2, FA23-BCS-021).

GET  /accuracy  -> the metrics of the model inside this image (from metrics.json)
POST /predict   -> multipart form, file field "image" -> {"label": ..., "confidence": ...}

model.pt and metrics.json are written by the Kaggle training run and copied into
the Docker image at build time, so /accuracy always describes the served model.
"""
import io
import json
import os
import threading
from pathlib import Path

import torch
import torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import transforms as T

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent / "model"))
FIELDS = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes",
          "student_id")

torch.set_num_threads(max(1, os.cpu_count() or 1))

CKPT = torch.load(MODEL_DIR / "model.pt", map_location="cpu", weights_only=True)
CLASSES = CKPT["classes"]
MODEL = torchvision.models.resnet50(weights=None, num_classes=len(CLASSES))
MODEL.load_state_dict(CKPT["state_dict"])
MODEL.eval()
del CKPT["state_dict"]

METRICS = json.loads((MODEL_DIR / "metrics.json").read_text())

# exactly the test-time preprocessing used on Kaggle (Resize 256, CenterCrop 224)
PREPROCESS = T.Compose([
    T.Resize(CKPT.get("resize", 256)),
    T.CenterCrop(CKPT.get("img_size", 224)),
    T.ToTensor(),
    T.Normalize(CKPT.get("mean", (0.485, 0.456, 0.406)), CKPT.get("std", (0.229, 0.224, 0.225))),
])
LOCK = threading.Lock()

app = FastAPI(title="Food-101 classifier", version=str(METRICS.get("model_version")))


@app.get("/")
def root():
    return {"service": "food-101 classifier", "student_id": METRICS.get("student_id"),
            "model_version": METRICS.get("model_version"),
            "endpoints": ["GET /accuracy", "POST /predict (multipart field 'image')"]}


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in FIELDS}


@app.post("/predict")
def predict(image: UploadFile = File(...)):
    data = image.file.read()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="field 'image' is not a readable image")
    x = PREPROCESS(img).unsqueeze(0)
    with LOCK, torch.inference_mode():
        probs = MODEL(x).softmax(dim=1)[0]
    conf, idx = probs.max(dim=0)
    return {"label": CLASSES[int(idx)], "confidence": round(float(conf), 4)}
