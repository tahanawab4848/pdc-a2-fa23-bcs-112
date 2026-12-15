import json
import os
from pathlib import Path

import torch
from flask import Flask, jsonify, request
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = Path(os.getenv("METRICS_PATH", ROOT / "metrics.json"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "model.pt"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with METRICS_PATH.open() as handle:
    metrics = json.load(handle)

classes = metrics["classes"]
model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint.get("model_state", checkpoint))
model.to(DEVICE).eval()

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = Flask(__name__)


@app.get("/accuracy")
def accuracy():
    return jsonify({
        "accuracy": float(metrics["accuracy"]),
        "model_version": metrics["model_version"],
        "trained_on_batch": metrics["trained_on_batch"],
        "gpus": int(metrics["gpus"]),
        "train_minutes": float(metrics["train_minutes"]),
        "student_id": metrics["student_id"],
    })


@app.post("/predict")
def predict():
    uploaded = request.files.get("image")
    if uploaded is None:
        return jsonify({"error": "multipart field 'image' is required"}), 400
    image = Image.open(uploaded.stream).convert("RGB")
    with torch.inference_mode():
        probabilities = torch.softmax(model(preprocess(image).unsqueeze(0).to(DEVICE)), dim=1)[0]
    confidence, index = probabilities.max(dim=0)
    return jsonify({"label": classes[int(index)], "confidence": round(float(confidence), 6)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
