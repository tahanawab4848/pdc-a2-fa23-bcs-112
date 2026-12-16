import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, render_template, request
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = Path(os.getenv("METRICS_PATH", ROOT / "metrics.json"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "model.onnx"))

with METRICS_PATH.open() as handle:
    metrics = json.load(handle)

classes = metrics["classes"]
session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name


def preprocess(image):
    image = image.resize((256, 256))
    left = (256 - 224) // 2
    image = image.crop((left, left, left + 224, left + 224))
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return np.transpose(array, (2, 0, 1))[None, ...]


app = Flask(__name__)


@app.get("/")
def home():
    return render_template("index.html")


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
    logits = session.run(None, {input_name: preprocess(image)})[0][0]
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    index = int(probabilities.argmax())
    return jsonify({"label": classes[index], "confidence": round(float(probabilities[index]), 6)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
