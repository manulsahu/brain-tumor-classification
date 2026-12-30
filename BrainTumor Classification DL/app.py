"""Flask web application for Brain Tumor MRI Classification using Fine-Tuned VGG19."""

import os
from pathlib import Path

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename

from preprocessing import IMAGE_SIZE, preprocess_mri_image

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "vgg_unfrozen.h5"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

model = load_model(str(MODEL_PATH))
app = Flask(__name__)

print("Model loaded. Check http://127.0.0.1:5000/")


def get_class_name(prob: float) -> str:
    """Format binary classification label and confidence from predicted probability."""
    if prob >= 0.5:
        return f"Tumor Present ({prob * 100:.1f}% confidence)"
    return f"Tumor Absent ({(1.0 - prob) * 100:.1f}% confidence)"


def get_result(image_path: str) -> str:
    """Preprocess an uploaded MRI scan and return the predicted class label."""
    processed = preprocess_mri_image(image_path, IMAGE_SIZE)
    batch = np.expand_dims(processed, axis=0)
    prob = float(model.predict(batch, verbose=0)[0][0])
    return get_class_name(prob)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def upload():
    if "file" not in request.files:
        return "No file uploaded", 400

    f = request.files["file"]
    if not f or not f.filename:
        return "Empty filename", 400

    file_path = os.path.join(str(UPLOAD_DIR), secure_filename(f.filename))
    f.save(file_path)
    return get_result(file_path)


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
