import os
import io
import base64
from pathlib import Path

from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename

import cv2
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
MODELS_FOLDER = BASE_DIR / "models"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODELS_FOLDER, exist_ok=True)

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB

EMOTION_LABELS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
]


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_model_and_scaler():
    model_path = MODELS_FOLDER / "emotion_model.pkl"
    scaler_path = MODELS_FOLDER / "scaler.pkl"

    if model_path.exists() and scaler_path.exists():
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        return model, scaler

    # create a simple sample model for immediate testing
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler as SS

    rng = np.random.RandomState(42)
    X = rng.rand(200, 48 * 48)
    y = rng.randint(0, len(EMOTION_LABELS), 200)

    scaler = SS()
    Xs = scaler.fit_transform(X)
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(Xs, y)

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    return model, scaler


def detect_largest_face(gray_img):
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = cascade.detectMultiScale(gray_img, scaleFactor=1.1, minNeighbors=5)
    if len(faces) == 0:
        return None
    faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)
    x, y, w, h = faces[0]
    return x, y, w, h


def preprocess_face(face_roi):
    face_resized = cv2.resize(face_roi, (48, 48), interpolation=cv2.INTER_AREA)
    features = face_resized.flatten().astype(np.float32) / 255.0
    return features


model, scaler = load_model_and_scaler()


@app.route("/")
def index():
    return render_template("index.html", labels=EMOTION_LABELS)


@app.route("/model-info")
def model_info():
    return jsonify({
        "labels": EMOTION_LABELS,
        "model_present": (MODELS_FOLDER / "emotion_model.pkl").exists(),
        "scaler_present": (MODELS_FOLDER / "scaler.pkl").exists(),
    })


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No file uploaded (field 'image')"}), 400
    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file extension"}), 400

    filename = secure_filename(file.filename)
    filepath = UPLOAD_FOLDER / filename
    file.save(str(filepath))

    # load image in OpenCV
    img = cv2.imdecode(np.fromfile(str(filepath), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        from PIL import Image

        try:
            with Image.open(filepath) as pil_img:
                pil_img = pil_img.convert("RGB")
                img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            filepath.unlink(missing_ok=True)
            return jsonify({"error": "Unable to read image file"}), 400

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face = detect_largest_face(gray)
    if face is None:
        filepath.unlink(missing_ok=True)
        return jsonify({"error": "No face detected"}), 400

    x, y, w, h = face
    roi = gray[y : y + h, x : x + w]
    features = preprocess_face(roi)

    try:
        Xs = scaler.transform([features])
    except Exception:
        Xs = scaler.fit_transform([features])

    pred = model.predict(Xs)[0]
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(Xs)[0]
        # try to map to labels if classes_ exists and is not sequential
        if hasattr(model, "classes_") and len(model.classes_) == len(probs):
            # ensure mapping to full 7 labels
            mapped = np.zeros(len(EMOTION_LABELS), dtype=float)
            for i, cls in enumerate(model.classes_):
                mapped[int(cls)] = probs[i]
            probs = mapped
    else:
        probs = np.ones(len(EMOTION_LABELS)) / len(EMOTION_LABELS)

    probs_list = [float(p) for p in probs]
    ranked = sorted(zip(EMOTION_LABELS, probs_list), key=lambda x: x[1], reverse=True)

    # encode face ROI for preview
    _, buff = cv2.imencode(".png", cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR))
    b64 = base64.b64encode(buff).decode("utf-8")

    filepath.unlink(missing_ok=True)

    return jsonify({
        "predicted_label": EMOTION_LABELS[int(pred)],
        "predicted_index": int(pred),
        "confidence": float(probs_list[int(pred)]),
        "probabilities": {k: float(v) for k, v in ranked},
        "all_probabilities": {EMOTION_LABELS[i]: float(probs_list[i]) for i in range(len(EMOTION_LABELS))},
        "face_preview_base64": f"data:image/png;base64,{b64}",
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
