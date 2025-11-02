# Emotion Detection (Flask + scikit-learn)

This project provides a small web application to detect emotions from facial images using scikit-learn models (Random Forest, SVM, Gradient Boosting, KNN). It includes a training script which supports FER2013 CSV format or a folder dataset organized by emotion.

Features
- Flask-based web frontend with drag-and-drop upload and responsive UI
- Face detection using OpenCV Haar Cascade
- Image preprocessing (48x48 grayscale), feature extraction and StandardScaler
- Multiple model options and training pipeline with cross-validation
- Model persistence via joblib (.pkl)

Directory structure

emotion-detection/
├── app.py                # Flask application
├── train_model.py        # Training script (CSV or folders)
├── requirements.txt
├── README.md
├── templates/
│   └── index.html
├── models/               # saved models (emotion_model.pkl, scaler.pkl)
└── uploads/              # temporary uploads (auto-created)

Installation
1. Create and activate a virtual environment (recommended):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

Training

Examples:

Train from FER2013 CSV:

```powershell
python train_model.py --model random_forest --source csv --path C:\path\to\fer2013.csv --output models
```

Train from folder structure:

```powershell
python train_model.py --model svm --source folders --path dataset --output models
```

Notes:
- Expected folder layout when using `--source folders`:
  - dataset/Angry/, dataset/Happy/, dataset/Sad/, dataset/Fear/, dataset/Surprise/, dataset/Disgust/, dataset/Neutral/
- The script saves `emotion_model.pkl`, `scaler.pkl` and a `confusion_matrix.png` into the `--output` directory.

Running the App

```powershell
python app.py
```

Then open http://127.0.0.1:5000 in your browser.

API
- GET /model-info — returns whether model and scaler files exist and the label list
- POST /predict — form-data with field `image` (file). Returns JSON with predicted_label, confidence, all_probabilities and a base64 preview of the detected face.

Sample model creation
If no model is found in `models/`, the app will auto-create a small sample RandomForest model for testing. Replace with a real model by training and copying `emotion_model.pkl` and `scaler.pkl` into `models/`.

Troubleshooting
- If no face is detected, try a clearer front-facing image with good lighting.
- Ensure uploaded images are <16MB and in PNG/JPG/JPEG/BMP formats.
- If model training is slow, try `random_forest` and tune `n_estimators` or use a smaller dataset for development.

Performance notes
- Prediction time target is ~<200ms per image on a typical CPU — actual depends on hardware.
- Training time on FER2013 depends on machine; using n_jobs=-1 may speed up RandomForest.

Next steps / optional features
- Model comparison dashboard and batch processing
- Export predictions to JSON/CSV
- Feature importance visualization and more advanced preprocessing (data augmentation)

License
This repository is provided as-is for educational use.
