"""
train_model.py
Training script for emotion detection supporting FER2013 CSV and folder datasets.

Usage examples:
  python train_model.py --model random_forest --source csv --path /path/to/fer2013.csv
  python train_model.py --model svm --source folders --path ./dataset

The script will save model and scaler to the models/ directory.
"""
import os
from pathlib import Path
import argparse
import joblib
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


EMOTION_LABELS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
]


def load_fer2013(csv_path: Path):
    df = pd.read_csv(csv_path)
    pixels = df["pixels"].tolist()
    emotions = df["emotion"].tolist()

    X = []
    y = []
    for pix, emo in zip(pixels, emotions):
        try:
            arr = np.fromstring(pix, sep=" ")
            if arr.size != 48 * 48:
                continue
            X.append(arr.astype(np.float32) / 255.0)
            y.append(int(emo))
        except Exception:
            continue

    return np.array(X), np.array(y)


def load_from_folders(folder_path: Path):
    X = []
    y = []
    for idx, label in enumerate(EMOTION_LABELS):
        class_dir = folder_path / label
        if not class_dir.exists():
            continue
        for img_file in class_dir.glob("**/*"):
            if img_file.is_file():
                try:
                    with Image.open(img_file) as im:
                        im = im.convert("L").resize((48, 48))
                        arr = np.asarray(im).flatten().astype(np.float32) / 255.0
                        X.append(arr)
                        y.append(idx)
                except Exception:
                    continue

    return np.array(X), np.array(y)


def choose_model(name: str):
    name = name.lower()
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    if name == "svm":
        return SVC(kernel="rbf", probability=True, random_state=42)
    if name == "gradient_boost":
        return GradientBoostingClassifier(random_state=42)
    if name == "knn":
        return KNeighborsClassifier(n_jobs=-1)
    raise ValueError(f"Unknown model: {name}")


def plot_confusion(cm, labels, out_path: Path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap="Blues")
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train emotion detection model")
    parser.add_argument("--model", choices=["random_forest", "svm", "gradient_boost", "knn"], default="random_forest")
    parser.add_argument("--source", choices=["csv", "folders"], default="folders")
    parser.add_argument("--path", required=True, help="Path to dataset (CSV or root folder)")
    parser.add_argument("--output", default="models", help="Output directory for model and artifacts")
    args = parser.parse_args()

    path = Path(args.path)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {path} (source={args.source})")
    if args.source == "csv":
        X, y = load_fer2013(path)
    else:
        X, y = load_from_folders(path)

    if X.size == 0:
        raise SystemExit("No data found. Check the dataset path and format.")

    print(f"Loaded {X.shape[0]} samples with {X.shape[1]} features")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = choose_model(args.model)
    print(f"Training {args.model}...")

    # cross validation on training set
    try:
        scores = cross_val_score(model, X_train_s, y_train, cv=5, scoring="accuracy", n_jobs=-1)
        print(f"Cross-val accuracy (5-fold): {scores.mean():.4f} ± {scores.std():.4f}")
    except Exception as e:
        print("Cross-validation failed:", e)

    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.4f}")
    print("Classification report:")
    print(classification_report(y_test, y_pred, target_names=EMOTION_LABELS))

    cm = confusion_matrix(y_test, y_pred)
    plot_path = out_dir / "confusion_matrix.png"
    plot_confusion(cm, EMOTION_LABELS, plot_path)
    print(f"Saved confusion matrix to {plot_path}")

    model_path = out_dir / "emotion_model.pkl"
    scaler_path = out_dir / "scaler.pkl"
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"Saved model to {model_path} and scaler to {scaler_path}")


if __name__ == "__main__":
    main()
