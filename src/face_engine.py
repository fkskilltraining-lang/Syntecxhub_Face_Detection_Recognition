"""
Face detection and recognition engine.

Detection  : OpenCV YuNet DNN model (FaceDetectorYN)
Recognition: OpenCV SFace model (FaceRecognizerSF) -> 128-D face embeddings
Matching   : cosine similarity between embeddings

If the YuNet model cannot be downloaded, detection falls back to the
classic Haar cascade that ships with OpenCV (detection only, because
recognition needs facial landmarks for alignment).
"""

import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
DATABASE_FILE = DATA_DIR / "face_database.npz"

MODEL_URLS = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx"
    ),
}

# Official SFace cosine-similarity threshold: at or above this value,
# two faces are considered the same person.
COSINE_THRESHOLD = 0.363


def ensure_models():
    """Download the YuNet + SFace models on first run (only once)."""
    MODELS_DIR.mkdir(exist_ok=True)
    paths = {}
    for filename, url in MODEL_URLS.items():
        path = MODELS_DIR / filename
        if not path.exists() or path.stat().st_size < 100_000:
            print(f"Downloading {filename} ...")
            urllib.request.urlretrieve(url, path)
            print(f"Saved to {path}")
        paths[filename] = str(path)
    return paths


class FaceEngine:
    def __init__(self, score_threshold=0.85):
        self.score_threshold = score_threshold
        self.detector = None
        self.recognizer = None
        self.haar = None
        try:
            models = ensure_models()
            self.detector = cv2.FaceDetectorYN.create(
                models["face_detection_yunet_2023mar.onnx"], "",
                (320, 320), score_threshold, 0.3, 5000,
            )
            self.recognizer = cv2.FaceRecognizerSF.create(
                models["face_recognition_sface_2021dec.onnx"], ""
            )
        except Exception as error:  # offline / download blocked
            print(f"DNN models unavailable ({error}).")
            print("Falling back to Haar cascade detection only.")
            cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.haar = cv2.CascadeClassifier(cascade)

    # ---------------- detection ----------------
    def detect(self, image):
        """Return a list of face rows (box + 5 landmarks + score)."""
        if self.detector is not None:
            height, width = image.shape[:2]
            self.detector.setInputSize((width, height))
            _, faces = self.detector.detect(image)
            return [] if faces is None else list(faces)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        boxes = self.haar.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        # Pad Haar boxes to the YuNet row format (landmarks unknown = 0).
        return [np.array([x, y, w, h] + [0] * 10 + [1.0], dtype=np.float32)
                for (x, y, w, h) in boxes]

    # ---------------- recognition ----------------
    def embedding(self, image, face_row):
        """Align the face and return its 128-D embedding."""
        if self.recognizer is None:
            raise RuntimeError(
                "Recognition needs the SFace model. "
                "Connect to the internet once and run: python download_models.py"
            )
        aligned = self.recognizer.alignCrop(image, face_row)
        return self.recognizer.feature(aligned).flatten()

    def identify(self, feature, database):
        """Compare one embedding with every registered person."""
        best_name, best_score = "Unknown", -1.0
        for name, known_feature in database:
            score = float(np.dot(feature, known_feature) /
                          (np.linalg.norm(feature) * np.linalg.norm(known_feature)))
            if score > best_score:
                best_name, best_score = name, score
        if best_score < COSINE_THRESHOLD:
            return "Unknown", best_score
        return best_name, best_score


# ---------------- face database ----------------
def load_database():
    """Return a list of (name, embedding) pairs."""
    if not DATABASE_FILE.exists():
        return []
    data = np.load(DATABASE_FILE, allow_pickle=True)
    return list(zip([str(n) for n in data["names"]], list(data["features"])))


def save_database(database):
    DATA_DIR.mkdir(exist_ok=True)
    names = np.array([name for name, _ in database])
    features = np.array([feature for _, feature in database], dtype=np.float32)
    np.savez(DATABASE_FILE, names=names, features=features)
    # Human-readable summary (names only, no biometric data).
    summary = {}
    for name, _ in database:
        summary[name] = summary.get(name, 0) + 1
    (DATA_DIR / "registered_people.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def draw_results(image, results):
    """Draw a bounding box + name label for every face (multiple faces OK)."""
    for face_row, name, score in results:
        x, y, w, h = [int(v) for v in face_row[:4]]
        known = name != "Unknown"
        colour = (0, 200, 0) if known else (0, 0, 255)  # green / red (BGR)
        cv2.rectangle(image, (x, y), (x + w, y + h), colour, 2)

        label = f"{name} ({score:.2f})" if score >= 0 else name
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        top = max(y - text_h - baseline - 6, 0)
        cv2.rectangle(image, (x, top), (x + text_w + 8, top + text_h + baseline + 6),
                      colour, cv2.FILLED)
        cv2.putText(image, label, (x + 4, top + text_h + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return image
