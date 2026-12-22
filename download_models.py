"""Download the YuNet (detection) and SFace (recognition) models."""

from src.face_engine import ensure_models

if __name__ == "__main__":
    ensure_models()
    print("Models ready in the models/ folder.")
