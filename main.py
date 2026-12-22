"""
Syntecxhub Internship - Artificial Intelligence, Task 3, Project 1
Face Detection & Recognition

Examples
--------
Download the AI models (first run only):
    python main.py download-models

Add a new person from a photo:
    python main.py add-person --name "Fawad Khan" --image my_photo.jpg

Add a new person from the webcam (press SPACE to capture, Q to finish):
    python main.py add-person --name "Fawad Khan" --webcam

Register everyone in dataset/known_faces/<Person Name>/*.jpg :
    python main.py build-db

Recognize faces in a photo / video / webcam:
    python main.py recognize --image group_photo.jpg
    python main.py recognize --video class_video.mp4
    python main.py recognize --webcam

Only detect faces (no names needed):
    python main.py detect --image group_photo.jpg
"""

import argparse
import sys
from pathlib import Path

import cv2

from src.face_engine import (
    FaceEngine, draw_results, ensure_models, load_database, save_database,
)

ROOT = Path(__file__).resolve().parent
KNOWN_FACES = ROOT / "dataset" / "known_faces"
OUTPUT_DIR = ROOT / "output"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def register_from_image(engine, database, name, image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Could not read image: {image_path}")
        return 0
    faces = engine.detect(image)
    if not faces:
        print(f"No face found in {image_path} - use a clear, front-facing photo.")
        return 0
    if len(faces) > 1:
        print(f"{len(faces)} faces in {image_path}; registering the largest one.")
        faces = [max(faces, key=lambda f: f[2] * f[3])]
    database.append((name, engine.embedding(image, faces[0])))
    print(f"Registered {name} from {Path(image_path).name}")
    return 1


def add_person(args):
    engine = FaceEngine()
    database = load_database()

    if args.webcam:
        capture = cv2.VideoCapture(0)
        if not capture.isOpened():
            sys.exit("Webcam not found. Check camera permission and try again.")
        print("Look at the camera. SPACE = capture face, Q = finish.")
        captured = 0
        while captured < args.samples:
            ok, frame = capture.read()
            if not ok:
                break
            faces = engine.detect(frame)
            preview = draw_results(frame.copy(),
                                   [(f, args.name, -1) for f in faces])
            cv2.putText(preview, f"Captured: {captured}/{args.samples}  "
                                 "SPACE=capture  Q=finish",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("Add Person", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and faces:
                face = max(faces, key=lambda f: f[2] * f[3])
                database.append((args.name, engine.embedding(frame, face)))
                captured += 1
                print(f"Captured sample {captured} for {args.name}")
        capture.release()
        cv2.destroyAllWindows()
        if captured == 0:
            sys.exit("No face captured, nothing saved.")
    else:
        if not args.image:
            sys.exit("Give --image photo.jpg or use --webcam.")
        if register_from_image(engine, database, args.name, args.image) == 0:
            sys.exit("Registration failed, nothing saved.")

    save_database(database)
    total = sum(1 for name, _ in database if name == args.name)
    print(f"Done. {args.name} now has {total} sample(s) in the database.")


def build_db(_args):
    """Register every person folder inside dataset/known_faces/."""
    engine = FaceEngine()
    database = []
    person_folders = [p for p in sorted(KNOWN_FACES.iterdir()) if p.is_dir()] \
        if KNOWN_FACES.exists() else []
    if not person_folders:
        sys.exit("No person folders found. Create dataset/known_faces/<Name>/ "
                 "and put that person's photos inside.")
    for folder in person_folders:
        for photo in sorted(folder.iterdir()):
            if photo.suffix.lower() in IMAGE_EXTENSIONS:
                register_from_image(engine, database, folder.name, photo)
    if not database:
        sys.exit("No faces registered. Check the photos and try again.")
    save_database(database)
    people = sorted({name for name, _ in database})
    print(f"Database built: {len(database)} sample(s) for {len(people)} "
          f"person(s): {', '.join(people)}")


def process_frame(engine, database, frame):
    faces = engine.detect(frame)
    results = []
    for face in faces:
        if database:
            name, score = engine.identify(engine.embedding(frame, face), database)
        else:
            name, score = "Face", -1
        results.append((face, name, score))
    return draw_results(frame, results), results


def recognize(args):
    engine = FaceEngine()
    database = [] if args.detect_only else load_database()
    if not args.detect_only and not database:
        print("No registered people yet - faces will be labelled 'Face'.")
        print("Add someone first:  python main.py add-person "
              '--name "Your Name" --image photo.jpg')
    OUTPUT_DIR.mkdir(exist_ok=True)

    if args.image:
        image = cv2.imread(args.image)
        if image is None:
            sys.exit(f"Could not read image: {args.image}")
        output, results = process_frame(engine, database, image)
        out_path = OUTPUT_DIR / f"recognized_{Path(args.image).stem}.jpg"
        cv2.imwrite(str(out_path), output)
        print(f"Found {len(results)} face(s):")
        for _, name, score in results:
            print(f"  - {name}" + (f" (similarity {score:.2f})" if score >= 0 else ""))
        print(f"Saved annotated image: {out_path}")
        if not args.no_show:
            cv2.imshow("Face Recognition - press any key to close", output)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    source = 0 if args.webcam else args.video
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        sys.exit("Could not open webcam/video. Check the path or camera permission.")
    writer = None
    if args.video:
        fps = capture.get(cv2.CAP_PROP_FPS) or 25
        size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        out_path = OUTPUT_DIR / f"recognized_{Path(args.video).stem}.mp4"
        writer = cv2.VideoWriter(str(out_path),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        print(f"Saving annotated video to {out_path}  (Q = stop early)")
    else:
        print("Webcam running. Q = quit, S = save a snapshot.")

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        output, _ = process_frame(engine, database, frame)
        if writer:
            writer.write(output)
        cv2.imshow("Face Recognition", output)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            snapshot = OUTPUT_DIR / "snapshot.jpg"
            cv2.imwrite(str(snapshot), output)
            print(f"Snapshot saved: {snapshot}")
    capture.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("Done.")


def main():
    parser = argparse.ArgumentParser(
        description="Face Detection & Recognition (Syntecxhub AI Task 3)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("download-models", help="Download YuNet + SFace models")

    p_add = sub.add_parser("add-person", help="Register a new person")
    p_add.add_argument("--name", required=True)
    p_add.add_argument("--image", help="Photo of the person")
    p_add.add_argument("--webcam", action="store_true",
                       help="Capture samples from the webcam")
    p_add.add_argument("--samples", type=int, default=5,
                       help="Webcam samples to capture (default 5)")

    sub.add_parser("build-db",
                   help="Register all dataset/known_faces/<Name>/ photos")

    for command, help_text in [("recognize", "Detect + identify faces"),
                               ("detect", "Detect faces only")]:
        p = sub.add_parser(command, help=help_text)
        p.add_argument("--image")
        p.add_argument("--video")
        p.add_argument("--webcam", action="store_true")
        p.add_argument("--no-show", action="store_true",
                       help="Save the result without opening a window")

    args = parser.parse_args()
    args.detect_only = args.command == "detect"

    if args.command == "download-models":
        ensure_models()
        print("Models ready in the models/ folder.")
    elif args.command == "add-person":
        add_person(args)
    elif args.command == "build-db":
        build_db(args)
    else:
        if not (args.image or args.video or args.webcam):
            parser.error("Choose one: --image, --video or --webcam")
        recognize(args)


if __name__ == "__main__":
    main()
