# Face Detection & Recognition

**Syntecxhub Internship — Artificial Intelligence, Task 3, Project 1**

A real-time face detection and recognition system built with **Python and
OpenCV**. It detects faces in images, videos and webcam streams, identifies
registered people using face embeddings, and draws labelled bounding boxes
around every face — including multiple faces in a single frame.

![Demo output](docs/demo_output.svg)

## Features

- **Face detection** with OpenCV's YuNet DNN model (`FaceDetectorYN`),
  with a Haar cascade fallback if the model cannot be downloaded
- **Face recognition** with OpenCV's SFace model (`FaceRecognizerSF`) —
  each face is converted into a 128-D embedding and matched by cosine
  similarity (threshold 0.363)
- **Multiple faces** handled in one image / video frame
- **Bounding boxes + name labels** with similarity score; unknown people
  are labelled `Unknown` in red, known people in green
- **Add new people** three ways: from a photo, from the webcam
  (capture & register), or from a dataset folder
- Works on **images, video files and live webcam**
- Models download automatically on first run — no manual setup

## Tech Stack

| Part | Technology |
|---|---|
| Language | Python 3.9+ |
| Detection | OpenCV YuNet DNN (Haar cascade fallback) |
| Recognition | OpenCV SFace face embeddings |
| Matching | Cosine similarity |
| Libraries | `opencv-python`, `numpy` |

## Project Structure

```
Syntecxhub_Face_Detection_Recognition/
├── main.py               # Main CLI: add-person, build-db, recognize, detect
├── add_person.py         # Simple interactive script to register a person
├── recognize.py          # Simple interactive script to recognize faces
├── download_models.py    # Downloads YuNet + SFace models
├── requirements.txt
├── src/
│   └── face_engine.py    # Detection, embeddings, database, drawing
├── dataset/known_faces/  # One folder per person with their photos
├── data/                 # Generated face database (not uploaded to GitHub)
├── models/               # Downloaded AI models (not uploaded to GitHub)
├── output/               # Annotated images/videos are saved here
└── docs/demo_output.svg  # Demo output illustration
```

## Installation

```bash
git clone https://github.com/<your-username>/Syntecxhub_Face_Detection_Recognition.git
cd Syntecxhub_Face_Detection_Recognition
pip install -r requirements.txt
python download_models.py
```

> The SFace model is about 37 MB, so it is not stored in this repository.
> `download_models.py` (or any first run) downloads it automatically.

## How to Use

### 1. Add a new person

From a photo:

```bash
python main.py add-person --name "Fawad Khan" --image my_photo.jpg
```

From the webcam (press **SPACE** to capture each sample, **Q** to finish):

```bash
python main.py add-person --name "Fawad Khan" --webcam
```

Or put photos in `dataset/known_faces/<Person Name>/` and register everyone:

```bash
python main.py build-db
```

You can also run the simple interactive script: `python add_person.py`

### 2. Recognize faces

```bash
python main.py recognize --image group_photo.jpg
python main.py recognize --video class_video.mp4
python main.py recognize --webcam
```

Annotated results are saved in the `output/` folder. On webcam,
**Q** quits and **S** saves a snapshot.

### 3. Detect faces only (no registration needed)

```bash
python main.py detect --image group_photo.jpg
```

## How It Works

1. **Detect** — YuNet finds every face and its 5 facial landmarks
   (eyes, nose, mouth corners).
2. **Align & embed** — SFace aligns the face using the landmarks and
   converts it into a 128-number embedding that represents that person.
3. **Match** — the embedding is compared with every registered person
   using cosine similarity. The best match above 0.363 is shown as the
   person's name; otherwise the face is labelled `Unknown`.
4. **Draw** — a bounding box and label are drawn for each face.

## Test Results

Verified with OpenCV sample images:

- Registered person recognized correctly (similarity **1.00**)
- Two faces in one image both detected and recognized (**0.99**, **0.91**)
- An unregistered person correctly labelled **Unknown** (similarity 0.13)

## Future Improvements

- Attendance system that logs recognized people with date/time
- Liveness detection to prevent photo spoofing
- Web interface with Flask / Streamlit
- Faster matching for very large databases (FAISS)

## Author

**Fawad Khan** — Artificial Intelligence Intern at
[Syntecxhub](https://syntecxhub.com)

## License

This project is for learning purposes. YuNet and SFace models are from the
[OpenCV Zoo](https://github.com/opencv/opencv_zoo).
