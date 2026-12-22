# FaceID Pro — Real-Time Face Recognition + Emotion Detection

> **DEBI Hackathon 2026** · InsightFace (ArcFace) + DeepFace + Streamlit + SQLite

A local face-recognition app: register faces from a photo or webcam, then run
live recognition from your camera. Known faces get a green box, unknown faces a
red box, and an optional emotion label. Every match updates a "last seen"
profile in SQLite.

## Features

- **Real-time recognition** — InsightFace `buffalo_l` embeddings (512-d ArcFace
  vectors) matched by cosine distance.
- **Registration** — upload a photo or capture one with the webcam; the largest
  detected face is stored as an embedding.
- **Emotion detection (optional)** — DeepFace/FER+ classifies `happy`, `sad`,
  `angry`, `surprise`, `fear`, `disgust`, `neutral`.
- **Last-seen logging** — each match updates `last_seen_at` and increments
  `seen_count`; browse/delete records from the Manage Database tab.
- **GPU or CPU** — toggle CUDA in the sidebar, or use `--cpu` on the CLI.
- **Local-first** — embeddings live in `faces.db` on your machine; no cloud API.

## Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.10 or 3.11 |
| CUDA Toolkit | 11.8+ (GPU only) |
| cuDNN | 8.x (matching CUDA) |
| Git | Any recent version |
| Webcam | USB or built-in |

> **No GPU?** The app runs on CPU — just slower. See step 3.

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/AhmedMousa-cs/FaceID-Pro.git
cd FaceID-Pro
```

### 2. Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

**With GPU (recommended if you have CUDA):**

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**CPU-only:** comment out `onnxruntime-gpu` in `requirements.txt`, then install
`onnxruntime` instead:

```bash
pip install onnxruntime
pip install -r requirements.txt
```

> InsightFace downloads the `buffalo_l` model (~300 MB) on first use and caches
> it in `~/.insightface/models/`.

### 4. Register your first face

```bash
# From a photo file
python database_manager.py register --name "Your Name" --image photo.jpg

# Force CPU if you hit CUDA errors
python database_manager.py register --name "Your Name" --image photo.jpg --cpu

# List / delete registered faces
python database_manager.py list
python database_manager.py delete --name "Your Name"
```

On Windows you can also double-click `REGISTER_FACE.bat` (it uses `.venv`).

### 5. Run the app

```bash
python -m streamlit run app.py
```

Or double-click `START_APP.bat` on Windows. Open **http://localhost:8501**:

1. **Register Face** — upload a photo or use the webcam.
2. **Live Recognition** — press **Start Camera**.
3. Toggle **Emotion Detection** in the sidebar.

## Project structure

```
FaceID-Pro/
├── app.py                 # Streamlit UI, camera loop, overlays
├── database_manager.py    # face registration, embeddings, SQLite API + CLI
├── requirements.txt       # Python dependencies
├── START_APP.bat          # Windows launcher (uses .venv)
├── REGISTER_FACE.bat      # Windows registration helper
├── .gitignore
└── README.md
```

`faces.db` is created automatically on first run and is **not** committed.

## Deployment

### Option A — Streamlit Cloud

1. Push the repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select the repo and `app.py` as the entry point.
4. Deploy.

> Streamlit Cloud has no webcam access: photo upload still works, but live
> camera recognition needs a local machine (or a GPU-backed deployment).

### Option B — Hugging Face Spaces

1. Create a Space with the **Streamlit** SDK.
2. Push the project files.
3. Add a `packages.txt` containing:
   ```
   libgl1
   libglib2.0-0
   ```

## How it works

1. **Detection & embedding** — InsightFace detects faces and returns a
   normalized 512-d ArcFace embedding for each.
2. **Matching** — `find_best_match()` computes cosine similarity against every
   stored embedding; a match is accepted when distance ≤ `threshold`
   (default `0.45`, adjustable in the sidebar).
3. **Storage** — embeddings are JSON-serialized in SQLite (`faces` table), so
   the original photos are not needed after registration.
4. **Emotion** — the face crop is passed to DeepFace when the toggle is on.

## Performance tips

| Setting | Recommendation |
|---|---|
| Model | `buffalo_l` for accuracy; `buffalo_s` for speed |
| Detection size | `640×640` default; `320×320` for higher FPS |
| Camera resolution | 1280×720 is a good balance |
| GPU VRAM | RTX 3050 Ti (4 GB) handles ~4–6 faces comfortably |
| CPU fallback | Turn off "Use GPU" in the sidebar or pass `--cpu` |

## Common issues

**`CUDA out of memory`** → reduce `DET_SIZE` in `database_manager.py` to
`(320, 320)`.

**`Cannot open camera`** → try `cv2.VideoCapture(1)` or `(2)` in `app.py`.

**`No module named 'insightface'`** → activate `.venv` and
`pip install insightface`.

**Emotion toggle is greyed out** → `pip install deepface tf-keras`.

## Privacy

This repository contains **no face images and no biometric database**. The
`faces.db` file, registered embeddings, and any photos you use are created
locally and excluded by `.gitignore`. Only register people who have given you
permission to store their face data.

## License

MIT — built for DEBI Hackathon 2026.
