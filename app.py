"""
app.py — Real-Time Face Recognition + Emotion Detection
========================================================
Streamlit UI  |  InsightFace (ArcFace)  |  DeepFace Emotion  |  SQLite DB

Run locally:
    streamlit run app.py

Deploy:
    Push to GitHub → connect to Streamlit Cloud or Hugging Face Spaces.
"""

from __future__ import annotations

import time
import threading
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import streamlit as st
from loguru import logger
from PIL import Image

# ── Local modules ─────────────────────────────────────────────────────────────
from database_manager import (
    DB_PATH,
    init_db,
    get_face_app,
    load_all_faces,
    find_best_match,
    register_face,
    list_faces as db_list_faces,
    delete_face,
)

# ── Optional: DeepFace for emotion detection ───────────────────────────────
try:
    from deepface import DeepFace
    _EMOTION_OK = True
except ImportError:
    _EMOTION_OK = False

# ══════════════════════════════════════════════════════════════════════════════
# Page config
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="FaceID Pro",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# Custom CSS — dark, sleek, hackathon-ready
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Syne', sans-serif;
        background-color: #0a0a0f;
        color: #e8e8f0;
    }

    .block-container { padding: 1.5rem 2rem; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f1a 0%, #12121f 100%);
        border-right: 1px solid #1e1e35;
    }

    /* Headings */
    h1 { font-size: 2.2rem !important; font-weight: 800 !important; letter-spacing: -1px; }
    h2, h3 { font-weight: 700 !important; }

    /* Metric cards */
    [data-testid="metric-container"] {
        background: #13131f;
        border: 1px solid #222240;
        border-radius: 12px;
        padding: 1rem;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #4f46e5, #7c3aed);
        color: white;
        border: none;
        border-radius: 8px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        padding: 0.5rem 1.2rem;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(79, 70, 229, 0.4);
    }

    /* Video frame box */
    .video-container {
        border: 2px solid #2a2a50;
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 0 40px rgba(79, 70, 229, 0.15);
    }

    /* Status badge */
    .badge-known   { background:#064e3b; color:#6ee7b7; padding:3px 10px; border-radius:20px; font-size:.8rem; }
    .badge-unknown { background:#450a0a; color:#fca5a5; padding:3px 10px; border-radius:20px; font-size:.8rem; }

    /* Log area */
    .log-box {
        background: #0d0d18;
        border: 1px solid #1e1e35;
        border-radius: 10px;
        padding: 1rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        height: 220px;
        overflow-y: auto;
        color: #a0a0c0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════════
# Session state initialisation
# ══════════════════════════════════════════════════════════════════════════════
def _init_state() -> None:
    defaults = {
        "recognition_log": [],   # list of dicts {ts, name, emotion, dist}
        "total_recognized": 0,
        "total_unknown": 0,
        "camera_active": False,
        "ctx_id": 0,             # 0=GPU, -1=CPU
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()
init_db()

# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════
EMOTION_COLORS = {
    "happy":    (50, 205, 50),
    "sad":      (100, 149, 237),
    "angry":    (220, 20, 60),
    "surprise": (255, 215, 0),
    "fear":     (148, 0, 211),
    "disgust":  (139, 90, 43),
    "neutral":  (169, 169, 169),
}

def _get_emotion(face_crop_rgb: np.ndarray) -> str:
    """Run DeepFace emotion on a cropped face. Returns dominant emotion or ''."""
    if not _EMOTION_OK or face_crop_rgb.size == 0:
        return ""
    try:
        result = DeepFace.analyze(
            face_crop_rgb,
            actions=["emotion"],
            enforce_detection=False,
            silent=True,
        )
        return result[0]["dominant_emotion"] if result else ""
    except Exception:
        return ""


def _draw_overlay(
    frame: np.ndarray,
    bbox: list[float],
    name: str,
    dist: float,
    emotion: str,
) -> None:
    """Draw bounding box + label on frame (in-place)."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    known = name != "Unknown"

    # Box colour: green if known, red if unknown
    color = (72, 199, 142) if known else (239, 68, 68)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Label background
    label = f"{name}" + (f"  {emotion}" if emotion else "")
    conf_label = f"{(1 - dist) * 100:.0f}% conf" if known else ""
    font = cv2.FONT_HERSHEY_SIMPLEX

    (tw, th), _ = cv2.getTextSize(label, font, 0.6, 1)
    cv2.rectangle(frame, (x1, y1 - th - 14), (x1 + tw + 10, y1), color, -1)
    cv2.putText(frame, label, (x1 + 5, y1 - 6), font, 0.6, (0, 0, 0), 1, cv2.LINE_AA)

    if conf_label:
        cv2.putText(frame, conf_label, (x1, y2 + 18), font, 0.45, color, 1, cv2.LINE_AA)


@st.cache_resource(show_spinner="Loading AI model…")
def _load_model(ctx_id: int):
    return get_face_app(ctx_id)


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🔍 FaceID Pro")
    st.caption("DEBI Hackathon 2026 — Real-Time Recognition")
    st.divider()

    mode = st.radio(
        "Mode",
        ["📸 Live Recognition", "➕ Register Face", "🗄️ Manage Database"],
        label_visibility="collapsed",
    )

    st.divider()
    use_gpu = st.toggle("Use GPU (CUDA)", value=True)
    st.session_state["ctx_id"] = 0 if use_gpu else -1

    show_emotion = st.toggle(
        "Emotion Detection 🧠",
        value=_EMOTION_OK,
        disabled=not _EMOTION_OK,
        help="Requires DeepFace. Install with: pip install deepface",
    )

    threshold = st.slider("Recognition Threshold", 0.2, 0.8, 0.45, 0.01,
                          help="Lower = stricter matching")
    st.divider()
    st.metric("✅ Recognized", st.session_state["total_recognized"])
    st.metric("❓ Unknown",    st.session_state["total_unknown"])

# ══════════════════════════════════════════════════════════════════════════════
# Tab: Live Recognition
# ══════════════════════════════════════════════════════════════════════════════
if mode == "📸 Live Recognition":
    st.markdown("## 📸 Live Face Recognition")
    col_vid, col_log = st.columns([3, 2], gap="large")

    with col_vid:
        start_btn = st.button("▶ Start Camera", use_container_width=True)
        stop_btn  = st.button("⏹ Stop Camera",  use_container_width=True)
        frame_placeholder = st.empty()

    with col_log:
        st.markdown("### Recognition Log")
        log_placeholder = st.empty()

    if start_btn:
        st.session_state["camera_active"] = True
    if stop_btn:
        st.session_state["camera_active"] = False

    if st.session_state["camera_active"]:
        try:
            face_app = _load_model(st.session_state["ctx_id"])
        except Exception as e:
            st.error(f"Failed to load model: {e}")
            st.stop()

        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        if not cap.isOpened():
            st.error("Cannot open camera. Check permissions or try a different index.")
            st.stop()

        # Process frames until stopped
        while st.session_state.get("camera_active", False):
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = face_app.get(rgb)

            for face in faces:
                emb = np.array(face.normed_embedding, dtype=np.float32)
                name, dist = find_best_match(emb, threshold=threshold)
                bbox = face.bbox.tolist()

                # Crop for emotion
                emotion = ""
                if show_emotion and _EMOTION_OK:
                    x1, y1, x2, y2 = [max(0, int(v)) for v in bbox]
                    crop = rgb[y1:y2, x1:x2]
                    emotion = _get_emotion(crop)

                _draw_overlay(frame, bbox, name, dist, emotion)

                # Update log & counters
                entry = {
                    "ts": datetime.now().strftime("%H:%M:%S"),
                    "name": name,
                    "emotion": emotion,
                    "conf": f"{(1 - dist) * 100:.0f}%",
                }
                st.session_state["recognition_log"].insert(0, entry)
                st.session_state["recognition_log"] = st.session_state["recognition_log"][:50]

                if name != "Unknown":
                    st.session_state["total_recognized"] += 1
                else:
                    st.session_state["total_unknown"] += 1

            frame_placeholder.image(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                channels="RGB",
                use_container_width=True,
            )

            # Render log
            log_html = "<div class='log-box'>"
            for e in st.session_state["recognition_log"][:20]:
                badge = "badge-known" if e["name"] != "Unknown" else "badge-unknown"
                emo = f" | {e['emotion']}" if e["emotion"] else ""
                log_html += (
                    f"<p><code>{e['ts']}</code> "
                    f"<span class='{badge}'>{e['name']}</span> "
                    f"{e['conf']}{emo}</p>"
                )
            log_html += "</div>"
            log_placeholder.markdown(log_html, unsafe_allow_html=True)

        cap.release()
        frame_placeholder.info("Camera stopped.")


# ══════════════════════════════════════════════════════════════════════════════
# Tab: Register Face
# ══════════════════════════════════════════════════════════════════════════════
elif mode == "➕ Register Face":
    st.markdown("## ➕ Register a New Face")

    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        st.markdown("### Upload Photo")
        name_input = st.text_input("Full Name", placeholder="e.g. Alice Johnson")
        uploaded = st.file_uploader("Face Image", type=["jpg", "jpeg", "png", "webp"])

        if uploaded and name_input:
            img_pil = Image.open(uploaded).convert("RGB")
            st.image(img_pil, caption="Preview", use_container_width=True)

            if st.button("Register from Upload", use_container_width=True):
                img_np = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
                with st.spinner("Extracting embedding…"):
                    try:
                        face_app = _load_model(st.session_state["ctx_id"])
                        ok = register_face(name=name_input, image=img_np)
                        if ok:
                            st.success(f"✅ '{name_input}' registered successfully!")
                        else:
                            st.warning("No face detected. Try a clearer, front-facing photo.")
                    except Exception as e:
                        st.error(f"Error: {e}")

    with col_b:
        st.markdown("### Capture from Camera")
        cam_name = st.text_input("Name for capture", placeholder="e.g. Bob Smith", key="cam_name")
        cam_snap = st.camera_input("Take a photo")

        if cam_snap and cam_name:
            img_pil = Image.open(cam_snap).convert("RGB")
            if st.button("Register from Camera", use_container_width=True):
                img_np = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
                with st.spinner("Extracting embedding…"):
                    try:
                        face_app = _load_model(st.session_state["ctx_id"])
                        ok = register_face(name=cam_name, image=img_np)
                        if ok:
                            st.success(f"✅ '{cam_name}' registered successfully!")
                        else:
                            st.warning("No face detected — try again with better lighting.")
                    except Exception as e:
                        st.error(f"Error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# Tab: Manage Database
# ══════════════════════════════════════════════════════════════════════════════
elif mode == "🗄️ Manage Database":
    st.markdown("## 🗄️ Face Database")

    records = load_all_faces()
    if not records:
        st.info("No faces registered yet. Go to **Register Face** to add the first one.")
    else:
        st.metric("Total Registered", len(records))
        st.divider()

        for r in records:
            with st.expander(f"👤 {r['name']}  (ID {r['id']})"):
                cols = st.columns([2, 2, 1])
                reg_ts = datetime.fromtimestamp(r["registered_at"]).strftime("%Y-%m-%d %H:%M")
                last_ts = (
                    datetime.fromtimestamp(r["last_seen_at"]).strftime("%Y-%m-%d %H:%M")
                    if r["last_seen_at"]
                    else "Never"
                )
                cols[0].markdown(f"**Registered:** {reg_ts}")
                cols[1].markdown(f"**Last Seen:** {last_ts}  |  **Count:** {r['seen_count']}")
                if cols[2].button("🗑 Delete", key=f"del_{r['id']}"):
                    delete_face(r["name"])
                    st.rerun()

    st.divider()
    if st.button("🔄 Refresh", use_container_width=False):
        st.rerun()
