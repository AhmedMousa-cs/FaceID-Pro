"""
database_manager.py
====================
Handles face registration, embedding storage, and retrieval.

Backend : SQLite (via built-in sqlite3)
Embeddings: InsightFace ArcFace model (512-d float32 vectors)

Usage
-----
  python database_manager.py register --name "Alice" --image alice.jpg
  python database_manager.py list
  python database_manager.py delete --name "Alice"
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np
from loguru import logger
from rich.console import Console
from rich.table import Table

# ── InsightFace lazy-import so the module loads even without GPU ────────────
try:
    import insightface
    from insightface.app import FaceAnalysis
    _INSIGHTFACE_OK = True
except ImportError:
    _INSIGHTFACE_OK = False
    logger.warning("InsightFace not installed — embedding extraction disabled.")

console = Console()

DB_PATH = Path("faces.db")
MODEL_NAME = "buffalo_l"          # best accuracy; swap to "buffalo_s" for speed
DET_SIZE = (640, 640)
SIMILARITY_THRESHOLD = 0.45       # cosine distance; lower = stricter match


# ══════════════════════════════════════════════════════════════════════════════
# Database helpers
# ══════════════════════════════════════════════════════════════════════════════

def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create tables if they don't exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS faces (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                name        TEXT    NOT NULL,
                embedding   TEXT    NOT NULL,   -- JSON-serialised float list
                image_path  TEXT,
                registered_at REAL  NOT NULL,
                last_seen_at  REAL,
                seen_count    INTEGER DEFAULT 0
            )
            """
        )
        conn.commit()
    logger.info(f"Database ready at {db_path.resolve()}")


# ══════════════════════════════════════════════════════════════════════════════
# Model singleton
# ══════════════════════════════════════════════════════════════════════════════

_face_app: "FaceAnalysis | None" = None


def get_face_app(ctx_id: int = 0) -> "FaceAnalysis":
    """
    Return a cached InsightFace FaceAnalysis instance.
    ctx_id=0  → GPU (CUDA); ctx_id=-1 → CPU
    """
    global _face_app
    if _face_app is None:
        if not _INSIGHTFACE_OK:
            raise RuntimeError("InsightFace is not installed.")
        import os
        root = os.path.join(os.path.expanduser("~"), ".insightface")
        _face_app = FaceAnalysis(name=MODEL_NAME, root=root)
        _face_app.prepare(ctx_id=ctx_id, det_size=DET_SIZE)
        logger.info(f"InsightFace loaded — model={MODEL_NAME}, ctx_id={ctx_id}")
    return _face_app


# ══════════════════════════════════════════════════════════════════════════════
# Core API
# ══════════════════════════════════════════════════════════════════════════════

def register_face(
    name: str,
    image: np.ndarray | None = None,
    image_path: str | None = None,
    db_path: Path = DB_PATH,
    ctx_id: int = 0,
) -> bool:
    """
    Detect the largest face in *image* (or load from *image_path*),
    extract its 512-d embedding, and save it to the database.

    Returns True on success, False if no face is found.
    """
    init_db(db_path)

    if image is None:
        if image_path is None:
            raise ValueError("Provide either image or image_path.")
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    app = get_face_app(ctx_id)
    faces = app.get(rgb)

    if not faces:
        logger.warning("No face detected in the provided image.")
        return False

    # Pick the largest bounding box
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    embedding: list[float] = face.normed_embedding.tolist()

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO faces (name, embedding, image_path, registered_at)
            VALUES (?, ?, ?, ?)
            """,
            (name, json.dumps(embedding), image_path, time.time()),
        )
        conn.commit()

    logger.success(f"Registered '{name}' (embedding dim={len(embedding)}).")
    return True


def load_all_faces(db_path: Path = DB_PATH) -> list[dict]:
    """Return all face records as dicts with numpy embeddings."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM faces").fetchall()

    records = []
    for row in rows:
        rec = dict(row)
        rec["embedding_np"] = np.array(json.loads(rec["embedding"]), dtype=np.float32)
        records.append(rec)
    return records


def find_best_match(
    query_embedding: np.ndarray,
    db_path: Path = DB_PATH,
    threshold: float = SIMILARITY_THRESHOLD,
) -> tuple[str, float]:
    """
    Compare *query_embedding* against all stored faces using cosine distance.

    Returns (name, distance). If no face is within *threshold*, returns ("Unknown", min_dist).
    Lower distance = more similar (ArcFace normed embeddings, so cosine dist ∈ [0, 2]).
    """
    records = load_all_faces(db_path)
    if not records:
        return "Unknown", 1.0

    embeddings = np.stack([r["embedding_np"] for r in records])  # (N, 512)
    names = [r["name"] for r in records]
    ids = [r["id"] for r in records]

    # Cosine distance for normed vectors = 1 - dot_product
    similarities = embeddings @ query_embedding          # (N,)
    best_idx = int(np.argmax(similarities))
    best_sim = float(similarities[best_idx])
    best_dist = 1.0 - best_sim                          # convert to distance

    if best_dist <= threshold:
        _update_last_seen(ids[best_idx], db_path)
        return names[best_idx], best_dist

    return "Unknown", best_dist


def _update_last_seen(face_id: int, db_path: Path) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE faces
            SET last_seen_at = ?, seen_count = seen_count + 1
            WHERE id = ?
            """,
            (time.time(), face_id),
        )
        conn.commit()


def list_faces(db_path: Path = DB_PATH) -> None:
    """Pretty-print all registered faces to the terminal."""
    records = load_all_faces(db_path)
    table = Table(title="Registered Faces", show_lines=True)
    table.add_column("ID", style="cyan", justify="right")
    table.add_column("Name", style="bold white")
    table.add_column("Registered At", style="green")
    table.add_column("Last Seen", style="yellow")
    table.add_column("Seen Count", justify="right")

    for r in records:
        reg = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["registered_at"]))
        last = (
            time.strftime("%Y-%m-%d %H:%M", time.localtime(r["last_seen_at"]))
            if r["last_seen_at"]
            else "—"
        )
        table.add_row(str(r["id"]), r["name"], reg, last, str(r["seen_count"]))

    console.print(table)


def delete_face(name: str, db_path: Path = DB_PATH) -> int:
    """Delete all entries for *name*. Returns number of rows deleted."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM faces WHERE name = ?", (name,))
        conn.commit()
    logger.info(f"Deleted {cur.rowcount} record(s) for '{name}'.")
    return cur.rowcount


# ══════════════════════════════════════════════════════════════════════════════
# CLI entry-point
# ══════════════════════════════════════════════════════════════════════════════

def _cli() -> None:
    parser = argparse.ArgumentParser(description="Face Recognition DB Manager")
    sub = parser.add_subparsers(dest="command", required=True)

    # register
    reg = sub.add_parser("register", help="Register a new face")
    reg.add_argument("--name", required=True, help="Person's name")
    reg.add_argument("--image", required=True, help="Path to face image")
    reg.add_argument("--cpu", action="store_true", help="Force CPU inference")

    # list
    sub.add_parser("list", help="List all registered faces")

    # delete
    d = sub.add_parser("delete", help="Delete a face by name")
    d.add_argument("--name", required=True)

    args = parser.parse_args()

    if args.command == "register":
        ctx = -1 if args.cpu else 0
        ok = register_face(name=args.name, image_path=args.image, ctx_id=ctx)
        if ok:
            console.print(f"[bold green]✔ '{args.name}' registered successfully![/bold green]")
        else:
            console.print("[bold red]✘ No face found — check the image and try again.[/bold red]")

    elif args.command == "list":
        list_faces()

    elif args.command == "delete":
        n = delete_face(args.name)
        console.print(f"[yellow]Deleted {n} record(s) for '{args.name}'.[/yellow]")


if __name__ == "__main__":
    _cli()