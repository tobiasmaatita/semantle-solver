"""Semantle-solver backend.

Loads a trimmed, L2-normalized Dutch word2vec vector store (see tools/extract_model.py)
and exposes a tiny API that, given a guessed word plus the puzzle's feedback
(similarity score and/or rank/position relative to the secret word), returns the
neighbours of the guessed word around that position or similarity.

Runtime dependencies: numpy, fastapi, uvicorn. spaCy is only needed offline to
build the vector store, not to run the server.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# --- configuration -----------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", BASE_DIR / "model"))
VOCAB_PATH = MODEL_DIR / "vocab.txt"
VECTORS_PATH = MODEL_DIR / "vectors.f16.npy"
STATIC_DIR = Path(__file__).resolve().parent / "static"

# How many neighbours to consider (the "top 1000 most related words").
TOP_N = int(os.environ.get("TOP_N", "1000"))
# Half-width of the window shown around an entered position (rank-based).
DEFAULT_POSITION_WINDOW = int(os.environ.get("POSITION_WINDOW", "7"))
# Total number of rows shown around an entered similarity score.
DEFAULT_SIMILARITY_WINDOW = int(os.environ.get("SIMILARITY_WINDOW", "10"))
# Rows shown when neither position nor similarity is given.
DEFAULT_TOP_ROWS = int(os.environ.get("TOP_ROWS", "15"))


# --- vector store ------------------------------------------------------------
class VectorStore:
    def __init__(self, vocab_path: Path, vectors_path: Path):
        if not vocab_path.exists() or not vectors_path.exists():
            raise FileNotFoundError(
                f"Model files not found. Expected {vectors_path} and {vocab_path}. "
                "Run tools/extract_model.py or fetch the model via Git LFS "
                "(git lfs pull)."
            )
        self.words = vocab_path.read_text(encoding="utf-8").split("\n")
        # keep as float32 in memory for fast dot products
        self.matrix = np.load(vectors_path).astype(np.float32)
        if len(self.words) != self.matrix.shape[0]:
            raise ValueError(
                f"vocab/vectors length mismatch: {len(self.words)} vs "
                f"{self.matrix.shape[0]}"
            )
        self.index = {w: i for i, w in enumerate(self.words)}

    def has(self, word: str) -> bool:
        return word in self.index

    def neighbours(self, word: str, top_n: int):
        """Return up to top_n (word, similarity) neighbours, sorted desc, self excluded."""
        i = self.index[word]
        sims = self.matrix @ self.matrix[i]
        k = min(top_n + 1, sims.shape[0])
        part = np.argpartition(-sims, k - 1)[:k]
        part = part[np.argsort(-sims[part])]
        out = []
        for j in part:
            if j == i:
                continue
            out.append((self.words[j], float(sims[j])))
            if len(out) >= top_n:
                break
        return out


store: Optional[VectorStore] = None


# --- API models --------------------------------------------------------------
class SolveRequest(BaseModel):
    word: str
    similarity: Optional[float] = None
    position: Optional[int] = None
    position_window: Optional[int] = None
    similarity_window: Optional[int] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global store
    store = VectorStore(VOCAB_PATH, VECTORS_PATH)
    yield


app = FastAPI(title="Semantle solver", lifespan=lifespan)


@app.get("/api/health")
def health():
    ok = store is not None
    return {
        "ok": ok,
        "vocab_size": len(store.words) if store else 0,
        "dim": int(store.matrix.shape[1]) if store else 0,
        "top_n": TOP_N,
    }


@app.post("/api/solve")
def solve(req: SolveRequest):
    assert store is not None
    word = (req.word or "").strip().lower()
    if not word:
        return {"error": "Geen woord ingevoerd."}
    if not store.has(word):
        return {
            "error": f"'{word}' zit niet in het model-vocabulaire.",
            "hint": "Probeer een gangbaarder of anders gespeld woord.",
        }

    neigh = store.neighbours(word, TOP_N)  # list of (word, sim), rank = index+1
    rows_all = [
        {"rank": i + 1, "word": w, "similarity": round(s, 4)}
        for i, (w, s) in enumerate(neigh)
    ]

    mode = None
    center = None
    note = None

    if req.position is not None:
        # Rank-based window around the entered position.
        mode = "position"
        win = req.position_window or DEFAULT_POSITION_WINDOW
        pos = int(req.position)
        center = pos
        lo = max(1, pos - win)
        hi = min(len(rows_all), pos + win)
        if pos > len(rows_all):
            note = (
                f"Positie {pos} ligt buiten de top {len(rows_all)} buren van "
                f"'{word}'; onderaan getoond."
            )
            hi = len(rows_all)
            lo = max(1, hi - (2 * win))
            center = None
        rows = rows_all[lo - 1 : hi]
    elif req.similarity is not None:
        # Similarity-based window: neighbours whose similarity is closest to the entry.
        mode = "similarity"
        total = req.similarity_window or DEFAULT_SIMILARITY_WINDOW
        target = float(req.similarity)
        diffs = [abs(r["similarity"] - target) for r in rows_all]
        c_idx = int(np.argmin(diffs))
        center = rows_all[c_idx]["rank"]
        half = total // 2
        lo = max(0, c_idx - half)
        hi = min(len(rows_all), lo + total)
        lo = max(0, hi - total)
        rows = rows_all[lo:hi]
    else:
        mode = "top"
        rows = rows_all[:DEFAULT_TOP_ROWS]

    return {
        "word": word,
        "mode": mode,
        "center": center,
        "note": note,
        "total_neighbours": len(rows_all),
        "results": rows,
    }


# --- static frontend ---------------------------------------------------------
@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
