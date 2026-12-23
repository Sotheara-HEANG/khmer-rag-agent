"""Index local documents and retrieve cited passages with SEA-LION-E5."""

from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import STORAGE
from .documents import chunk_text, load_document
from .evaluation import evaluate_document
from .results import add_html_option, results

EMBEDDING_MODEL = "aisingapore/SEA-LION-E5-Embedding-600M"
INDEX_DIR = STORAGE / "index"


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


def embed(texts: list[str], prompt_name: str) -> np.ndarray:
    vectors = _model().encode(
        texts, prompt_name=prompt_name, normalize_embeddings=True,
        batch_size=4, show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def ingest(path: Path, force_ocr: bool = False) -> None:
    chunks = [
        (page, chunk)
        for page, text in load_document(path, force_ocr)
        for chunk in chunk_text(text)
    ]
    if not chunks:
        raise ValueError(f"No readable text found in {path}")
    vectors = embed([text for _, text in chunks], prompt_name="document")
    source = str(path.resolve())
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    # A transaction replaces only this file and keeps the old data on failure.
    with closing(sqlite3.connect(INDEX_DIR / "documents.sqlite3")) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS chunks (
            source TEXT NOT NULL, page INTEGER NOT NULL, text TEXT NOT NULL,
            model TEXT NOT NULL, vector BLOB NOT NULL)""")
        db.execute("DELETE FROM chunks WHERE source = ?", (source,))
        db.executemany(
            "INSERT INTO chunks (source,page,text,model,vector) VALUES (?,?,?,?,?)",
            ((source, page, text, EMBEDDING_MODEL, vector.tobytes())
             for (page, text), vector in zip(chunks, vectors, strict=True)),
        )
    print(f"Indexed {len(chunks)} chunks from {path.name}")


def load_index(path: Path | None = None):
    database = INDEX_DIR / "documents.sqlite3"
    if not database.is_file():
        raise ValueError("No index found. Run python app.py ingest data/sample_document.txt first.")
    sql = "SELECT source,page,text,vector FROM chunks WHERE model = ?"
    params = [EMBEDDING_MODEL]
    if path is not None:
        sql += " AND source = ?"
        params.append(str(path.resolve()))
    with closing(sqlite3.connect(database)) as db:
        rows = db.execute(sql + " ORDER BY rowid", params).fetchall()
    if not rows:
        raise ValueError("No matching indexed document. Run python app.py ingest PATH first.")
    records = [(source, page, text) for source, page, text, _ in rows]
    vectors = np.stack([np.frombuffer(row[3], dtype=np.float32) for row in rows])
    return records, vectors


def search(index, question: str, top_k: int = 3):
    if top_k < 1 or not question.strip():
        raise ValueError("Provide a nonempty question and positive --top-k")
    records, vectors = index
    scores = vectors @ embed([question], prompt_name="Retrieval")[0]
    for i in np.argsort(-scores, kind="stable")[:top_k]:
        if scores[i] > 0:
            yield float(scores[i]), *records[i]


def show_matches(index, question: str, top_k: int) -> None:
    matches = list(search(index, question, top_k))
    if not matches:
        print("No matching passages.")
    for rank, (score, source, page, text) in enumerate(matches, 1):
        print(f"\n[{rank}] score={score:.3f}  {source} p.{page}")
        print(text)


def query(question: str, top_k: int = 3, path: Path | None = None) -> None:
    show_matches(load_index(path), question, top_k)


def chat(top_k: int = 3, path: Path | None = None, html: bool = False) -> None:
    """Reuse the stored passages and cached embedding model until the user exits."""
    if top_k < 1:
        raise ValueError("--top-k must be positive")
    index = load_index(path)
    print("Loading SEA-LION model...", flush=True)
    try:
        _model()  # Warm the same cache that embed() uses for every question.
        print("Ready. Ask a question in Khmer or English. Type exit or quit to finish.")
        while True:
            question = input("\nYou: ").strip()
            if question.casefold() in {"exit", "quit"}:
                break
            if not question:
                continue
            with results(html, "chat", "SEA-LION Chat"):
                if html:
                    print(f"Q: {question}")
                show_matches(index, question, top_k)
    except (EOFError, KeyboardInterrupt):
        print()
    print("Session ended.")


def evaluate(path: Path, questions: Path) -> float:
    index = load_index(path)

    def retrieve(question):
        return [(page, text) for _, _, page, text in search(index, question)]

    return evaluate_document(questions, retrieve)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("ingest", help="add a document or refresh the same path")
    add.add_argument("path", type=Path)
    add.add_argument("--ocr", action="store_true", help="force OCR even on PDF pages with text")
    ask = sub.add_parser("query", help="retrieve cited passages")
    ask.add_argument("question")
    session = sub.add_parser("chat", help="ask multiple questions with one model load")
    for command in (ask, session):
        command.add_argument("--top-k", type=int, default=3)
        command.add_argument("--file", type=Path, help="restrict results to this indexed document")
        add_html_option(command)
    check = sub.add_parser("eval", help="evaluate one indexed document")
    check.add_argument("path", type=Path)
    check.add_argument("questions", type=Path)
    add_html_option(check)

    args = parser.parse_args()
    try:
        if args.command == "ingest":
            ingest(args.path, args.ocr)
        elif args.command == "query":
            with results(args.html, "query", "SEA-LION Search"):
                query(args.question, args.top_k, args.file)
        elif args.command == "chat":
            chat(args.top_k, args.file, args.html)
        else:
            with results(args.html, "eval", "SEA-LION Evaluation"):
                evaluate(args.path, args.questions)
    except ImportError as exc:
        parser.error(f"{exc}. Install requirements.txt in your active virtual environment.")
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
