"""TF-IDF Search for Khmer and English documents.

Search text using TF-IDF over words and character sequences with the
Python standard library. Character sequences help match Khmer text
where spaces do not consistently separate words.

Run:
    python tfidf_search.py                      # demo queries + evaluation
    python tfidf_search.py "your question"      # search the built-in examples
    python tfidf_search.py --file doc.txt "q"   # search your own text file

Use --file with --questions to evaluate a text file against its own questions.
"""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from pathlib import Path

from .documents import chunk_text
from .evaluation import evaluate_document
from .results import add_html_option, results

SAMPLE_CHUNKS = [
    ("sample p.1", "The Institute of Technology of Cambodia is a public university in Phnom Penh. It offers engineering, science, and Applied Mathematics and Statistics programmes."),
    ("sample p.1", "វិទ្យាស្ថានបច្ចេកវិទ្យាកម្ពុជា ស្ថិតនៅរាជធានីភ្នំពេញ។ វាផ្តល់កម្មវិធីសិក្សាផ្នែកវិស្វកម្ម និងវិទ្យាសាស្ត្រ។"),
    ("sample p.2", "This project reads scanned Khmer documents with Tesseract OCR, then splits the text into small chunks for search."),
    ("sample p.2", "គម្រោងនេះអានឯកសារខ្មែរដែលបានស្កេន ដោយប្រើ OCR រួចបែងចែកអត្ថបទជាផ្នែកតូចៗសម្រាប់ស្វែងរក។"),
    ("sample p.3", "When a user asks a question, the system retrieves the most relevant chunks and cites the page each answer came from."),
    ("sample p.3", "នៅពេលអ្នកប្រើសួរសំណួរ ប្រព័ន្ធនឹងស្វែងរកផ្នែកដែលពាក់ព័ន្ធបំផុត ហើយបង្ហាញទំព័រដែលចម្លើយបានមកពី។"),
    ("sample p.4", "The internship application starts in early January. Interviews run during January, and full-time work begins after the final exams in February."),
    ("sample p.4", "សិស្សត្រូវដាក់ស្នើកិច្ចការមុនថ្ងៃទី៣១ ខែធ្នូ។ កិច្ចការត្រូវដាក់ជា Jupyter notebook។"),
]

EVAL = [
    ("Where is the Institute of Technology of Cambodia?", 0),
    ("វិទ្យាស្ថានបច្ចេកវិទ្យាកម្ពុជា នៅឯណា?", 1),
    ("How does the project read scanned Khmer documents?", 2),
    ("គម្រោងនេះអានឯកសារខ្មែរដោយប្រើអ្វី?", 3),
    ("When does the internship application start?", 6),
    ("កិច្ចការត្រូវដាក់ស្នើមុនថ្ងៃណា?", 7),
]


def features(text: str) -> Counter:
    text = text.lower()
    words = re.findall(r"[a-z0-9]+", text)
    compact = re.sub(r"\s+", "", text)
    grams = [compact[i : i + n] for n in (3, 4) for i in range(len(compact) - n + 1)]
    return Counter(words + grams)


class TfidfIndex:
    def __init__(self, chunks: list[tuple[str, str]]):
        self.chunks = chunks
        doc_features = [features(text) for _, text in chunks]
        doc_freq = Counter()
        for feats in doc_features:
            doc_freq.update(feats.keys())
        total = len(chunks)
        self.idf = {t: math.log((total + 1) / (df + 1)) + 1 for t, df in doc_freq.items()}
        self.doc_vectors = [self._vector(f) for f in doc_features]

    def _vector(self, feats: Counter) -> dict[str, float]:
        vec = {t: count * self.idf.get(t, 1.0) for t, count in feats.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, question: str, top_k: int | None = 3) -> list[tuple[float, int]]:
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be positive")
        qvec = self._vector(features(question))
        if not qvec:
            return []
        scores = [
            (sum(dvec.get(t, 0.0) * v for t, v in qvec.items()), i)
            for i, dvec in enumerate(self.doc_vectors)
        ]
        return sorted((s for s in scores if s[0] > 0), reverse=True)[:top_k]


def chunk_file(path: Path, size: int = 450) -> list[tuple[str, str]]:
    if size <= 0:
        raise ValueError("Chunk size must be positive")
    text = path.read_text(encoding="utf-8-sig")
    return [
        (f"{path.name} chunk {i}", chunk)
        for i, chunk in enumerate(chunk_text(text, size, min(80, size // 5)), 1)
    ]


def show(index: TfidfIndex, question: str) -> None:
    print(f"\nQ: {question}")
    matches = index.search(question)
    if not matches:
        print("No matching passages.")
    for rank, (score, i) in enumerate(matches, start=1):
        source, text = index.chunks[i]
        print(f"  [{rank}] score={score:.3f}  {source}")
        print(f"      {text}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    query = parser.add_mutually_exclusive_group()
    query.add_argument("question", nargs="?", help="question to search for")
    query.add_argument("--questions", type=Path, help="JSON evaluation questions for --file")
    parser.add_argument("--file", type=Path, help="search this .txt file instead of the sample")
    add_html_option(parser)
    args = parser.parse_args()

    if args.file and args.question is None and not args.questions:
        parser.error("--file requires a question or --questions PATH")
    if args.questions and not args.file:
        parser.error("--questions requires --file PATH")
    if args.question is not None and not args.question.strip():
        parser.error("The question cannot be blank")
    try:
        chunks = chunk_file(args.file) if args.file else SAMPLE_CHUNKS
    except (OSError, UnicodeError) as exc:
        parser.error(str(exc))
    if not chunks:
        parser.error("The document is empty")
    with results(args.html, "tfidf", "TF-IDF Search"):
        run_search(parser, args, chunks)


def run_search(parser, args, chunks):
    index = TfidfIndex(chunks)
    if args.questions:
        def retrieve(question):
            return [(1, chunks[i][1]) for _, i in index.search(question)]

        try:
            evaluate_document(args.questions, retrieve)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return

    if args.question:
        show(index, args.question)
        return

    print("=== Demo queries ===")
    for question, _ in EVAL[:4]:
        show(index, question)

    print("\n=== Evaluation (hit@3) ===")
    hits = 0
    for question, expected in EVAL:
        top = [i for _, i in index.search(question)]
        hit = expected in top
        hits += hit
        print(f"  {'HIT ' if hit else 'MISS'}  expected chunk {expected}, got {top}  |  {question}")
    print(f"\nhit@3 = {hits}/{len(EVAL)} = {hits / len(EVAL):.0%}")


if __name__ == "__main__":
    main()
