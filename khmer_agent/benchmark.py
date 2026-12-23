"""Evaluate TF-IDF Search on kimleang123/khmer_question_answer.

For remote access, accept the dataset conditions on Hugging Face and
run `hf auth login` in your terminal. Local exports work offline.

What it does:
  1. Loads the dataset from Hugging Face, or a local .jsonl/.csv export.
  2. Auto-detects question / answer / context columns.
  3. Indexes the answers (or contexts, if present) with TF-IDF.
  4. Asks sampled questions and reports hit@1, hit@3 and MRR — can the
     search find the correct answer among all the others?

Run:
    pip install datasets
    python dataset_eval.py                  # from Hugging Face
    python dataset_eval.py --file data/khmer_qa_test.jsonl
    python dataset_eval.py --index-size 2000 --eval-size 200
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from .results import add_html_option, results
from .tfidf import TfidfIndex

DATASET_ID = "kimleang123/khmer_question_answer"
QUESTION_KEYS = ("question", "query", "instruction", "q", "input")
ANSWER_KEYS = ("answer", "answers", "response", "output", "a", "target")
CONTEXT_KEYS = ("context", "passage", "document", "text")


def pick(row: dict, keys: tuple[str, ...]) -> str | None:
    lower = {str(k).lower(): v for k, v in row.items()}
    for key in keys:
        value = lower.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, dict):  # SQuAD-style {"text": [...]}
            texts = value.get("text")
            if isinstance(texts, str) and texts.strip():
                return texts.strip()
            if isinstance(texts, list) and texts and isinstance(texts[0], str):
                return texts[0].strip()
    return None


def rows_from_file(path: Path) -> list[dict]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    rows = []
    with path.open(encoding="utf-8-sig") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            rows.append(row)
    return rows


def rows_from_huggingface(split: str | None) -> list[dict]:
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("Install the loader first:  pip install datasets")
    try:
        dataset = load_dataset(DATASET_ID)
    except Exception as error:  # gated, offline, or not logged in
        raise SystemExit(
            "Could not load the dataset. It is gated: accept the conditions "
            f"at https://huggingface.co/datasets/{DATASET_ID} while logged "
            "in, run `hf auth login`, then try again.\n"
            f"Original error: {error}"
        )
    name = split or ("test" if "test" in dataset else list(dataset.keys())[0])
    if name not in dataset:
        raise ValueError(f"Unknown split {name!r}. Available splits: {', '.join(dataset)}")
    print(f"Loaded split '{name}': {len(dataset[name])} rows")
    return [dict(row) for row in dataset[name]]


def to_pairs(rows: list[dict]) -> list[tuple[str, str]]:
    pairs = []
    for row in rows:
        question = pick(row, QUESTION_KEYS)
        passage = pick(row, CONTEXT_KEYS) or pick(row, ANSWER_KEYS)
        if question and passage:
            pairs.append((question, passage))
    if not pairs:
        columns = list(rows[0].keys()) if rows else []
        raise SystemExit(
            f"No question/answer columns recognised. Columns found: {columns}\n"
            "Provide a question and an answer or context field."
        )
    return pairs


def positive_int(value: str) -> int:
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def evaluate(indexed: list[tuple[str, str]], eval_size: int) -> dict[str, float]:
    if not indexed or eval_size <= 0:
        raise ValueError("Both index and evaluation must be nonempty")
    tested = indexed[:eval_size]
    index = TfidfIndex([(f"answer {i}", passage) for i, (_, passage) in enumerate(indexed)])
    hit1 = hit3 = 0
    reciprocal_rank = 0.0
    misses = []
    for question, answer in tested:
        results = index.search(question, top_k=None)
        # Identical passages in different rows are equally valid answers.
        rank = next((r for r, (_, i) in enumerate(results, 1) if indexed[i][1] == answer), None)
        if rank is not None:
            reciprocal_rank += 1 / rank
            hit1 += rank == 1
            hit3 += rank <= 3
        if (rank is None or rank > 3) and len(misses) < 3:
            best = indexed[results[0][1]][1] if results else "(no match)"
            misses.append((question, answer, best))

    n = len(tested)
    print(f"\nIndexed answers : {len(indexed)}")
    print(f"Questions tested: {n}")
    print(f"hit@1 = {hit1}/{n} = {hit1 / n:.1%}")
    print(f"hit@3 = {hit3}/{n} = {hit3 / n:.1%}")
    print(f"MRR   = {reciprocal_rank / n:.3f}")
    for question, expected, got in misses:
        print(f"\nMISS  Q: {question}")
        print(f"  expected: {expected[:160]}")
        print(f"  retrieved: {got[:160]}")
    return {"hit@1": hit1 / n, "hit@3": hit3 / n, "MRR": reciprocal_rank / n}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--file", type=Path, help="local .jsonl/.csv export instead of HF")
    source.add_argument("--split", help="dataset split to use (default: test, else first)")
    parser.add_argument("--index-size", type=positive_int, default=1000, help="maximum answers to index")
    parser.add_argument("--eval-size", type=positive_int, default=100, help="maximum questions to test")
    parser.add_argument("--seed", type=int, default=42)
    add_html_option(parser)
    args = parser.parse_args()

    try:
        rows = rows_from_file(args.file) if args.file else rows_from_huggingface(args.split)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    pairs = to_pairs(rows)
    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    indexed = pairs[: args.index_size]
    with results(args.html, "dataset", "TF-IDF Dataset Evaluation"):
        print(f"Usable question/answer pairs: {len(pairs)}")
        if len(rows) != len(pairs):
            print(f"Skipped {len(rows) - len(pairs)} incomplete rows")
        evaluate(indexed, args.eval_size)


if __name__ == "__main__":
    main()
