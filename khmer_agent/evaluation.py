"""Check top-three passages against page and answer annotations."""

import json
from collections.abc import Callable, Iterable
from itertools import islice
from pathlib import Path


def evaluate_document(path: Path, retrieve: Callable[[str], Iterable[tuple[int, str]]]) -> float:
    cases = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("Expected a nonempty JSON list of questions")
    hits = 0
    for number, case in enumerate(cases, 1):
        if not isinstance(case, dict):
            raise ValueError(f"Expected an object for question {number}")
        question = case.get("question")
        page = case.get("expected_page")
        answer = case.get("expected_answer_contains")
        if (type(page) is not int or page < 1
                or not all(isinstance(s, str) and s.strip() for s in (question, answer))):
            raise ValueError(f"Invalid question, expected_page or expected_answer_contains at item {number}")
        expected = " ".join(answer.split()).casefold()
        hit = any(
            p == page and expected in " ".join(text.split()).casefold()
            for p, text in islice(retrieve(question), 3)
        )
        hits += hit
        print(f"{'HIT ' if hit else 'MISS'}  {question}")
    print(f"hit@3 = {hits}/{len(cases)} = {hits / len(cases):.1%}")
    return hits / len(cases)
