"""Local regression tests. No model downloads or network access required."""

import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from khmer_agent import benchmark as dataset_eval
from khmer_agent import documents, results
from khmer_agent import sea_lion as app
from khmer_agent import tfidf as tfidf_search
from khmer_agent.evaluation import evaluate_document

ROOT = Path(__file__).resolve().parents[1]


class SearchTests(unittest.TestCase):
    def test_html_preserves_khmer_and_escapes_document_text(self):
        with TemporaryDirectory() as tmp, patch.object(results, "REPORTS", Path(tmp)):
            path = Path(tmp) / "document.txt"
            path.write_text("រាជធានីភ្នំពេញ <script>1</script>", encoding="utf-8")
            args = ["tfidf_search.py", "--file", str(path), "ភ្នំពេញ", "--html"]
            with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()):
                tfidf_search.main()
            page = (Path(tmp) / "tfidf.html").read_text(encoding="utf-8")
            self.assertIn("រាជធានីភ្នំពេញ &lt;script&gt;", page)
            self.assertNotIn("<script>", page)

    def test_no_unrelated_results(self):
        index = tfidf_search.TfidfIndex([("1", "hello"), ("2", "ភ្នំពេញ")])
        self.assertEqual(index.search("zzzz"), [])
        self.assertEqual(index.search(""), [])
        self.assertEqual([i for _, i in index.search("ភ្នំពេញ")], [1])

    def test_file_requires_its_own_question(self):
        args = ["tfidf_search.py", "--file", str(ROOT / "data/sample_document.txt")]
        with patch.object(sys, "argv", args), redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as caught:
                tfidf_search.main()
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("requires a question", err.getvalue())

    def test_example_questions(self):
        chunks = tfidf_search.chunk_file(ROOT / "data/sample_document.txt")
        index = tfidf_search.TfidfIndex(chunks)
        path = ROOT / "eval/questions.example.json"
        self.assertEqual(len(json.loads(path.read_text(encoding="utf-8"))), 10)
        with redirect_stdout(io.StringIO()):
            score = evaluate_document(path, lambda q: [(1, chunks[i][1]) for _, i in index.search(q)])
            self.assertEqual(score, 1)
            self.assertEqual(evaluate_document(path, lambda q: [(2, t) for _, t in chunks]), 0)

    def test_mrr_includes_below_third_and_misses(self):
        pairs = [("q1", "a"), ("q2", "b"), ("q3", "c"), ("q4", "d")]
        with patch.object(tfidf_search.TfidfIndex, "search",
                          side_effect=[[(1, i) for i in (1, 2, 3, 0)], []]), redirect_stdout(io.StringIO()):
            scores = dataset_eval.evaluate(pairs, 2)
        self.assertEqual(scores, {"hit@1": 0, "hit@3": 0, "MRR": 0.125})

    def test_duplicate_passages_count_as_correct(self):
        pairs = [("city", "city"), ("other", "city")]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(dataset_eval.evaluate(pairs, 1)["hit@1"], 1)

    def test_incomplete_rows(self):
        rows = [{"question": "q", "answer": None}, {"question": "q2", "answers": {"text": ["a"]}}]
        self.assertEqual(dataset_eval.to_pairs(rows), [("q2", "a")])

    def test_invalid_jsonl_reports_the_row(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.jsonl"
            path.write_text('{}\n[1]\n', encoding="utf8")
            with self.assertRaisesRegex(ValueError, "sample.jsonl:2"):
                dataset_eval.rows_from_file(path)

    def test_bad_annotations(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.json"
            for cases in ([], [{}], [{"question": "q", "expected_page": 0, "expected_answer_contains": "a"}]):
                path.write_text(json.dumps(cases), encoding="utf8")
                with self.assertRaises(ValueError):
                    evaluate_document(path, lambda _: [])

    def test_invalid_sizes(self):
        for option in ("--index-size", "--eval-size"):
            for number in ("0", "-1"):
                with patch.object(sys, "argv", ["dataset_eval.py", option, number]), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as caught:
                        dataset_eval.main()
                    self.assertEqual(caught.exception.code, 2)


class DocumentTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(app, "INDEX_DIR", self.root / "index"))

    def test_chunk_overlap_and_limits(self):
        self.assertEqual(app.chunk_text("abcdefghi", 4, 1), ["abcd", "defg", "ghi"])
        self.assertEqual(app.chunk_text("   "), [])
        for size, overlap in ((0, 0), (4, -1), (4, 4), (4, 5)):
            with self.assertRaises(ValueError):
                app.chunk_text("content", size, overlap)

    def test_missing_index(self):
        with self.assertRaisesRegex(ValueError, "ingest"):
            app.query("test")

    def test_chat_reuses_model_and_index(self):
        module = Mock()
        encoder = module.SentenceTransformer.return_value.encode
        encoder.side_effect = [[[1, 0]], [[0, 1]]]
        index = ([("one.txt", 1, "Phnom Penh"), ("one.txt", 2, "សិក្ខាសាលា")], np.eye(2))
        args = ["app.py", "chat", "--file", "one.txt", "--top-k", "1"]
        questions = ["Where is ITC?", "  ", "សិក្ខាសាលានៅឯណា?", " Exit "]
        app._model.cache_clear()
        self.addCleanup(app._model.cache_clear)
        with (
            patch.dict(sys.modules, {"sentence_transformers": module}),
            patch.object(sys, "argv", args),
            patch.object(app, "load_index", return_value=index) as load,
            patch("builtins.input", side_effect=questions),
            redirect_stdout(io.StringIO()) as output,
        ):
            app.main()
        load.assert_called_once_with(Path("one.txt"))
        module.SentenceTransformer.assert_called_once_with(app.EMBEDDING_MODEL)
        self.assertEqual([c.args[0] for c in encoder.call_args_list], [[questions[0]], [questions[2]]])
        self.assertIn("one.txt p.1\nPhnom Penh", output.getvalue())
        self.assertIn("one.txt p.2\nសិក្ខាសាលា", output.getvalue())

    def test_chat_html_shows_latest_question_and_exits_on_eof(self):
        with (
            patch.object(results, "REPORTS", self.root),
            patch.object(app, "load_index"),
            patch.object(app, "_model"),
            patch.object(app, "search", return_value=[]),
            patch("builtins.input", side_effect=["first question", "ភ្នំពេញ?", EOFError]),
            redirect_stdout(io.StringIO()),
        ):
            app.chat(html=True)
        report = (self.root / "chat.html").read_text(encoding="utf8")
        self.assertIn("ភ្នំពេញ?", report)
        self.assertIn("No matching passages.", report)
        self.assertNotIn("first question", report)

    def test_chat_checks_inputs_before_loading_model(self):
        with patch.object(app, "_model") as model:
            with self.assertRaisesRegex(ValueError, "top-k"):
                app.chat(top_k=0)
            with self.assertRaisesRegex(ValueError, "ingest"):
                app.chat()
            model.assert_not_called()

    def test_no_readable_text(self):
        path = self.root / "empty.txt"
        path.write_text("  ", encoding="utf8")
        with patch.object(app, "embed") as embed, self.assertRaisesRegex(ValueError, "No readable text"):
            app.ingest(path)
        embed.assert_not_called()

    def test_refresh_one_file_and_keep_another(self):
        def vectors(texts, prompt_name):
            return np.array([[1, 0] if "apple" in t else [0, 1] for t in texts], dtype="f")

        a, b = self.root / "a.txt", self.root / "b.txt"
        a.write_text("apple", encoding="utf8")
        b.write_text("pear", encoding="utf8")
        with patch.object(app, "embed", vectors), redirect_stdout(io.StringIO()):
            app.ingest(a)
            app.ingest(b)
            a.write_text("new apple", encoding="utf8")
            app.ingest(a)
            index = app.load_index()
            self.assertEqual(len(index[0]), 2)
            self.assertEqual(list(app.search(index, "apple")), [(1.0, str(a), 1, "new apple")])
            self.assertEqual(list(app.search(app.load_index(b), "apple")), [])
            with self.assertRaises(ValueError):
                list(app.search(index, "pear", 0))
            with patch.object(app, "embed", return_value=[]), self.assertRaises(ValueError):
                app.ingest(a)
            self.assertEqual(app.load_index()[0], index[0])

    def test_pdf_text_and_scanned_pages(self):
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        pdf = self.root / "mixed.pdf"
        writer = PdfWriter()
        page = writer.add_blank_page(width=200, height=100)
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
        })
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 20 40 Td (Text layer) Tj ET")
        page.replace_contents(stream)
        writer.add_blank_page(width=200, height=100)
        writer.write(pdf)
        with patch.object(documents, "ocr_page", return_value="scanned") as ocr:
            pages = documents.load_document(pdf)
            self.assertEqual(pages[0][1].strip(), "Text layer")
            self.assertEqual(pages[1], (2, "scanned"))
            self.assertEqual(ocr.call_count, 1)
            self.assertEqual(documents.load_document(pdf, True), [(1, "scanned"), (2, "scanned")])

    def test_ocr_missing_pack(self):
        with patch.dict("os.environ", {"TESSDATA_PREFIX": str(self.root)}):
            documents._ocr_engine.cache_clear()
            with self.assertRaisesRegex(ValueError, "khm.traineddata"):
                documents._ocr_engine()


if __name__ == "__main__":
    unittest.main()
