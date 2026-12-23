# Khmer Document Agent

Search Khmer and English documents locally and inspect the passages behind a result. TF-IDF Search matches words and character sequences. SEA-LION searches by meaning and returns the source file and page number. The current application retrieves passages. Generating answers with an LLM remains a future milestone.

Run the commands below in PowerShell from the folder containing `app.py`. Python 3.12 is recommended.

## File guide

Start with [TF-IDF Search](#tf-idf-search) to try a text file without installing packages. Use [SEA-LION Search](#sea-lion-search) for PDFs, images or searches by meaning.

### Project layout

```text
khmer-document-agent/
├── app.py                 SEA-LION commands
├── tfidf_search.py        Text search commands
├── dataset_eval.py        Dataset benchmark
├── khmer_agent/           Python implementation
├── tests/                 Automated tests
├── data/                  Documents and local dataset exports
├── eval/                  Questions for document evaluation
├── storage/               Local index and OCR language packs
│   ├── index/
│   └── tessdata/
├── reports/               Created when you use --html
├── requirements.txt       Python dependencies
└── README.md              Setup and usage
```

### Python files

Run the three scripts at the project root. To change how a command works, edit its module in `khmer_agent/`.

| Run | Implementation | Purpose |
| --- | --- | --- |
| [app.py](app.py) | [sea_lion.py](khmer_agent/sea_lion.py) | Run `ingest` to index a document, `query` for one question, [`chat`](#interactive-search) for multiple questions, or `eval` to test one document. |
| [tfidf_search.py](tfidf_search.py) | [tfidf.py](khmer_agent/tfidf.py) | Search a text file, run the built-in demo or check retrieval against your own questions. |
| [dataset_eval.py](dataset_eval.py) | [benchmark.py](khmer_agent/benchmark.py) | Measure TF-IDF retrieval on question–answer pairs from JSONL, CSV or Hugging Face. |

| Shared code and tests | Purpose |
| --- | --- |
| [khmer_agent/__init__.py](khmer_agent/__init__.py) | Defines the project root and local storage folder. |
| [khmer_agent/documents.py](khmer_agent/documents.py) | Reads text, PDFs and images, runs OCR when needed and splits text into overlapping chunks. |
| [khmer_agent/evaluation.py](khmer_agent/evaluation.py) | Checks whether a top-three result contains the expected phrase on the expected page. Both search methods use it. |
| [khmer_agent/results.py](khmer_agent/results.py) | Formats search results and evaluations as local HTML pages with Khmer fonts. |
| [tests/test_retrieval.py](tests/test_retrieval.py) | Checks search, chat, indexing, PDF handling, evaluation and HTML output. Run [the tests](#tests) after changing code. |

### Documents and questions

| File | Purpose |
| --- | --- |
| [data/sample_document.txt](data/sample_document.txt) | Bilingual handout used by the file-based examples. The six demo questions in `khmer_agent/tfidf.py` use their own passages. |
| [eval/questions.example.json](eval/questions.example.json) | Ten Khmer questions about the handout. For your own document, copy this file and update `question`, `expected_page` and `expected_answer_contains` in each entry. Page numbers start at 1. |
| `data/khmer_qa_train.jsonl` | Training split. Use it to experiment with retrieval settings. Running `dataset_eval.py` on it does not train a model. |
| `data/khmer_qa_validation.jsonl` | Validation split. Use it to compare settings during development. |
| `data/khmer_qa_test.jsonl` | Test split used for the [reported benchmark](#evaluation). |

### Setup and generated files

| File or folder | Purpose |
| --- | --- |
| [requirements.txt](requirements.txt) | Lists the Python packages for SEA-LION, PDF reading, OCR and dataset loading. |
| [.vscode/settings.json](.vscode/settings.json) | Sets the VS Code terminal renderer, font fallbacks and line spacing for Khmer. |
| [.gitignore](.gitignore) | Keeps the virtual environment, caches, local dataset exports, OCR packs, index and reports out of Git. |
| `storage/tessdata/khm.traineddata` and `storage/tessdata/eng.traineddata` | Khmer and English language files used by [Tesseract OCR](#scanned-pdfs-and-images). |
| `storage/index/documents.sqlite3` | Database created by `app.py ingest`. It stores passages, source paths, page numbers and embeddings for later searches. |
| `reports/` | Browser results from `--html`. TF-IDF writes `tfidf.html`, SEA-LION writes `query.html`, `chat.html` or `eval.html`, and the dataset benchmark writes `dataset.html`. |
| `.venv/` and `__pycache__/` | The project's Python environment and Python's compiled module cache. Python manages both folders. |

## Reading Khmer results

If Khmer vowels or subscripts appear separated in the VS Code terminal, open a new terminal to pick up the workspace font settings. For a browser view, run these commands from the project folder.

```powershell
python -X utf8 tfidf_search.py --html
Invoke-Item .\reports\tfidf.html
```

You can also append `--html` to a custom search, `app.py query`, `app.py eval` or `dataset_eval.py`. Each command prints a local link and replaces its own previous report. Reports can contain document text. Keep them private and refresh the browser after a new search.

## TF-IDF Search

This path uses only the Python standard library. The first command runs six built-in examples. For a text file, supply either a question or a JSON evaluation file.

```powershell
python -X utf8 tfidf_search.py
python -X utf8 tfidf_search.py --file data/sample_document.txt "តើសិក្ខាសាលាគំរូចាប់ផ្តើមនៅម៉ោងប៉ុន្មាន?"
python -X utf8 tfidf_search.py --file data/sample_document.txt --questions eval/questions.example.json
```

The index combines English words with character sequences of length three and four. A query with no matching features returns no passages.

## SEA-LION Search

If the project already has a configured `.venv`, skip the first two commands.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 app.py ingest data/sample_document.txt
.\.venv\Scripts\python.exe -X utf8 app.py query "តើសិក្ខាសាលាគំរូចាប់ផ្តើមនៅម៉ោងប៉ុន្មាន?"
.\.venv\Scripts\python.exe -X utf8 app.py eval data/sample_document.txt eval/questions.example.json
```

The first model load downloads [SEA-LION-E5-Embedding-600M](https://huggingface.co/aisingapore/SEA-LION-E5-Embedding-600M) into the Hugging Face cache. Allow about 2.3 GB for the model. Once cached, set `$env:HF_HUB_OFFLINE = "1"` in PowerShell to run without network checks.

Both search methods split text into chunks of up to 450 characters with 80 characters of overlap. SEA-LION stores extracted text, paths, page numbers and embeddings in `storage/index/documents.sqlite3`. Keep that file private. Each ingest refreshes the selected path and keeps other documents. Moving a file makes it a new source.

Use `--file data/sample_document.txt` on a query to restrict the search to that document. Use `--top-k 1` to return only the best passage. A positive similarity score does not guarantee relevance. Check the cited passage.

### Interactive search

After indexing a document, start a session from the project folder. This command uses the project's Python directly, so you can skip PowerShell activation.

```powershell
.\.venv\Scripts\python.exe -X utf8 app.py chat --top-k 1
```

Wait for `You:`, type a question such as `Where is ITC?` and press Enter. At the next prompt, try `តើសិក្ខាសាលាគំរូចាប់ផ្តើមនៅម៉ោងប៉ុន្មាន?`. Type `exit` or `quit` to finish.

The model and index load once per session. Each question searches independently and returns cited passages. Restart the session to see documents indexed while it was running.

To restrict the session to the sample handout and read the results in a browser, run this command instead.

```powershell
.\.venv\Scripts\python.exe -X utf8 app.py chat --file data/sample_document.txt --html
```

Open the printed link after your first question. Refresh the page after each new question. Only the latest question and its results are saved in `reports/chat.html`.

## Scanned PDFs and images

The reader extracts a PDF's text layer first. Pages without text and PNG or JPEG images go through local [Tesseract OCR](https://pypi.org/project/tesserocr/). Use `--ocr` to read every PDF page from its image when a text layer is incomplete or garbled.

The Windows wheel includes the engine. If the two language files are missing, install them once from the [Khmer](https://github.com/tesseract-ocr/tessdata_best/blob/main/khm.traineddata) and [English](https://github.com/tesseract-ocr/tessdata_fast/blob/main/eng.traineddata) repositories.

```powershell
New-Item -ItemType Directory -Force -Path storage/tessdata | Out-Null
Invoke-WebRequest -Uri https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/khm.traineddata -OutFile storage/tessdata/khm.traineddata
Invoke-WebRequest -Uri https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata -OutFile storage/tessdata/eng.traineddata
.\.venv\Scripts\python.exe -X utf8 app.py ingest scan.pdf --ocr
```

Replace `scan.pdf` with your own file. If set, `TESSDATA_PREFIX` overrides the project language folder. OCR assumes a single column and may misread Khmer spelling or complex layouts. Compare important names, dates and numbers with the scan.

## Evaluation

The ten Khmer questions in `eval/questions.example.json` refer to the bilingual sample handout, which includes a fictional workshop. A hit requires the expected page and answer phrase together in one of the first three passages. A text file counts as page 1.

Both TF-IDF Search and SEA-LION found the expected passage for **10 of 10** questions. The handout contains just five chunks, so this checks the pipeline and gives little evidence about performance on a larger corpus.

For a larger TF-IDF retrieval benchmark, use a local JSONL or CSV export with a question and answer or context field.

```powershell
python -X utf8 dataset_eval.py --file data/khmer_qa_test.jsonl --index-size 1000 --eval-size 100 --seed 42
python -X utf8 dataset_eval.py --file data/khmer_qa_train.jsonl
```

The script skips incomplete rows, shuffles valid pairs with the specified seed and selects questions whose passages are in the index. The sizes are positive upper bounds. Identical answer passages count as equivalent. Hit@1 and hit@3 measure how often the correct passage is ranked first or in the first three. Mean reciprocal rank (MRR) averages the reciprocal of the correct passage's first rank across all positive matches, with zero for a missing result.

The local test export with the first command above produced **81% hit@1, 91% hit@3 and 0.871 MRR** on 100 questions. These scores measure retrieval on that sample only.

For direct loading, accept the [dataset's access conditions](https://huggingface.co/datasets/kimleang123/khmer_question_answer) and authenticate in your own terminal.

```powershell
.\.venv\Scripts\hf.exe auth login
.\.venv\Scripts\python.exe -X utf8 dataset_eval.py --split test
```

Keep gated data out of version control. Use sample or public documents for demonstrations involving external services.

## Tests

```powershell
.\.venv\Scripts\python.exe -X utf8 -m unittest -v
```

Tests use temporary files and stand-ins for embeddings and OCR. They do not download models. The SEA-LION commands above exercise the actual model.

## Project background

The retrieval workflow was inspired by the [AskPython LangChain RAG tutorial](https://www.askpython.com/python/langchain-rag). This project adds Khmer character-based search, SEA-LION retrieval, local OCR and retrieval evaluation. Future work includes a grounded answer layer, field extraction and optional Khmer speech output.
