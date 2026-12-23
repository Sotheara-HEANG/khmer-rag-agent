"""Local UTF-8 text, PDF and OCR readers. Page numbers start at one."""

import os
from functools import lru_cache
from pathlib import Path

from . import STORAGE

TESSDATA = STORAGE / "tessdata"


def chunk_text(text: str, size: int = 450, overlap: int = 80) -> list[str]:
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < chunk size")
    text = " ".join(text.split())
    chunks = []
    for start in range(0, len(text), size - overlap):
        chunks.append(text[start : start + size])
        if start + size >= len(text):
            break
    return chunks


@lru_cache(maxsize=1)
def _ocr_engine():
    from tesserocr import PSM, PyTessBaseAPI

    directory = Path(os.environ.get("TESSDATA_PREFIX", TESSDATA))
    for lang in ("khm", "eng"):
        if not (directory / f"{lang}.traineddata").is_file():
            raise ValueError(f"Missing {lang}.traineddata in {directory}. See README.md for OCR setup.")
    return PyTessBaseAPI(path=str(directory), lang="khm+eng", psm=PSM.SINGLE_COLUMN)


def ocr_page(image) -> str:
    engine = _ocr_engine()
    engine.SetImage(image.convert("RGB"))
    return engine.GetUTF8Text().strip()


def _pdf_pages(path: Path, force_ocr: bool) -> list[tuple[int, str]]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    pages = []
    try:
        with path.open("rb") as stream:
            reader = PdfReader(stream)
            for number, page in enumerate(reader.pages, 1):
                text = "" if force_ocr else (page.extract_text() or "")
                pages.append((number, text))
    except PdfReadError as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc

    missing = [number for number, text in pages if not text.strip()]
    if missing:
        import pypdfium2 as pdfium

        with pdfium.PdfDocument(path) as pdf:
            for number in missing:
                page = pdf[number - 1]
                try:
                    # Limit memory use when a PDF specifies an unusually large page.
                    scale = min(300 / 72, 4096 / max(page.get_size()))
                    bitmap = page.render(scale=scale)
                    try:
                        pages[number - 1] = (number, ocr_page(bitmap.to_pil()))
                    finally:
                        bitmap.close()
                finally:
                    page.close()
    return pages


def load_document(path: Path, force_ocr: bool = False) -> list[tuple[int, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _pdf_pages(path, force_ocr)
    if suffix in {".jpg", ".jpeg", ".png"}:
        from PIL import Image, ImageOps

        with Image.open(path) as image:
            return [(1, ocr_page(ImageOps.exif_transpose(image)))]
    if suffix != ".txt":
        raise ValueError("Supported documents: .txt, .pdf, .png, .jpg and .jpeg")
    if force_ocr:
        raise ValueError("--ocr applies to PDFs and images only")
    return [(1, path.read_text(encoding="utf-8-sig"))]
