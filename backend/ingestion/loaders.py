"""General-purpose document loaders for PDF, PPTX, DOCX, and TXT/MD files."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from docx import Document as DocxDocument
from pptx import Presentation
from pypdf import PdfReader

from backend.schemas import RawSection

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".pptx", ".docx", ".txt", ".md"})

_SLIDE_MARKER_RE = re.compile(r"(?<!\d)(\d{1,2})-(\d{1,2})(?!\d)")


def compute_sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256(path: Path) -> str:
    """Return hex SHA-256 digest of a file on disk."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _detect_two_up_pdf_page(width: float, height: float, text: str) -> bool:
    """Heuristically detect portrait 2-slides-per-page handout layouts."""
    if height <= width:
        return False
    matches = _SLIDE_MARKER_RE.findall(text)
    if len(matches) < 2:
        return False
    # Look for two consecutive slide numbers in the same chapter (e.g., 3-11 & 3-12)
    seen: dict[str, set[int]] = {}
    for chap, num_str in matches:
        num = int(num_str)
        if num - 1 in seen.get(chap, set()) or num + 1 in seen.get(chap, set()):
            return True
        seen.setdefault(chap, set()).add(num)
    return False


def load_pdf(path: Path) -> list[RawSection]:
    """Extract text page-by-page from a PDF file."""
    reader = PdfReader(str(path))
    sections: list[RawSection] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        mb = page.mediabox
        width, height = float(mb.width), float(mb.height)
        sections.append(
            RawSection(
                unit_label=f"p{idx:02d}",
                unit_number=idx,
                raw_text=raw_text,
                is_two_up_candidate=_detect_two_up_pdf_page(width, height, raw_text),
            )
        )
    return sections


def load_pptx(path: Path) -> list[RawSection]:
    """Extract text slide-by-slide (including tables) from a PPTX file."""
    prs = Presentation(str(path))
    sections: list[RawSection] = []
    for idx, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.text_frame is not None:
                text = shape.text_frame.text.strip()
                if text:
                    parts.append(text)
            if getattr(shape, "has_table", False) and shape.table is not None:
                for row in shape.table.rows:
                    cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if cells:
                        parts.append(" | ".join(cells))
        sections.append(
            RawSection(
                unit_label=f"s{idx:02d}",
                unit_number=idx,
                raw_text="\n".join(parts),
            )
        )
    return sections


def load_docx(path: Path) -> list[RawSection]:
    """Extract headings, paragraphs, and tables from a DOCX file into logical sections."""
    doc = DocxDocument(str(path))
    sections: list[RawSection] = []
    current_lines: list[str] = []
    sec_idx = 1

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if style_name.startswith("heading") and current_lines:
            sections.append(
                RawSection(
                    unit_label=f"sec{sec_idx:02d}",
                    unit_number=sec_idx,
                    raw_text="\n".join(current_lines),
                )
            )
            sec_idx += 1
            current_lines = [text]
        else:
            current_lines.append(text)

    for table in doc.tables:
        table_lines: list[str] = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                table_lines.append(" | ".join(cells))
        if table_lines:
            current_lines.append("\n".join(table_lines))

    if current_lines:
        sections.append(
            RawSection(
                unit_label=f"sec{sec_idx:02d}",
                unit_number=sec_idx,
                raw_text="\n".join(current_lines),
            )
        )
    return sections


def load_txt(path: Path) -> list[RawSection]:
    """Extract text from a TXT or Markdown file, splitting by markdown headings if present."""
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        content = path.read_text(encoding="latin-1")

    content = content.strip()
    if not content:
        return []

    # Split on markdown headings (# Heading) if present, otherwise keep as single section for chunker
    heading_splits = re.split(r"(?m)^(?=#{1,3}\s+)", content)
    non_empty = [part.strip() for part in heading_splits if part.strip()]

    return [
        RawSection(
            unit_label=f"sec{idx:02d}",
            unit_number=idx,
            raw_text=part,
        )
        for idx, part in enumerate(non_empty, start=1)
    ]


def load_document(path: Path) -> list[RawSection]:
    """Dispatch document loading by file extension."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported types: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    if ext == ".pdf":
        return load_pdf(path)
    if ext == ".pptx":
        return load_pptx(path)
    if ext == ".docx":
        return load_docx(path)
    return load_txt(path)
