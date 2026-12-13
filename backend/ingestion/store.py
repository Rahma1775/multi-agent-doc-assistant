"""Unified DocumentStore for preloaded data/ files and dynamic uploads with SHA-256 dedup."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from backend.config import Settings, get_settings
from backend.ingestion.chunker import chunk_sections, make_doc_id
from backend.ingestion.loaders import (
    SUPPORTED_EXTENSIONS,
    compute_sha256,
    compute_sha256_bytes,
    load_document,
)
from backend.schemas import DocumentChunk, DocumentInfo, DocumentSource, ScopeType

logger = logging.getLogger(__name__)


def _sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe filesystem characters while preserving Unicode names."""
    base = Path(filename).name
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", base).strip()
    return safe or "uploaded_document.txt"


class DocumentStore:
    """In-memory indexed store backed by data/ (default) and uploads/ (dynamic)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._documents: dict[str, DocumentInfo] = {}
        self._doc_paths: dict[str, Path] = {}
        self._sha256_to_doc_id: dict[str, str] = {}
        self._chunks_by_doc: dict[str, list[DocumentChunk]] = {}
        self._chunk_lookup: dict[str, DocumentChunk] = {}
        self._version: int = 0

    @property
    def version(self) -> int:
        """Monotonic version incremented whenever indexed documents change."""
        return self._version

    def load_directories(self) -> dict[str, int]:
        """Scan and index both default data/ and persisted uploads/ directories."""
        stats = {"indexed": 0, "duplicates_skipped": 0, "errors": 0}
        for directory, source in (
            (self.settings.data_path, "default"),
            (self.settings.uploads_path, "uploaded"),
        ):
            if not directory.exists():
                continue
            for path in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
                if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                try:
                    _, is_dup = self.ingest_file(path, source=source)  # type: ignore[arg-type]
                    if is_dup:
                        stats["duplicates_skipped"] += 1
                    else:
                        stats["indexed"] += 1
                except Exception as exc:
                    logger.warning("Failed to ingest %s: %s", path.name, exc)
                    stats["errors"] += 1
        return stats

    def ingest_file(self, path: Path, source: DocumentSource = "default") -> tuple[DocumentInfo, bool]:
        """Ingest a file from disk. Returns (DocumentInfo, was_duplicate)."""
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}"
            )

        sha256 = compute_sha256(path)
        if sha256 in self._sha256_to_doc_id:
            existing_id = self._sha256_to_doc_id[sha256]
            logger.info("Skipping duplicate file %s (matches %s)", path.name, existing_id)
            return self._documents[existing_id], True

        sections = load_document(path)
        doc_id = make_doc_id(path.name, set(self._documents.keys()))
        chunks = chunk_sections(
            sections=sections,
            doc_id=doc_id,
            filename=path.name,
            source=source,
            target_words=self.settings.target_chunk_words,
            overlap_words=self.settings.chunk_overlap_words,
            min_chars=self.settings.min_chunk_chars,
        )
        if not chunks:
            raise ValueError(
                f"No extractable text found in '{path.name}' (0 chunks extracted). "
                "If this is a scanned/image-only PDF, please run OCR first or upload a "
                "text-searchable PDF, PPTX, DOCX, or TXT file."
            )

        doc_info = DocumentInfo(
            doc_id=doc_id,
            filename=path.name,
            file_type=ext.lstrip("."),
            source=source,
            sha256=sha256,
            size_bytes=path.stat().st_size,
            num_units=len(sections),
            num_chunks=len(chunks),
            total_chars=sum(len(c.text) for c in chunks),
        )

        self._documents[doc_id] = doc_info
        self._doc_paths[doc_id] = path
        self._sha256_to_doc_id[sha256] = doc_id
        self._chunks_by_doc[doc_id] = chunks
        for chunk in chunks:
            self._chunk_lookup[chunk.chunk_id] = chunk
        self._version += 1
        return doc_info, False

    def ingest_bytes(
        self,
        filename: str,
        content: bytes,
        source: DocumentSource = "uploaded",
    ) -> tuple[DocumentInfo, bool]:
        """Persist uploaded bytes into uploads/ (unless duplicate) and index them."""
        safe_name = _sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}"
            )
        if not content:
            raise ValueError("Uploaded file is empty.")

        sha256 = compute_sha256_bytes(content)
        if sha256 in self._sha256_to_doc_id:
            existing_id = self._sha256_to_doc_id[sha256]
            return self._documents[existing_id], True

        uploads_dir = self.settings.uploads_path
        uploads_dir.mkdir(parents=True, exist_ok=True)
        dest = uploads_dir / safe_name
        if dest.exists():
            stem, suffix = dest.stem, dest.suffix
            counter = 2
            while (uploads_dir / f"{stem}_{counter}{suffix}").exists():
                counter += 1
            dest = uploads_dir / f"{stem}_{counter}{suffix}"

        dest.write_bytes(content)
        try:
            return self.ingest_file(dest, source=source)
        except Exception:
            dest.unlink(missing_ok=True)
            raise

    def delete_document(self, doc_id: str, allow_delete_default: bool = False) -> bool:
        """Remove a document from the index (and disk for uploaded files)."""
        info = self._documents.get(doc_id)
        if not info:
            return False
        if info.source == "default" and not allow_delete_default:
            raise PermissionError("Default data/ documents cannot be deleted via API.")

        path = self._doc_paths.pop(doc_id, None)
        if info.source == "uploaded" and path is not None:
            path.unlink(missing_ok=True)

        self._documents.pop(doc_id, None)
        self._sha256_to_doc_id.pop(info.sha256, None)
        old_chunks = self._chunks_by_doc.pop(doc_id, [])
        for c in old_chunks:
            self._chunk_lookup.pop(c.chunk_id, None)
        self._version += 1
        return True

    def list_documents(self, source: DocumentSource | None = None) -> list[DocumentInfo]:
        """Return indexed documents, optionally filtered by source."""
        docs = list(self._documents.values())
        if source is not None:
            docs = [d for d in docs if d.source == source]
        return docs

    def get_chunks(
        self,
        scope: ScopeType = "all",
        doc_ids: list[str] | None = None,
    ) -> list[DocumentChunk]:
        """Return all chunks matching the requested scope and/or explicit doc_ids."""
        allowed_ids = set(doc_ids) if doc_ids else None
        result: list[DocumentChunk] = []
        for doc_id, doc_info in self._documents.items():
            if scope != "all" and doc_info.source != scope:
                continue
            if allowed_ids is not None and doc_id not in allowed_ids:
                continue
            result.extend(self._chunks_by_doc.get(doc_id, []))
        return result

    def get_chunk_by_id(self, chunk_id: str) -> DocumentChunk | None:
        """Look up a single chunk by its exact citation ID."""
        return self._chunk_lookup.get(chunk_id)

    def has_chunk(self, chunk_id: str) -> bool:
        """Check whether a citation ID exists in the store."""
        return chunk_id in self._chunk_lookup
