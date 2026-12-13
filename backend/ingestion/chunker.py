"""Structure-aware chunker with 2-up slide splitting and deterministic [id] generation."""

from __future__ import annotations

import re

from backend.ingestion.cleaner import clean_text
from backend.schemas import DocumentChunk, DocumentSource, RawSection

# Matches chapter-slide markers like "3-12" or "7-81"
_SLIDE_MARKER_RE = re.compile(r"(?<!\d)(\d{1,2})-(\d{1,2})(?!\d)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def make_doc_id(filename: str, existing_ids: set[str] | None = None) -> str:
    """Create a short, deterministic, citation-friendly document identifier."""
    stem = filename.rsplit(".", 1)[0]
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_").upper()
    if not cleaned:
        cleaned = "DOC"
    # Keep citation IDs compact (max 16 chars)
    base = cleaned[:16].rstrip("_") or "DOC"
    existing = existing_ids or set()
    if base not in existing:
        return base
    suffix = 2
    while f"{base[:13]}_{suffix}" in existing:
        suffix += 1
    return f"{base[:13]}_{suffix}"


def _split_two_up_slides(cleaned_text: str) -> list[tuple[str | None, str]]:
    """Split a 2-slides-per-page handout page into individual slide blocks.

    Looks for two consecutive chapter-slide markers (e.g., 3-11 and 3-12) and
    splits cleanly at the second marker. Falls back to returning the full page
    if consecutive markers cannot be cleanly separated.
    """
    matches = list(_SLIDE_MARKER_RE.finditer(cleaned_text))
    if len(matches) < 2:
        return [(None, cleaned_text)]

    # Find the earliest pair (m1, m2) with same chapter and m2_num == m1_num + 1
    split_pair: tuple[re.Match[str], re.Match[str]] | None = None
    for i, m1 in enumerate(matches):
        chap1, num1 = m1.group(1), int(m1.group(2))
        for m2 in matches[i + 1 :]:
            chap2, num2 = m2.group(1), int(m2.group(2))
            if chap1 == chap2 and num2 == num1 + 1:
                split_pair = (m1, m2)
                break
        if split_pair:
            break

    if not split_pair:
        return [(None, cleaned_text)]

    m1, m2 = split_pair
    ref1 = f"{m1.group(1)}-{m1.group(2)}"
    ref2 = f"{m2.group(1)}-{m2.group(2)}"

    # Determine whether slide markers sit at the top or bottom of each slide.
    # If m1 is near the start (<25% of text), markers act as headers -> split right before m2.
    # Otherwise markers act as footers -> split right after m1.
    text_len = max(len(cleaned_text), 1)
    if m1.start() / text_len < 0.30:
        cut = m2.start()
        part1 = cleaned_text[:cut].strip()
        part2 = cleaned_text[cut:].strip()
    else:
        cut = m1.end()
        part1 = cleaned_text[:cut].strip()
        part2 = cleaned_text[cut:].strip()

    if len(part1) >= 35 and len(part2) >= 35:
        return [(ref1, part1), (ref2, part2)]
    return [(ref1, cleaned_text)]


def _window_split_text(
    text: str,
    target_words: int = 200,
    overlap_words: int = 30,
) -> list[str]:
    """Split long text on sentence/line boundaries into overlapping word windows."""
    words = text.split()
    if len(words) <= target_words:
        return [text.strip()]

    segments = [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(text) if seg.strip()]
    if not segments:
        return [text.strip()]

    chunks: list[str] = []
    current_segs: list[str] = []
    current_words = 0

    for seg in segments:
        seg_words = len(seg.split())
        # Handle unusually long single segment without sentence punctuation
        if seg_words > target_words:
            if current_segs:
                chunks.append(" ".join(current_segs).strip())
                current_segs = []
                current_words = 0
            seg_tokens = seg.split()
            step = max(target_words - overlap_words, 1)
            for start in range(0, len(seg_tokens), step):
                window = " ".join(seg_tokens[start : start + target_words]).strip()
                if window:
                    chunks.append(window)
                if start + target_words >= len(seg_tokens):
                    break
            continue

        if current_words + seg_words > target_words and current_segs:
            chunks.append(" ".join(current_segs).strip())
            # Build overlap tail from previous chunk's trailing segments
            overlap_segs: list[str] = []
            overlap_count = 0
            for prev_seg in reversed(current_segs):
                prev_len = len(prev_seg.split())
                if overlap_count + prev_len > overlap_words and overlap_segs:
                    break
                overlap_segs.insert(0, prev_seg)
                overlap_count += prev_len
            current_segs = overlap_segs + [seg]
            current_words = overlap_count + seg_words
        else:
            current_segs.append(seg)
            current_words += seg_words

    if current_segs:
        final_chunk = " ".join(current_segs).strip()
        if final_chunk and (not chunks or final_chunk != chunks[-1]):
            chunks.append(final_chunk)

    return chunks


def chunk_sections(
    sections: list[RawSection],
    doc_id: str,
    filename: str,
    source: DocumentSource,
    target_words: int = 200,
    overlap_words: int = 30,
    min_chars: int = 40,
) -> list[DocumentChunk]:
    """Clean and chunk extracted document sections with deterministic citation IDs."""
    chunks: list[DocumentChunk] = []

    for section in sections:
        cleaned = clean_text(section.raw_text)
        if not cleaned:
            continue

        sub_blocks: list[tuple[str | None, str]]
        if section.is_two_up_candidate:
            sub_blocks = _split_two_up_slides(cleaned)
        else:
            sub_blocks = [(None, cleaned)]

        unit_chunk_idx = 0
        for slide_ref, block_text in sub_blocks:
            pieces = _window_split_text(
                block_text,
                target_words=target_words,
                overlap_words=overlap_words,
            )
            for piece in pieces:
                if len(piece) < min_chars:
                    continue
                unit_chunk_idx += 1
                chunk_id = f"{doc_id}-{section.unit_label}-c{unit_chunk_idx}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        filename=filename,
                        source=source,
                        unit_label=section.unit_label,
                        chunk_index=unit_chunk_idx,
                        slide_ref=slide_ref,
                        text=piece,
                        word_count=len(piece.split()),
                    )
                )

    # Edge case: very short uploaded file (e.g. short TXT note < min_chars)
    if not chunks:
        joined = clean_text("\n".join(s.raw_text for s in sections))
        if joined:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}-{sections[0].unit_label}-c1",
                    doc_id=doc_id,
                    filename=filename,
                    source=source,
                    unit_label=sections[0].unit_label,
                    chunk_index=1,
                    slide_ref=None,
                    text=joined,
                    word_count=len(joined.split()),
                )
            )

    return chunks
