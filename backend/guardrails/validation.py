"""Guardrail 2: Validation — verifies non-empty output, word limits, and valid [id] citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.ingestion.store import DocumentStore
from backend.schemas import GuardrailCheck

_CITATION_TOKEN_RE = re.compile(r"\[([A-Za-z0-9_.:-]+(?:\s*,\s*[A-Za-z0-9_.:-]+)*)\]")


def extract_citation_ids(text: str) -> list[str]:
    """Extract unique [id] citation IDs in order of first appearance (supports [id1, id2])."""
    seen: set[str] = set()
    ordered: list[str] = []
    for group in _CITATION_TOKEN_RE.findall(text):
        for part in group.split(","):
            cid = part.strip()
            if cid and cid not in seen:
                seen.add(cid)
                ordered.append(cid)
    return ordered


def count_prose_words(text: str) -> int:
    """Count prose words across Latin, Arabic, and Unicode scripts (excluding [id] tags)."""
    without_citations = _CITATION_TOKEN_RE.sub(" ", text)
    return len(re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", without_citations, flags=re.UNICODE))


@dataclass
class ValidationResult:
    """Detailed outcome of deterministic output validation."""

    passed: bool
    word_count: int
    valid_citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    def to_check(self) -> GuardrailCheck:
        if self.passed:
            cit_info = (
                f"{len(self.valid_citations)} valid citation(s)"
                if self.valid_citations
                else "NOT FOUND response"
            )
            return GuardrailCheck(
                name="Validation",
                passed=True,
                details=f"Valid single paragraph ({self.word_count} words, {cit_info}).",
            )
        return GuardrailCheck(
            name="Validation",
            passed=False,
            details="; ".join(self.issues),
        )


def validate_output(
    text: str,
    allowed_chunk_ids: set[str],
    store: DocumentStore | None = None,
    max_words: int = 80,
    min_words: int = 5,
    is_not_found: bool = False,
) -> ValidationResult:
    """Verify non-empty output, single-paragraph word limits, and valid [id] citations."""
    cleaned = (text or "").strip()
    issues: list[str] = []

    if not cleaned:
        return ValidationResult(
            passed=False,
            word_count=0,
            issues=["Output is empty."],
        )

    word_count = count_prose_words(cleaned)

    if is_not_found:
        if word_count > max_words:
            issues.append(f"NOT FOUND explanation too long ({word_count} > {max_words} words).")
        return ValidationResult(
            passed=len(issues) == 0,
            word_count=word_count,
            issues=issues,
        )

    # Single paragraph check (reject multi-paragraph or bulleted list responses)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    if len(paragraphs) > 1:
        issues.append(f"Expected ONE paragraph, but found {len(paragraphs)} paragraphs.")
    if re.search(r"(?m)^\s*[-*•]\s+", cleaned):
        issues.append("Output must be a single prose paragraph, not a bulleted list.")

    # Word count bounds
    if word_count < min_words:
        issues.append(f"Output too short ({word_count} < {min_words} words).")
    if word_count > max_words:
        issues.append(f"Output exceeds word limit ({word_count} > {max_words} words).")

    # Citation presence and verification against both retrieved set and indexed store
    cited_ids = extract_citation_ids(cleaned)
    valid_citations: list[str] = []
    invalid_citations: list[str] = []

    for cid in cited_ids:
        in_retrieved = cid in allowed_chunk_ids
        in_store = True if store is None else store.has_chunk(cid)
        if in_retrieved and in_store:
            valid_citations.append(cid)
        else:
            invalid_citations.append(cid)

    if not cited_ids:
        issues.append("Output contains no [id] citations.")
    if invalid_citations:
        issues.append(
            f"Output contains invalid or unretrieved citation ID(s): {', '.join(invalid_citations)}."
        )

    return ValidationResult(
        passed=len(issues) == 0,
        word_count=word_count,
        valid_citations=valid_citations,
        invalid_citations=invalid_citations,
        issues=issues,
    )
