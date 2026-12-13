"""General-purpose text cleaner for PDF/slide/document extraction artifacts."""

from __future__ import annotations

import re
import unicodedata

# Private-use / Wingdings / Symbol bullet glyphs commonly emitted by PDF slides
_BULLET_GLYPHS_RE = re.compile(r"[\uf06e\uf0a7\uf0b7\uf071\uf0d8\uf0fc\u25a0\u25aa\u25cf\u2022§]+")
# Stray single-letter bullet artifacts at start of lines (e.g., "n Founded by Saaty...", "qGoal...")
_LINE_STRAY_BULLET_RE = re.compile(r"(?m)^[ \t]*([nq])(?:[ \t]+(?=[A-Z0-9(\"'•-])|(?=[A-Z][a-z]{2,}))")
# Insert missing space between slide marker and glued heading word (e.g., "3-1Lecture" -> "3-1 Lecture")
_SLIDE_GLUED_RE = re.compile(r"(?<!\d)(\d{1,2}-\d{1,2})([A-Z][a-z])")
# Broken 'fi' ligature rendered as ® inside words (e.g., "certi®cates" -> "certificates")
_FI_LIGATURE_RE = re.compile(r"(?<=[A-Za-z])®(?=[A-Za-z])")
# Symbol-font inequality artifacts in LP/math expressions
_MATH_LE_RE = re.compile(r"(?<=[A-Za-z0-9)\s])£(?=\s*[+-]?\d|[A-Za-z(])")
_MATH_GE_RE = re.compile(r"(?<=\s)³(?=\s*[+-]?\d|[A-Za-z(])")
_MATH_ARROW_RE = re.compile(r"(?<=\s)è(?=\s)")
# Collapse horizontal whitespace while preserving line breaks
_HORIZONTAL_WS_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_text(raw: str) -> str:
    """Normalize extracted document text without altering factual content.

    Handles common PDF extraction flaws observed in academic/business documents:
    - Unicode replacement chars (\\ufffd) and null bytes used as spaces
    - Private-use bullet characters and stray 'n '/'q ' slide bullets
    - Broken 'fi' ligatures (® -> fi) and Symbol-font math operators (£ -> <=, ³ -> >=, è -> =>)
    - Smart punctuation and erratic spacing/newlines
    """
    if not raw:
        return ""

    text = unicodedata.normalize("NFC", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Replace \ufffd and \x00 and non-breaking spaces with regular spaces
    text = text.replace("\ufffd", " ").replace("\x00", " ").replace("\xa0", " ")

    # Normalize smart quotes and dashes
    text = (
        text.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2026", "...")
    )

    # Repair ligatures and Symbol-font math glyphs
    text = _FI_LIGATURE_RE.sub("fi", text)
    text = _MATH_LE_RE.sub(" <= ", text)
    text = _MATH_GE_RE.sub(" >= ", text)
    text = _MATH_ARROW_RE.sub(" => ", text)

    # Normalize bullet symbols and glued slide headers
    text = _SLIDE_GLUED_RE.sub(r"\1 \2", text)
    text = _BULLET_GLYPHS_RE.sub(" - ", text)
    text = _LINE_STRAY_BULLET_RE.sub("- ", text)

    # Clean whitespace line by line
    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        line = _HORIZONTAL_WS_RE.sub(" ", line).strip()
        # Clean stray space before punctuation caused by \ufffd replacements
        line = re.sub(r"\s+([,.;:!?])", r"\1", line)
        # Normalize leading dash spacing
        line = re.sub(r"^-\s*-\s*", "- ", line)
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()
