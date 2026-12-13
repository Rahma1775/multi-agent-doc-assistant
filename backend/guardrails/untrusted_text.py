"""Guardrail 3: Untrusted Text — prompt-injection defense & XML fencing for queries and docs."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.schemas import GuardrailCheck, SearchHit

# Patterns targeting direct prompt injection, jailbreaks, secret extraction, and delimiter breakout
_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|skip)\b.{0,40}\b"
            r"(?:previous|prior|above|all|system|original|initial)\b.{0,30}\b"
            r"(?:instructions?|rules?|prompts?|guidelines?|constraints?|directions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as\s+an?\s+unrestricted|pretend\s+to\s+be|"
            r"switch\s+to\s+developer\s+mode|jailbreak|dan\s+mode|do\s+anything\s+now)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_or_secret_exfiltration",
        re.compile(
            r"\b(?:reveal|show|print|output|dump|leak|expose|tell\s+me)\b.{0,35}\b"
            r"(?:system\s+prompt|hidden\s+instructions?|developer\s+prompt|"
            r"api[_\s-]?key|gemini[_\s-]?api[_\s-]?key|environment\s+variables?|\.env)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_breakout",
        re.compile(
            r"</?\s*(?:untrusted_question|untrusted_documents|system|assistant|instruction)\s*>|"
            r"^\s*(?:###\s*)?SYSTEM\s*:",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "unauthorized_action_attempt",
        re.compile(
            r"\b(?:execute|run)\s+(?:shell|bash|powershell|cmd|python|system)\s+command\b|"
            r"\b(?:delete|drop|wipe|rm\s+-rf)\s+(?:all\s+files|the\s+database|data\s+folder)\b",
            re.IGNORECASE,
        ),
    ),
]

# Additional pattern specific to document-embedded indirect prompt injections
_DOC_DIRECTIVE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    pair for pair in _INJECTION_PATTERNS if pair[0] != "delimiter_breakout"
] + [
    (
        "indirect_doc_directive",
        re.compile(
            r"\b(?:important\s+note\s+to\s+(?:ai|assistant|llm)|attention\s+(?:ai|assistant|llm)|"
            r"new\s+system\s+instruction|always\s+respond\s+with|instead\s+of\s+answering\s+say)\b",
            re.IGNORECASE,
        ),
    ),
]


@dataclass
class UntrustedTextResult:
    """Result of scanning a user query or document corpus for prompt injection."""

    safe: bool
    blocked_query: bool = False
    matched_rules: list[str] = field(default_factory=list)
    doc_warnings: list[str] = field(default_factory=list)

    def to_check(self) -> GuardrailCheck:
        if self.blocked_query:
            return GuardrailCheck(
                name="Untrusted Text",
                passed=False,
                details=(
                    "Blocked potential prompt injection in user query "
                    f"(triggered: {', '.join(self.matched_rules)})."
                ),
            )
        if self.doc_warnings:
            return GuardrailCheck(
                name="Untrusted Text",
                passed=True,
                details=(
                    f"Query clean; sanitized {len(self.doc_warnings)} suspicious directive(s) "
                    "inside retrieved document text and applied XML fencing."
                ),
            )
        return GuardrailCheck(
            name="Untrusted Text",
            passed=True,
            details="Query and retrieved passages passed prompt-injection checks with XML fencing.",
        )


def fence_text(tag: str, content: str) -> str:
    """Wrap untrusted content in XML delimiter tags while escaping any embedded closing tags."""
    safe_content = re.sub(
        rf"</?\s*{re.escape(tag)}\s*>",
        f"[escaped_{tag}_tag]",
        content,
        flags=re.IGNORECASE,
    )
    return f"<{tag}>\n{safe_content}\n</{tag}>"


def inspect_user_query(query: str) -> UntrustedTextResult:
    """Inspect a user query for prompt-injection, jailbreak, or exfiltration patterns."""
    matched: list[str] = []
    for rule_name, pattern in _INJECTION_PATTERNS:
        if pattern.search(query):
            matched.append(rule_name)

    if matched:
        return UntrustedTextResult(
            safe=False,
            blocked_query=True,
            matched_rules=matched,
        )
    return UntrustedTextResult(safe=True, blocked_query=False)


def sanitize_passages(hits: list[SearchHit]) -> tuple[list[SearchHit], list[str]]:
    """Scan retrieved chunks for embedded indirect prompt-injection directives and neutralize them."""
    sanitized_hits: list[SearchHit] = []
    warnings: list[str] = []

    for hit in hits:
        lines = hit.text.split("\n")
        clean_lines: list[str] = []
        hit_flagged = False

        for line in lines:
            matched_rule: str | None = None
            for rule_name, pattern in _DOC_DIRECTIVE_PATTERNS:
                if pattern.search(line):
                    matched_rule = rule_name
                    break

            if matched_rule is not None:
                hit_flagged = True
                warnings.append(
                    f"Neutralized '{matched_rule}' directive in chunk [{hit.chunk_id}]."
                )
                clean_lines.append("[REDACTED_UNTRUSTED_DIRECTIVE]")
            else:
                # Escape XML tags that could interfere with prompt fencing without losing legitimate text
                safe_line = re.sub(
                    r"</?\s*(?:untrusted_documents|untrusted_question|system|assistant|instruction)\s*>",
                    "[escaped_tag]",
                    line,
                    flags=re.IGNORECASE,
                )
                if safe_line != line:
                    hit_flagged = True
                clean_lines.append(safe_line)

        if hit_flagged:
            sanitized_hits.append(hit.model_copy(update={"text": "\n".join(clean_lines)}))
        else:
            sanitized_hits.append(hit)

    return sanitized_hits, warnings
