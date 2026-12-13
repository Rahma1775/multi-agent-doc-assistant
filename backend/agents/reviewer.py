"""Agent 3: Reviewer — verifies every claim and [id] citation against Researcher notes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from backend.agents.llm_client import LLMClientProtocol
from backend.guardrails.untrusted_text import fence_text

REVIEWER_SYSTEM_PROMPT = """You are the Reviewer agent in a strict anti-hallucination verification loop.

Your job is to audit <writer_draft> strictly against <researcher_notes> and the allowed citation IDs.

CHECK EVERY ITEM:
1. Grounding: Is EVERY factual claim in <writer_draft> explicitly supported by <researcher_notes>? Flag ANY unsupported claim or outside knowledge.
2. Citations: Does every factual claim include an exact [id] tag that exists in <allowed_citation_ids> and matches the supporting bullet in <researcher_notes>?
3. Format & Length: Is <writer_draft> ONE single prose paragraph (no bullets, no extra paragraphs) within the word limit?

OUTPUT FORMAT (STRICT):
- If ALL checks pass, reply with EXACTLY one word:
APPROVED
- Otherwise, reply starting with:
REVISE:
followed by concise bullet points listing the exact problems the Writer must fix."""


@dataclass
class ReviewResult:
    """Structured verdict from the Reviewer agent."""

    approved: bool
    feedback: str
    raw_output: str


class ReviewerAgent:
    """Audits Writer drafts for grounding, citation accuracy, and conciseness."""

    def __init__(self, llm: LLMClientProtocol) -> None:
        self.llm = llm

    def run(
        self,
        question: str,
        researcher_notes: str,
        draft: str,
        allowed_chunk_ids: list[str],
        max_words: int = 80,
        deterministic_issues: list[str] | None = None,
        on_llm_call: Callable[[str], None] | None = None,
    ) -> ReviewResult:
        """Review the draft and return APPROVED or an explicit revision checklist."""
        allowed_str = ", ".join(f"[{cid}]" for cid in allowed_chunk_ids)
        prompt_parts = [
            fence_text("untrusted_question", question.strip()),
            fence_text("researcher_notes", researcher_notes.strip()),
            f"<allowed_citation_ids>{allowed_str}</allowed_citation_ids>",
            f"MAX PROSE WORDS: {max_words}",
            fence_text("writer_draft", draft.strip()),
        ]
        if deterministic_issues:
            det_text = "\n".join(f"- {issue}" for issue in deterministic_issues)
            prompt_parts.append(
                f"<automated_validation_issues>\n{det_text}\n</automated_validation_issues>\n"
                "Because automated validation already detected issues above, you MUST reply REVISE: "
                "and include those fixes plus any grounding issues you find."
            )

        if on_llm_call:
            on_llm_call("Reviewer audit")

        raw = self.llm.generate(
            system_prompt=REVIEWER_SYSTEM_PROMPT,
            user_prompt="\n\n".join(prompt_parts),
            temperature=0.0,
        ).strip()

        first_line = raw.splitlines()[0].strip().upper() if raw else ""
        llm_approved = first_line == "APPROVED" or first_line.startswith("APPROVED.")

        # Enforce deterministic validation: never allow approval if objective checks failed
        if deterministic_issues:
            combined_lines = [f"- {issue}" for issue in deterministic_issues]
            if not llm_approved and raw:
                combined_lines.append(raw)
            feedback = "REVISE:\n" + "\n".join(combined_lines)
            return ReviewResult(approved=False, feedback=feedback, raw_output=raw)

        if llm_approved:
            return ReviewResult(approved=True, feedback="APPROVED", raw_output=raw)

        feedback = raw if raw else "REVISE:\n- Draft was not approved; tighten grounding and citations."
        return ReviewResult(approved=False, feedback=feedback, raw_output=raw)
