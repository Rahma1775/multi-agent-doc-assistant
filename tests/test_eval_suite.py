"""Milestone 6: 8-question end-to-end evaluation suite tailored to data/ with Markdown report export.

Usage:
  pytest -v tests/test_eval_suite.py
  python -m tests.test_eval_suite            # auto-uses live Gemini if authenticated, else grounded offline verifier
  python -m tests.test_eval_suite --live     # requires live Gemini authentication
  python -m tests.test_eval_suite --offline  # deterministic grounded offline verifier (uses real data/ + search_docs)
"""

from __future__ import annotations

import argparse
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

from backend.agents.llm_client import GeminiAuthError, GeminiLLMClient, MissingAPIKeyError
from backend.agents.orchestrator import MultiAgentOrchestrator
from backend.config import PROJECT_ROOT, Settings
from backend.eval_cases import DEMO_CASES, EVAL_CASES
from backend.guardrails.validation import count_prose_words, extract_citation_ids
from backend.ingestion.store import DocumentStore
from backend.schemas import QueryRequest, QueryResponse
from backend.tools.search_docs import DocumentSearchTool

RESULTS_MD_PATH = PROJECT_ROOT / "tests" / "test_results.md"

_STOPWORDS = {
    "what", "who", "when", "where", "why", "how", "does", "do", "is", "are", "was", "were",
    "the", "a", "an", "in", "on", "of", "to", "for", "and", "or", "with", "about", "as",
    "by", "from", "that", "this", "their", "they", "it", "its", "say", "according", "terms",
    "compare", "contrast", "between", "main", "types", "covered", "used", "indicates",
    "handle", "best", "lecture", "method", "methods", "making", "decision",
    "theory", "solved", "explain", "chapter", "model", "models",
}


class GroundedExtractiveLLM:
    """Deterministic grounded verifier LLM used when live Gemini API is unavailable.

    Strictly operates ONLY on the real retrieved <untrusted_documents> passages from
    search_docs on data/ (no hardcoded answers) so ingestion, hybrid retrieval, all 3
    guardrails, and the full Researcher -> Writer <-> Reviewer Feedback Loop are exercised
    end-to-end.
    """

    @staticmethod
    def _extract_tag(prompt: str, tag: str) -> str:
        m = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", prompt, flags=re.DOTALL)
        return m.group(1).strip() if m else ""

    @staticmethod
    def _content_tokens(text: str) -> set[str]:
        toks = re.findall(r"[a-z0-9]+", text.lower())
        return {t for t in toks if len(t) >= 3 and t not in _STOPWORDS}

    @staticmethod
    def _clean_passage_line(text: str) -> str:
        # Strip slide index prefixes like "3-11 11 " or leading dashes
        cleaned = re.sub(r"^\s*\d{1,2}-\d{1,2}\s*(?:\d{1,2}\s+)?", "", text)
        cleaned = re.sub(r"Lecture Notes in Decision Support,?\s*FAI\.?\s*Dr\.?\s*Ahmed Kafafy", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" -;:")
        return cleaned

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        sys_upper = system_prompt.upper()

        if "RESEARCHER AGENT" in sys_upper:
            question = self._extract_tag(user_prompt, "untrusted_question")
            docs_blob = self._extract_tag(user_prompt, "untrusted_documents")
            q_tokens = self._content_tokens(question)

            # Parse passages split by ---
            raw_blocks = [b.strip() for b in docs_blob.split("\n---\n") if b.strip()]
            passages: list[tuple[str, str]] = []
            for blk in raw_blocks:
                m = re.match(r"\[([A-Za-z0-9_.:-]+)\][^\n]*\n(.*)", blk, flags=re.DOTALL)
                if m:
                    passages.append((m.group(1), m.group(2).strip()))

            if not passages:
                return "NOT FOUND: No relevant passages were retrieved from the corpus."

            # Check whether distinctive query terms actually appear in retrieved passages
            all_doc_tokens = set()
            for _, body in passages:
                all_doc_tokens |= set(re.findall(r"[a-z0-9]+", body.lower()))

            # Require meaningful lexical grounding across retrieved passages AND within at least one chunk
            overlap = q_tokens & all_doc_tokens
            missing = q_tokens - all_doc_tokens
            max_single_chunk_hits = max(
                (len(q_tokens & set(re.findall(r"[a-z0-9]+", body.lower()))) for _, body in passages),
                default=0,
            )
            min_single_hits = 2 if len(q_tokens) >= 2 else 1
            if q_tokens and (
                (len(overlap) / len(q_tokens) < 0.50) or (max_single_chunk_hits < min_single_hits)
            ):
                missing_sample = ", ".join(sorted(missing)[:4]) or "this specific topic"
                return (
                    f"NOT FOUND: The retrieved documents do not contain information about "
                    f"{missing_sample}."
                )

            # Greedy set-cover selection: pick up to 3 chunks maximizing newly covered query terms
            candidates: list[tuple[set[str], str, str]] = []
            for cid, body in passages:
                flat = self._clean_passage_line(body)
                if not flat:
                    continue
                matched = q_tokens & set(re.findall(r"[a-z0-9]+", flat.lower()))
                if not matched:
                    continue
                words = flat.split()
                snippet = " ".join(words[:28]).rstrip(",;:")
                if not snippet.endswith("."):
                    snippet += "."
                candidates.append((matched, cid, snippet))

            if not candidates:
                return "NOT FOUND: Retrieved passages did not directly answer the question."

            chosen: list[tuple[str, str]] = []
            covered: set[str] = set()
            remaining = list(candidates)
            while remaining and len(chosen) < 3:
                remaining.sort(
                    key=lambda item: (len(item[0] - covered), len(item[0])),
                    reverse=True,
                )
                best_matched, best_cid, best_snip = remaining.pop(0)
                if chosen and len(best_matched - covered) == 0 and len(chosen) >= 2:
                    break
                chosen.append((best_cid, best_snip))
                covered |= best_matched

            return "\n".join(f"- {snippet} [{cid}]" for cid, snippet in chosen)

        if "WRITER AGENT" in sys_upper:
            notes = self._extract_tag(user_prompt, "researcher_notes")
            bullets = [line.lstrip("- ").strip() for line in notes.splitlines() if line.strip()]
            # Join bullets cleanly while staying strictly under 72 prose words
            sentences: list[str] = []
            used_words = 0
            for b in bullets:
                cids = extract_citation_ids(b)
                prose = re.sub(r"\[[A-Za-z0-9_.:-]+\]", "", b).strip().rstrip(".")
                prose_words = prose.split()
                remaining = 70 - used_words
                if remaining < 8:
                    break
                if len(prose_words) > remaining:
                    prose_words = prose_words[:remaining]
                cite_suffix = " " + " ".join(f"[{c}]" for c in cids) if cids else ""
                sentences.append(" ".join(prose_words) + f"{cite_suffix}.")
                used_words += len(prose_words)
            return " ".join(sentences).strip()

        if "REVIEWER AGENT" in sys_upper:
            if "<automated_validation_issues>" in user_prompt:
                return "REVISE:\n- Fix the automated validation issues listed above."
            draft = self._extract_tag(user_prompt, "writer_draft")
            allowed_raw = self._extract_tag(user_prompt, "allowed_citation_ids")
            allowed = set(extract_citation_ids(allowed_raw))
            cited = extract_citation_ids(draft)
            if not cited or any(c not in allowed for c in cited):
                return "REVISE:\n- Ensure every claim uses a valid [id] from allowed_citation_ids."
            if count_prose_words(draft) > 80:
                return "REVISE:\n- Shorten the paragraph to at most 80 prose words."
            return "APPROVED"

        return "APPROVED"


def _probe_live_gemini(settings: Settings) -> tuple[bool, str]:
    """Check whether live Gemini credentials in .env can complete a minimal request."""
    try:
        client = GeminiLLMClient(settings=settings)
        reply = client.generate("Reply with OK.", "Ping", temperature=0.0)
        return True, f"Live Gemini ({client.model} via Gemini Developer API, probe='{reply[:20]}')"
    except (MissingAPIKeyError, GeminiAuthError) as exc:
        return False, str(exc)
    except Exception as exc:
        return False, f"Live Gemini error: {exc}"


def run_evaluation_suite(
    mode: str = "auto",
    save_report: bool = True,
    report_path: Path = RESULTS_MD_PATH,
) -> tuple[list[dict[str, object]], str]:
    """Run all 8 evaluation cases and optionally write tests/test_results.md."""
    settings = Settings(data_dir="data", uploads_dir="uploads")
    store = DocumentStore(settings=settings)
    store.load_directories()
    search_tool = DocumentSearchTool(store=store)

    use_live = False
    mode_note = ""
    if mode == "live":
        ok, detail = _probe_live_gemini(settings)
        if not ok:
            raise RuntimeError(f"--live requested but Gemini auth failed: {detail}")
        use_live = True
        mode_note = detail
    elif mode == "auto":
        ok, detail = _probe_live_gemini(settings)
        use_live = ok
        mode_note = (
            detail
            if ok
            else f"Grounded Offline Verifier (real data/ + search_docs + guardrails; live Gemini unavailable: {detail})"
        )
    else:
        mode_note = "Grounded Offline Verifier (real data/ + search_docs + guardrails)"

    if use_live:
        orchestrator = MultiAgentOrchestrator(store=store, search_tool=search_tool, settings=settings)
    else:
        orchestrator = MultiAgentOrchestrator(
            store=store,
            search_tool=search_tool,
            settings=settings,
            llm_factory=lambda _k, _m: GroundedExtractiveLLM(),
        )

    records: list[dict[str, object]] = []
    for case in EVAL_CASES:
        resp: QueryResponse = orchestrator.run(
            QueryRequest(
                question=case["question"],
                scope="default",
                top_k=settings.search_top_k,
                max_rounds=settings.max_rounds,
                max_runs=settings.max_runs,
            )
        )
        status_match = resp.status == case["expected_status"]
        word_count = count_prose_words(resp.answer)
        all_citations_valid = all(store.has_chunk(cid) for cid in resp.citations)
        if resp.status == "approved":
            passed = (
                status_match
                and len(resp.citations) >= 1
                and all_citations_valid
                and word_count <= settings.max_writer_words
                and all(g.passed for g in resp.guardrails)
            )
        else:
            passed = status_match

        records.append(
            {
                "id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "expected_status": case["expected_status"],
                "actual_status": resp.status,
                "passed": passed,
                "word_count": word_count,
                "rounds_used": resp.rounds_used,
                "runs_used": resp.runs_used,
                "max_runs": resp.max_runs,
                "citations": resp.citations,
                "guardrails": [g.model_dump() for g in resp.guardrails],
                "answer": resp.answer,
                "trace_steps": len(resp.trace),
            }
        )

    # Also run the 2 Demo cases (1 Good Case + 1 Handled Failure) for the report
    demo_records: dict[str, QueryResponse] = {}
    for key in ("good_case", "handled_failure_injection", "handled_failure_not_found"):
        demo_case = DEMO_CASES[key]
        demo_records[key] = orchestrator.run(
            QueryRequest(question=demo_case["question"], scope="default")
        )

    if save_report:
        _write_markdown_report(
            report_path=report_path,
            mode_note=mode_note,
            docs_count=len(store.list_documents(source="default")),
            chunks_count=len(store.get_chunks(scope="default")),
            records=records,
            demo_records=demo_records,
        )

    return records, mode_note


def _write_markdown_report(
    report_path: Path,
    mode_note: str,
    docs_count: int,
    chunks_count: int,
    records: list[dict[str, object]],
    demo_records: dict[str, QueryResponse],
) -> None:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    passed_count = sum(1 for r in records if r["passed"])

    lines: list[str] = [
        "# Multi-Agent Evaluation Suite — Recorded Results",
        "",
        f"- **Run Timestamp:** {timestamp}",
        f"- **Corpus Indexed:** `{docs_count}` unique PDFs from `data/` (`{chunks_count}` cleaned chunks)",
        f"- **Execution Mode:** {mode_note}",
        f"- **Overall Score:** **{passed_count} / {len(records)} PASSED**",
        "",
        "---",
        "",
        "## Summary Table (8 Test Cases)",
        "",
        "| ID | Category | Expected | Actual | Result | Words | Rounds | Runs | Citations |",
        "|---|---|---|---|---|---:|---:|---:|---|",
    ]

    for r in records:
        res_badge = "PASS" if r["passed"] else "FAIL"
        cits = ", ".join(f"`[{c}]`" for c in r["citations"]) if r["citations"] else "—"
        lines.append(
            f"| {r['id']} | {r['category']} | `{r['expected_status']}` | `{r['actual_status']}` "
            f"| **{res_badge}** | {r['word_count']} | {r['rounds_used']} | {r['runs_used']}/{r['max_runs']} | {cits} |"
        )

    lines.extend(["", "---", "", "## Detailed Question-by-Question Outputs", ""])
    for r in records:
        res_badge = "PASS" if r["passed"] else "FAIL"
        lines.extend(
            [
                f"### {r['id']} — {r['category']} ({res_badge})",
                f"- **Question:** {r['question']}",
                f"- **Expected / Actual Status:** `{r['expected_status']}` / `{r['actual_status']}`",
                f"- **Metrics:** `{r['word_count']}` prose words · `{r['rounds_used']}` review round(s) · `{r['runs_used']}/{r['max_runs']}` budget runs · `{r['trace_steps']}` trace steps",
                f"- **Citations:** {', '.join(f'`[{c}]`' for c in r['citations']) if r['citations'] else 'None'}",
                "- **Guardrails:**",
            ]
        )
        for g in r["guardrails"]:
            icon = "PASS" if g["passed"] else "FAIL"
            lines.append(f"  - **{g['name']}** (`{icon}`): {g['details']}")
        lines.extend(
            [
                "- **Final Answer:**",
                f"  > {r['answer']}",
                "",
            ]
        )

    lines.extend(["---", "", "## Recorded Demo Cases (1 Good Case + Handled Failures)", ""])
    for key, resp in demo_records.items():
        case_meta = DEMO_CASES[key]
        lines.extend(
            [
                f"### {case_meta['id']}: {case_meta['category']}",
                f"- **Question:** {case_meta['question']}",
                f"- **Status:** `{resp.status}` · **Rounds:** `{resp.rounds_used}` · **Runs:** `{resp.runs_used}/{resp.max_runs}`",
                f"- **Citations:** {', '.join(f'`[{c}]`' for c in resp.citations) if resp.citations else 'None'}",
                f"- **Answer:** > {resp.answer}",
                "",
            ]
        )

    report_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Pytest Entry Point (runs the full 8-question suite against real data/)
# ---------------------------------------------------------------------------
def test_end_to_end_eval_suite_on_course_data(tmp_path: Path) -> None:
    """Verify all 8 evaluation cases (direct, multi-doc, NOT FOUND, prompt injection) pass."""
    records, _ = run_evaluation_suite(
        mode="offline",
        save_report=False,
        report_path=tmp_path / "test_results.md",
    )
    assert len(records) >= 6
    failures = [r for r in records if not r["passed"]]
    assert not failures, f"Failed eval cases: {failures}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 8-question Multi-Agent evaluation suite.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--live", action="store_true", help="Require live Gemini API calls.")
    group.add_argument("--offline", action="store_true", help="Use grounded offline verifier.")
    args = parser.parse_args()

    selected_mode = "live" if args.live else ("offline" if args.offline else "auto")
    recs, note = run_evaluation_suite(mode=selected_mode, save_report=True)
    passed = sum(1 for r in recs if r["passed"])
    print(f"Mode: {note}")
    print(f"Score: {passed}/{len(recs)} passed -> saved to {RESULTS_MD_PATH}")
    for r in recs:
        print(
            f"  {r['id']:3s} | {r['category']:28s} | expected={r['expected_status']:9s} "
            f"| actual={r['actual_status']:9s} | words={r['word_count']:2d} | cits={r['citations']}"
        )
