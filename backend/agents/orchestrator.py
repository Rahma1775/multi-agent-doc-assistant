"""Feedback Loop Orchestrator: Researcher -> (Writer <-> Reviewer, up to max_rounds=2)."""

from __future__ import annotations

from collections.abc import Callable

from backend.agents.llm_client import GeminiLLMClient, LLMClientProtocol
from backend.agents.researcher import ResearcherAgent
from backend.agents.reviewer import ReviewerAgent
from backend.agents.writer import WriterAgent
from backend.config import Settings, get_settings
from backend.guardrails.budget import BudgetExceededError, BudgetGuardrail
from backend.guardrails.untrusted_text import (
    UntrustedTextResult,
    inspect_user_query,
    sanitize_passages,
)
from backend.guardrails.validation import ValidationResult, validate_output
from backend.ingestion.store import DocumentStore
from backend.schemas import (
    AgentTraceStep,
    GuardrailCheck,
    QueryRequest,
    QueryResponse,
    SearchHit,
)
from backend.tools.search_docs import DocumentSearchTool

LLMFactory = Callable[[str | None, str | None], LLMClientProtocol]


class MultiAgentOrchestrator:
    """Runs the 3-agent Feedback Loop with Budget, Validation, and Untrusted Text guardrails."""

    def __init__(
        self,
        store: DocumentStore,
        search_tool: DocumentSearchTool,
        settings: Settings | None = None,
        llm_factory: LLMFactory | None = None,
    ) -> None:
        self.store = store
        self.search_tool = search_tool
        self.settings = settings or get_settings()
        self._llm_factory = llm_factory or self._default_llm_factory

    def _default_llm_factory(
        self,
        api_key_override: str | None,
        model_override: str | None,
    ) -> LLMClientProtocol:
        return GeminiLLMClient(
            api_key=api_key_override,
            model=model_override,
            settings=self.settings,
        )

    def run(self, request: QueryRequest) -> QueryResponse:
        """Execute the full guarded multi-agent workflow and return a complete trace."""
        max_rounds = request.max_rounds or self.settings.max_rounds
        max_runs = request.max_runs or self.settings.max_runs
        top_k = request.top_k or self.settings.search_top_k

        budget = BudgetGuardrail(max_runs=max_runs, max_rounds=max_rounds)
        trace: list[AgentTraceStep] = []

        # ------------------------------------------------------------------
        # Guardrail 3 (Input): Untrusted Text check on user query
        # ------------------------------------------------------------------
        untrusted_result: UntrustedTextResult = inspect_user_query(request.question)
        if not untrusted_result.safe:
            trace.append(
                AgentTraceStep(
                    run_number=0,
                    round_number=0,
                    agent="Guardrail",
                    action="Untrusted Text input scan",
                    output=untrusted_result.to_check().details,
                    status="blocked",
                )
            )
            blocked_msg = (
                "Request blocked by the Untrusted Text guardrail: potential prompt-injection "
                f"attempt detected ({', '.join(untrusted_result.matched_rules)}). "
                "Please ask a normal question about your indexed documents."
            )
            return QueryResponse(
                question=request.question,
                status="blocked",
                answer=blocked_msg,
                citations=[],
                cited_passages=[],
                rounds_used=0,
                runs_used=0,
                max_runs=max_runs,
                guardrails=[
                    budget.to_check(),
                    GuardrailCheck(
                        name="Validation",
                        passed=True,
                        details="Skipped output synthesis because unsafe query was blocked.",
                    ),
                    untrusted_result.to_check(),
                ],
                trace=trace,
            )

        trace.append(
            AgentTraceStep(
                run_number=0,
                round_number=0,
                agent="Guardrail",
                action="Untrusted Text input scan",
                output="User query passed prompt-injection screening.",
                status="ok",
            )
        )

        # Instantiate LLM client (supports .env default or Streamlit UI override)
        llm = self._llm_factory(request.api_key_override, request.model_override)
        researcher = ResearcherAgent(search_tool=self.search_tool, llm=llm)
        writer = WriterAgent(llm=llm)
        reviewer = ReviewerAgent(llm=llm)

        retrieved_hits: list[SearchHit] = []
        last_draft = ""
        last_validation: ValidationResult | None = None

        try:
            # --------------------------------------------------------------
            # Agent 1: Researcher (calls search_docs + extracts cited notes)
            # --------------------------------------------------------------
            def _on_tool_call(label: str) -> None:
                run_no = budget.consume_run(label)
                trace.append(
                    AgentTraceStep(
                        run_number=run_no,
                        round_number=0,
                        agent="Researcher",
                        action=label,
                        output="Executed hybrid BM25 + TF-IDF search_docs tool.",
                        status="ok",
                    )
                )

            def _on_researcher_llm(label: str) -> None:
                budget.consume_run(label)

            res_out = researcher.run(
                question=request.question,
                scope=request.scope,
                doc_ids=request.doc_ids,
                top_k=top_k,
                on_tool_call=_on_tool_call,
                on_llm_call=_on_researcher_llm,
                sanitize_passages=sanitize_passages,
            )
            retrieved_hits = res_out.retrieved_hits

            if res_out.injection_warnings:
                untrusted_result.doc_warnings.extend(res_out.injection_warnings)
                trace.append(
                    AgentTraceStep(
                        run_number=budget.runs_used,
                        round_number=0,
                        agent="Guardrail",
                        action="Untrusted Text document sanitization",
                        output="\n".join(res_out.injection_warnings),
                        status="warning",
                    )
                )

            trace.append(
                AgentTraceStep(
                    run_number=budget.runs_used,
                    round_number=0,
                    agent="Researcher",
                    action=f"Synthesized notes from {len(retrieved_hits)} passage(s)",
                    output=res_out.notes,
                    status="ok" if res_out.found else "not_found",
                )
            )

            # Short-circuit cleanly on NOT FOUND (no hallucinated Writer paragraph)
            if not res_out.found:
                nf_answer = res_out.notes
                if not nf_answer.upper().startswith("NOT FOUND"):
                    nf_answer = f"NOT FOUND: {nf_answer}"
                nf_validation = validate_output(
                    text=nf_answer,
                    allowed_chunk_ids=set(),
                    store=self.store,
                    max_words=self.settings.max_writer_words,
                    min_words=1,
                    is_not_found=True,
                )
                return QueryResponse(
                    question=request.question,
                    status="not_found",
                    answer=nf_answer,
                    citations=[],
                    cited_passages=[],
                    rounds_used=0,
                    runs_used=budget.runs_used,
                    max_runs=max_runs,
                    guardrails=[
                        budget.to_check(),
                        nf_validation.to_check(),
                        untrusted_result.to_check(),
                    ],
                    trace=trace,
                )

            # --------------------------------------------------------------
            # Feedback Loop: Writer <-> Reviewer (up to max_rounds)
            # --------------------------------------------------------------
            allowed_ids = [h.chunk_id for h in retrieved_hits]
            allowed_id_set = set(allowed_ids)
            hit_lookup = {h.chunk_id: h for h in retrieved_hits}

            reviewer_feedback: str | None = None

            for _ in range(max_rounds):
                round_no = budget.start_round()

                # Writer turn
                writer_run_no = 0

                def _on_writer_llm(label: str) -> None:
                    nonlocal writer_run_no
                    writer_run_no = budget.consume_run(f"Round {round_no} - {label}")

                draft = writer.run(
                    question=request.question,
                    researcher_notes=res_out.notes,
                    max_words=self.settings.max_writer_words,
                    previous_draft=last_draft if reviewer_feedback else None,
                    reviewer_feedback=reviewer_feedback,
                    on_llm_call=_on_writer_llm,
                )
                last_draft = draft

                trace.append(
                    AgentTraceStep(
                        run_number=writer_run_no,
                        round_number=round_no,
                        agent="Writer",
                        action="Initial paragraph draft" if round_no == 1 else "Revised paragraph draft",
                        output=draft,
                        status="ok",
                    )
                )

                # Deterministic Validation pre-check fed into Reviewer
                val_result = validate_output(
                    text=draft,
                    allowed_chunk_ids=allowed_id_set,
                    store=self.store,
                    max_words=self.settings.max_writer_words,
                    min_words=self.settings.min_writer_words,
                )
                last_validation = val_result

                # Reviewer turn
                reviewer_run_no = 0

                def _on_reviewer_llm(label: str) -> None:
                    nonlocal reviewer_run_no
                    reviewer_run_no = budget.consume_run(f"Round {round_no} - {label}")

                review = reviewer.run(
                    question=request.question,
                    researcher_notes=res_out.notes,
                    draft=draft,
                    allowed_chunk_ids=allowed_ids,
                    max_words=self.settings.max_writer_words,
                    deterministic_issues=val_result.issues,
                    on_llm_call=_on_reviewer_llm,
                )

                trace.append(
                    AgentTraceStep(
                        run_number=reviewer_run_no,
                        round_number=round_no,
                        agent="Reviewer",
                        action=f"Audit round {round_no}",
                        output=review.feedback,
                        status="approved" if review.approved else "needs_revision",
                    )
                )

                if review.approved and val_result.passed:
                    cited_passages = [
                        hit_lookup[cid] for cid in val_result.valid_citations if cid in hit_lookup
                    ]
                    return QueryResponse(
                        question=request.question,
                        status="approved",
                        answer=draft,
                        citations=val_result.valid_citations,
                        cited_passages=cited_passages,
                        rounds_used=budget.rounds_used,
                        runs_used=budget.runs_used,
                        max_runs=max_runs,
                        guardrails=[
                            budget.to_check(),
                            val_result.to_check(),
                            untrusted_result.to_check(),
                        ],
                        trace=trace,
                    )

                reviewer_feedback = review.feedback

            # Reached max_rounds without approval -> transparent handled failure
            final_val = last_validation or ValidationResult(
                passed=False, word_count=0, issues=["Draft was not approved within max_rounds."]
            )
            cited_passages = [
                hit_lookup[cid] for cid in final_val.valid_citations if cid in hit_lookup
            ]
            handled_status = (
                "validation_failed" if not final_val.passed else "max_rounds_exceeded"
            )
            failure_msg = (
                f"HANDLED FAILURE ({handled_status}): The Reviewer did not approve the draft "
                f"within {max_rounds} round(s). Latest feedback:\n{reviewer_feedback or final_val.to_check().details}"
            )
            return QueryResponse(
                question=request.question,
                status=handled_status,
                answer=failure_msg,
                citations=final_val.valid_citations,
                cited_passages=cited_passages,
                rounds_used=budget.rounds_used,
                runs_used=budget.runs_used,
                max_runs=max_runs,
                guardrails=[
                    budget.to_check(),
                    final_val.to_check(),
                    untrusted_result.to_check(),
                ],
                trace=trace,
            )

        except BudgetExceededError as exc:
            trace.append(
                AgentTraceStep(
                    run_number=budget.runs_used,
                    round_number=budget.rounds_used,
                    agent="Guardrail",
                    action="Budget limit reached",
                    output=str(exc),
                    status="blocked",
                )
            )
            return QueryResponse(
                question=request.question,
                status="budget_exceeded",
                answer=f"HANDLED FAILURE (budget_exceeded): {exc}",
                citations=[],
                cited_passages=[],
                rounds_used=budget.rounds_used,
                runs_used=budget.runs_used,
                max_runs=max_runs,
                guardrails=[
                    budget.to_check(),
                    last_validation.to_check()
                    if last_validation
                    else GuardrailCheck(
                        name="Validation",
                        passed=False,
                        details="Stopped by Budget guardrail before validated completion.",
                    ),
                    untrusted_result.to_check(),
                ],
                trace=trace,
            )
