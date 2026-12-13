"""Shared Pydantic schemas for ingestion, search, agents, guardrails, and API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DocumentSource = Literal["default", "uploaded"]
ScopeType = Literal["all", "default", "uploaded"]


class RawSection(BaseModel):
    """A raw extracted unit (PDF page, PPTX slide, DOCX section, or TXT block)."""

    unit_label: str  # e.g. "p01", "s03", "sec01"
    unit_number: int
    raw_text: str
    is_two_up_candidate: bool = False


class DocumentInfo(BaseModel):
    """Metadata describing an indexed document."""

    doc_id: str
    filename: str
    file_type: str
    source: DocumentSource
    sha256: str
    size_bytes: int
    num_units: int
    num_chunks: int
    total_chars: int


class DocumentChunk(BaseModel):
    """A cleaned, searchable text chunk with a deterministic citation [id]."""

    chunk_id: str  # e.g. "LEC9-p06-c2"
    doc_id: str
    filename: str
    source: DocumentSource
    unit_label: str  # e.g. "p06", "s02"
    chunk_index: int
    slide_ref: str | None = None  # optional detected slide marker e.g. "3-12"
    text: str
    word_count: int


class SearchHit(BaseModel):
    """A single passage returned by the search_docs tool."""

    chunk_id: str
    doc_id: str
    filename: str
    source: DocumentSource
    unit_label: str
    slide_ref: str | None = None
    score: float
    bm25_score: float
    tfidf_score: float
    text: str


class SearchResponse(BaseModel):
    """Structured output of search_docs."""

    query: str
    scope: ScopeType
    total_candidates: int
    hits: list[SearchHit] = Field(default_factory=list)


class ResearcherOutput(BaseModel):
    """Structured output produced by the Researcher agent."""

    query: str
    search_queries: list[str] = Field(default_factory=list)
    found: bool
    notes: str
    cited_ids: list[str] = Field(default_factory=list)
    retrieved_hits: list[SearchHit] = Field(default_factory=list)
    injection_warnings: list[str] = Field(default_factory=list)


class AgentTraceStep(BaseModel):
    """One recorded step in the multi-agent execution trace."""

    run_number: int
    round_number: int
    agent: Literal["Guardrail", "Researcher", "Writer", "Reviewer"]
    action: str
    output: str
    status: Literal["ok", "needs_revision", "approved", "not_found", "blocked", "warning"] = "ok"


class GuardrailCheck(BaseModel):
    """Result of an individual guardrail evaluation."""

    name: Literal["Budget", "Validation", "Untrusted Text"]
    passed: bool
    details: str


class QueryRequest(BaseModel):
    """Request payload for /query."""

    question: str = Field(..., min_length=1, max_length=2000)
    scope: ScopeType = "all"
    doc_ids: list[str] | None = None
    top_k: int | None = Field(default=None, ge=1, le=15)
    max_rounds: int | None = Field(default=None, ge=1, le=5)
    max_runs: int | None = Field(default=None, ge=3, le=30)
    api_key_override: str | None = None
    model_override: str | None = None


class QueryResponse(BaseModel):
    """Full response returned by the multi-agent orchestrator and /query API."""

    question: str
    status: Literal["approved", "not_found", "blocked", "max_rounds_exceeded", "budget_exceeded", "validation_failed"]
    answer: str
    citations: list[str] = Field(default_factory=list)
    cited_passages: list[SearchHit] = Field(default_factory=list)
    rounds_used: int = 0
    runs_used: int = 0
    max_runs: int = 10
    guardrails: list[GuardrailCheck] = Field(default_factory=list)
    trace: list[AgentTraceStep] = Field(default_factory=list)
