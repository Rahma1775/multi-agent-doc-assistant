"""Tests for Milestone 1 & 2: ingestion, cleaning, dedup, search_docs, and Researcher."""

from __future__ import annotations

from pathlib import Path

import pytest
from docx import Document as DocxDocument
from pptx import Presentation

from backend.agents.researcher import ResearcherAgent
from backend.config import Settings
from backend.ingestion.cleaner import clean_text
from backend.ingestion.store import DocumentStore
from backend.tools.search_docs import DocumentSearchTool


class _StubResearcherLLM:
    """Deterministic stub LLM for verifying Researcher + search_docs wiring."""

    def __init__(self, mode: str = "cite_first") -> None:
        self.mode = mode
        self.last_user_prompt: str = ""

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        self.last_user_prompt = user_prompt
        if self.mode == "not_found":
            return "NOT FOUND: The retrieved passages do not mention this topic."
        # Extract the first [chunk_id] from <untrusted_documents>
        import re

        ids = re.findall(r"\[([A-Za-z0-9_.:-]+)\]", user_prompt)
        if not ids:
            return "NOT FOUND: No passages available."
        return f"- Retrieved relevant factual evidence directly from the corpus [{ids[0]}]."


def test_cleaner_fixes_pdf_artifacts() -> None:
    dirty = (
        "Analytic\ufffdHierarchy\ufffdProcess\n"
        "n Founded\ufffdby Saaty in\ufffd1980.\n"
        "Many certi®cates\n"
        "x1 + 2x2 £ 10\n"
        "x1, x2 ³ 0\n"
        "a è b"
    )
    cleaned = clean_text(dirty)
    assert "\ufffd" not in cleaned
    assert "Analytic Hierarchy Process" in cleaned
    assert "- Founded by Saaty in 1980." in cleaned
    assert "certificates" in cleaned
    assert "x1 + 2x2 <= 10" in cleaned
    assert "x1, x2 >= 0" in cleaned
    assert "a => b" in cleaned


@pytest.fixture(scope="module")
def default_course_store(tmp_path_factory: pytest.TempPathFactory) -> tuple[DocumentStore, dict[str, int]]:
    uploads_dir = tmp_path_factory.mktemp("uploads_course")
    settings = Settings(data_dir="data", uploads_dir=str(uploads_dir))
    store = DocumentStore(settings=settings)
    stats = store.load_directories()
    return store, stats


def test_default_data_ingestion_and_no_unicode_artifacts(
    default_course_store: tuple[DocumentStore, dict[str, int]],
) -> None:
    store, stats = default_course_store

    assert stats["errors"] == 0
    assert stats["indexed"] == 8
    docs = store.list_documents(source="default")
    assert len(docs) == 8

    all_chunks = store.get_chunks(scope="default")
    assert len(all_chunks) > 250  # 195 portrait 2-up pages split cleanly into slide chunks
    assert all("\ufffd" not in c.text for c in all_chunks)
    assert len({c.chunk_id for c in all_chunks}) == len(all_chunks)


def test_sha256_deduplication_and_multi_format_uploads(tmp_path: Path) -> None:
    settings = Settings(data_dir=str(tmp_path / "empty_data"), uploads_dir=str(tmp_path / "uploads"))
    store = DocumentStore(settings=settings)

    # 1. TXT upload + duplicate rejection
    txt_bytes = (
        b"# Project Policy\n"
        b"All expense reports above $500 require manager approval within 5 business days.\n"
    )
    doc1, is_dup1 = store.ingest_bytes("policy.txt", txt_bytes)
    assert not is_dup1
    assert doc1.file_type == "txt"

    doc1_dup, is_dup2 = store.ingest_bytes("policy_copy.txt", txt_bytes)
    assert is_dup2
    assert doc1_dup.doc_id == doc1.doc_id
    assert len(store.list_documents()) == 1

    # 2. DOCX upload
    docx_path = tmp_path / "sample.docx"
    docx = DocxDocument()
    docx.add_heading("Onboarding Checklist", level=1)
    docx.add_paragraph("New hires must complete security training during their first week.")
    docx.save(str(docx_path))
    doc_docx, is_dup_docx = store.ingest_bytes("sample.docx", docx_path.read_bytes())
    assert not is_dup_docx
    assert doc_docx.file_type == "docx"

    # 3. PPTX upload
    pptx_path = tmp_path / "deck.pptx"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Quarterly Goals"
    slide.placeholders[1].text = "Reduce incident response latency below 15 minutes."
    prs.save(str(pptx_path))
    doc_pptx, is_dup_pptx = store.ingest_bytes("deck.pptx", pptx_path.read_bytes())
    assert not is_dup_pptx
    assert doc_pptx.file_type == "pptx"

    # Verify search works across uploaded DOCX/PPTX/TXT
    search = DocumentSearchTool(store)
    res_txt = search.search_docs("manager approval expense reports", scope="uploaded")
    assert res_txt.hits and res_txt.hits[0].doc_id == doc1.doc_id

    res_pptx = search.search_docs("incident response latency 15 minutes", scope="uploaded")
    assert res_pptx.hits and res_pptx.hits[0].doc_id == doc_pptx.doc_id

    # Verify deleting an uploaded doc works
    assert store.delete_document(doc_pptx.doc_id) is True
    assert len(store.list_documents()) == 2


def test_hybrid_search_on_course_data(
    default_course_store: tuple[DocumentStore, dict[str, int]],
) -> None:
    store, _ = default_course_store
    search = DocumentSearchTool(store)

    # Direct factual query: AHP Consistency Ratio threshold
    ahp_res = search.search_docs("What is the acceptable Consistency Ratio CR threshold in AHP?")
    assert ahp_res.hits
    top_filenames = {h.filename for h in ahp_res.hits[:3]}
    assert "DSC_LEC9-AHP__.pdf" in top_filenames
    assert any("0.1" in h.text or "10%" in h.text for h in ahp_res.hits[:3])

    # Direct factual query: Goal Programming vs Linear Programming
    gp_res = search.search_docs("How does Goal Programming differ from Linear Programming?")
    assert gp_res.hits
    assert gp_res.hits[0].filename == "DSS_LEC6-GoalProg__.pdf"

    # Direct factual query: Five steps in Decision Making
    dt_res = search.search_docs("What are the five steps in decision making?")
    assert dt_res.hits
    assert any(h.filename == "DSS_LEC10_Dcestion theory__.pdf" for h in dt_res.hits[:3])

    # Out-of-scope query (even with common word 'best') should return no hits
    oos_res = search.search_docs("What is the best recipe for sourdough bread?")
    assert oos_res.hits == []


def test_researcher_agent_with_search_docs(
    default_course_store: tuple[DocumentStore, dict[str, int]],
) -> None:
    store, _ = default_course_store
    search = DocumentSearchTool(store)

    tool_calls: list[str] = []
    llm_calls: list[str] = []
    researcher = ResearcherAgent(search_tool=search, llm=_StubResearcherLLM())

    out = researcher.run(
        question="Compare Goal Programming and Analytic Hierarchy Process",
        top_k=6,
        on_tool_call=tool_calls.append,
        on_llm_call=llm_calls.append,
    )
    assert out.found is True
    assert len(tool_calls) >= 2  # Comparative question triggers sub-queries
    assert len(llm_calls) == 1
    assert len(out.cited_ids) >= 1
    assert out.cited_ids[0] in {h.chunk_id for h in out.retrieved_hits}

    # Out-of-scope query short-circuits without calling LLM
    llm_calls_oos: list[str] = []
    out_oos = researcher.run(
        question="How do I bake sourdough bread with starter?",
        on_llm_call=llm_calls_oos.append,
    )
    assert out_oos.found is False
    assert out_oos.notes.startswith("NOT FOUND")
    assert llm_calls_oos == []
