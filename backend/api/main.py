"""FastAPI backend exposing document management, multi-agent Q&A, demo, and eval endpoints."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.agents.llm_client import GeminiAuthError, MissingAPIKeyError
from backend.agents.orchestrator import LLMFactory, MultiAgentOrchestrator
from backend.config import PROJECT_ROOT, Settings, get_settings
from backend.eval_cases import DEMO_CASES, EVAL_CASES
from backend.ingestion.loaders import SUPPORTED_EXTENSIONS
from backend.ingestion.store import DocumentStore
from backend.schemas import DocumentInfo, DocumentSource, QueryRequest, QueryResponse
from backend.tools.search_docs import DocumentSearchTool


class UploadItemResult(BaseModel):
    filename: str
    status: Literal["indexed", "duplicate", "error"]
    was_duplicate: bool = False
    document: DocumentInfo | None = None
    message: str


class DemoRunRequest(BaseModel):
    case_key: Literal["good_case", "handled_failure_injection", "handled_failure_not_found"] = "good_case"
    max_rounds: int | None = Field(default=None, ge=1, le=5)
    max_runs: int | None = Field(default=None, ge=3, le=30)
    api_key_override: str | None = None
    model_override: str | None = None


def create_app(
    settings: Settings | None = None,
    llm_factory: LLMFactory | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store = DocumentStore(settings=cfg)
        load_stats = store.load_directories()
        search_tool = DocumentSearchTool(store=store)
        search_tool.rebuild_index()
        orchestrator = MultiAgentOrchestrator(
            store=store,
            search_tool=search_tool,
            settings=cfg,
            llm_factory=llm_factory,
        )
        app.state.settings = cfg
        app.state.store = store
        app.state.search_tool = search_tool
        app.state.orchestrator = orchestrator
        app.state.load_stats = load_stats
        yield

    app = FastAPI(
        title="Multi-Agent Document Q&A API",
        description=(
            "General-purpose 3-agent Feedback Loop system (Researcher -> Writer <-> Reviewer) "
            "with hybrid BM25 + TF-IDF retrieval and Budget, Validation, and Untrusted Text guardrails."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, object]:
        store: DocumentStore = app.state.store
        docs = store.list_documents()
        default_docs = [d for d in docs if d.source == "default"]
        uploaded_docs = [d for d in docs if d.source == "uploaded"]
        key_val = (cfg.gemini_api_key or "").strip()
        api_key_configured = bool(key_val and key_val != "your_gemini_api_key_here")
        return {
            "status": "ok",
            "default_model": cfg.gemini_model,
            "api_key_configured": api_key_configured,
            "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
            "documents_total": len(docs),
            "documents_default": len(default_docs),
            "documents_uploaded": len(uploaded_docs),
            "chunks_total": len(store.get_chunks(scope="all")),
            "defaults": {
                "max_rounds": cfg.max_rounds,
                "max_runs": cfg.max_runs,
                "max_writer_words": cfg.max_writer_words,
                "search_top_k": cfg.search_top_k,
            },
        }

    @app.get("/documents")
    def list_documents(source: DocumentSource | None = Query(default=None)) -> dict[str, object]:
        store: DocumentStore = app.state.store
        docs = store.list_documents(source=source)
        return {
            "count": len(docs),
            "total_chunks": sum(d.num_chunks for d in docs),
            "documents": [d.model_dump() for d in docs],
        }

    @app.post("/documents")
    async def upload_documents(files: list[UploadFile] = File(...)) -> dict[str, object]:
        store: DocumentStore = app.state.store
        search_tool: DocumentSearchTool = app.state.search_tool
        results: list[UploadItemResult] = []
        any_indexed = False

        for upload in files:
            filename = upload.filename or "uploaded.txt"
            content = await upload.read()
            try:
                doc_info, was_dup = store.ingest_bytes(
                    filename=filename,
                    content=content,
                    source="uploaded",
                )
                if was_dup:
                    results.append(
                        UploadItemResult(
                            filename=filename,
                            status="duplicate",
                            was_duplicate=True,
                            document=doc_info,
                            message=(
                                f"Skipped exact duplicate (SHA-256 matches existing "
                                f"'{doc_info.filename}' [{doc_info.doc_id}], {doc_info.num_chunks} chunks)."
                            ),
                        )
                    )
                else:
                    any_indexed = True
                    results.append(
                        UploadItemResult(
                            filename=filename,
                            status="indexed",
                            was_duplicate=False,
                            document=doc_info,
                            message=(
                                f"Indexed '{doc_info.filename}' as [{doc_info.doc_id}] — "
                                f"added {doc_info.num_chunks} chunk(s) ({doc_info.total_chars:,} chars)."
                            ),
                        )
                    )
            except ValueError as exc:
                results.append(
                    UploadItemResult(
                        filename=filename,
                        status="error",
                        message=str(exc),
                    )
                )
            except Exception as exc:
                results.append(
                    UploadItemResult(
                        filename=filename,
                        status="error",
                        message=f"Failed to process '{filename}': {exc}",
                    )
                )

        # Immediately rebuild in-memory hybrid BM25 + TF-IDF index so uploaded files are searchable right away
        total_indexed_chunks = (
            search_tool.rebuild_index()
            if any_indexed
            else len(store.get_chunks(scope="all"))
        )

        return {
            "processed": len(results),
            "total_indexed_chunks": total_indexed_chunks,
            "results": [r.model_dump() for r in results],
        }

    @app.delete("/documents/{doc_id}")
    def delete_document(doc_id: str) -> dict[str, object]:
        store: DocumentStore = app.state.store
        search_tool: DocumentSearchTool = app.state.search_tool
        try:
            deleted = store.delete_document(doc_id)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        total_indexed_chunks = search_tool.rebuild_index()
        return {"deleted": True, "doc_id": doc_id, "total_indexed_chunks": total_indexed_chunks}

    @app.post("/query", response_model=QueryResponse)
    def run_query(request: QueryRequest) -> QueryResponse:
        orchestrator: MultiAgentOrchestrator = app.state.orchestrator
        try:
            return orchestrator.run(request)
        except (MissingAPIKeyError, GeminiAuthError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Agent execution failed: {exc}") from exc

    @app.get("/demo")
    def get_demo_cases() -> dict[str, object]:
        return {"cases": DEMO_CASES}

    @app.post("/demo", response_model=QueryResponse)
    def run_demo_case(payload: DemoRunRequest) -> QueryResponse:
        case = DEMO_CASES[payload.case_key]
        orchestrator: MultiAgentOrchestrator = app.state.orchestrator
        req = QueryRequest(
            question=case["question"],
            scope="all",
            max_rounds=payload.max_rounds,
            max_runs=payload.max_runs,
            api_key_override=payload.api_key_override,
            model_override=payload.model_override,
        )
        try:
            return orchestrator.run(req)
        except (MissingAPIKeyError, GeminiAuthError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Demo execution failed: {exc}") from exc

    @app.get("/eval-cases")
    def get_eval_cases() -> dict[str, object]:
        return {"count": len(EVAL_CASES), "cases": EVAL_CASES}

    @app.get("/architecture")
    def get_architecture_doc() -> dict[str, str]:
        arch_path: Path = PROJECT_ROOT / "docs" / "architecture.md"
        if not arch_path.exists():
            return {"markdown": "# Architecture documentation not found."}
        return {"markdown": arch_path.read_text(encoding="utf-8")}

    return app


app = create_app()
