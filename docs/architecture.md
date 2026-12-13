# Multi-Agent Document Q&A System — Architecture & Design

## 1. Idea & Real-World Task
This system is a **general-purpose, grounded Multi-Agent Document Q&A platform** (Backend + FastAPI + Streamlit GUI) designed to answer questions strictly from a user's own document collection—preloaded with the Decision Support / Management Science course PDFs in `data/` and extensible at runtime with any uploaded `PDF`, `PPTX`, `DOCX`, or `TXT` files.

Because modern LLMs already have broad textbook knowledge of subjects like Linear Programming, AHP, Network Models, and Decision Theory, naive single-agent Q&A frequently blends retrieved facts with unverified pretraining memory. This system eliminates that failure mode through **strict role separation**, **hybrid RAG-lite retrieval with deterministic `[id]` citations**, **a bounded Feedback Loop**, and **three enforceable guardrails**.

---

## 2. Agent Roles (3-Agent Minimal Team)

Keeping the team to the simplest set of distinct, non-overlapping roles avoids unnecessary latency and orchestration drift:

| Agent | Responsibility | Tool Access | Output Contract |
|---|---|---|---|
| **1. Researcher** | Calls `search_docs` to retrieve relevant passages from the active document corpus and extracts only directly supported facts. | `search_docs` | Concise bulleted notes where every bullet ends with exact `[id]` citations, OR `NOT FOUND` if the corpus does not support the query. |
| **2. Writer** | Synthesizes ONE concise paragraph (**max 60–80 words**) using **ONLY** the Researcher's notes, preserving every `[id]` citation. Incorporates Reviewer feedback on revision rounds. | None (pure synthesis) | One grounded paragraph with valid `[id]` citations, OR a clean `NOT FOUND` statement if the Researcher found nothing. |
| **3. Reviewer** | Audits the Writer's draft line-by-line against the Researcher's notes and valid chunk IDs to verify every claim is supported, properly cited, and within constraints. | None (pure verification) | `APPROVED` if valid; otherwise a structured list of exact problems (unsupported claims, missing/invalid `[id]`, word limit violation) for the Writer to fix. |

---

## 3. Orchestration Pattern & Justification

### Chosen Pattern: Feedback Loop (`Researcher -> Writer <-> Reviewer`, `max_rounds=2`)

**Why Feedback Loop?**
1. **Prevents hallucinations and pretraining leakage:** Separating *drafting* (`Writer`) from *auditing* (`Reviewer`) catches unsupported claims, dropped `[id]` citations, or subtle distortions before an answer ever reaches the user.
2. **Bounded and predictable cost:** Capping the `Writer <-> Reviewer` loop at `max_rounds=2` (combined with the global `Budget` guardrail `max_runs=10`) guarantees termination—no infinite revision loops.
3. **Clear failure handling:** If the `Researcher` returns `NOT FOUND`, the system short-circuits cleanly without forcing a hallucinated answer. If `Reviewer` still rejects after `max_rounds=2`, the orchestrator returns a transparent handled failure with exact audit reasons.

---

## 4. Architecture Diagrams

### System Overview
```mermaid
flowchart LR
    User["User (Streamlit GUI / API)"] --> GuardIn["Guardrail 3: Untrusted Text Check"]
    GuardIn -->|Blocked| Blocked["Safe Rejection Response"]
    GuardIn -->|Allowed| Orch["Feedback Loop Orchestrator + Budget (max_runs=10)"]

    subgraph Ingestion["Unified Document Ingestion Pipeline"]
        DataDir["data/ (Default PDFs)"] --> Loaders["Loaders (PDF/PPTX/DOCX/TXT)"]
        Uploads["uploads/ (Dynamic Uploads)"] --> Loaders
        Loaders --> Cleaner["Text Cleaner (Unicode/Bullets/Ligatures)"]
        Cleaner --> Chunker["Structure-Aware Chunker + SHA-256 Dedup"]
        Chunker --> Store["DocumentStore + Hybrid Index (BM25 + TF-IDF)"]
    end

    Orch --> Researcher["1. Researcher Agent"]
    Researcher <--> SearchTool["Tool: search_docs (RAG-lite)"]
    SearchTool <--> Store

    Researcher -->|Notes + Citations| Writer["2. Writer Agent (1 Paragraph, <=80 words)"]
    Writer -->|Draft| Reviewer["3. Reviewer Agent"]
    Reviewer -->|"Revisions Needed (round < max_rounds)"| Writer
    Reviewer -->|APPROVED| GuardOut["Guardrail 2: Output Validation"]
    GuardOut --> Response["Final Answer + Citations + Agent Trace"]
```

### Feedback Loop Execution Flow
```mermaid
sequenceDiagram
    participant U as User / FastAPI
    participant G as Guardrails
    participant R as Researcher
    participant T as search_docs
    participant W as Writer
    participant V as Reviewer

    U->>G: Submit question + document scope
    G->>G: Check Untrusted Text (prompt injection)
    G->>R: Forward fenced question (Budget run #1)
    R->>T: search_docs(query, top_k, scope)
    T-->>R: Top-k passages with [id] (sanitized & fenced)
    R-->>W: Grounded bullet notes with [id] (or NOT FOUND)

    loop Up to max_rounds = 2
        W-->>V: Draft paragraph (<= 80 words) with [id]
        V->>V: Verify every claim & [id] against notes
        alt Valid
            V-->>G: APPROVED
        else Issues found
            V-->>W: Exact list of problems to fix
        end
    end

    G->>G: Validate non-empty, word count, valid [id]s
    G-->>U: Final Answer + Citations + Full Trace + Guardrail Report
```

---

## 5. General-Purpose Ingestion & RAG-Lite Design

Every file—whether preloaded from `data/` or uploaded via FastAPI/Streamlit (`PDF`, `PPTX`, `DOCX`, `TXT`)—passes through the exact same pipeline:
1. **SHA-256 Content Deduplication (`store.py`):** Exact duplicate files (regardless of filename) are detected and skipped automatically.
2. **Format-Agnostic Loaders (`loaders.py`):** Extracts structured pages/slides/paragraphs with metadata (`filename`, `doc_id`, `page_or_slide`, `source`).
3. **Text Cleaning (`cleaner.py`):** Repairs PDF `\ufffd` word-separator artifacts, stray bullet glyphs (`n `, `q `, `\uf06e`), ligature/symbol-font glitches, and irregular whitespace without corrupting general text.
4. **Structure-Aware Chunking (`chunker.py`):** Detects 2-slides-per-page handout layouts (splitting slides cleanly by slide-number markers or layout structure) and falls back to overlapping sentence/paragraph windows (~200 words, ~30-word overlap) for prose documents. Generates short, deterministic citation IDs such as `[LEC9-p06-c2]` or `[MYDOC-p01-c1]`.
5. **Hybrid `search_docs` Tool (`search_docs.py`):** Combines **BM25** (strong on exact domain terms/acronyms like `AHP`, `CR`, `PROMETHEE`, `JOBCO`, `EVPI`) and **TF-IDF Cosine Similarity** (word + bigram weighting) via Reciprocal Rank Fusion (RRF), supporting scope filtering (`all`, `default`, `uploaded`, or specific `doc_ids`).

---

## 6. Guardrails Specification

1. **Budget Guardrail (`budget.py`):** Enforces hard caps on total agent/tool runs (`max_runs=10`) and review iterations (`max_rounds=2`) per request.
2. **Validation Guardrail (`validation.py`):** Deterministically checks that the final output is non-empty, respects the paragraph & word-count limit (max 60–80 words), and cites only valid `[id]`s actually returned by `search_docs` in the current run.
3. **Untrusted Text Guardrail (`untrusted_text.py`):** Defends both inputs and retrieved document text against prompt injection via pattern/heuristic detection on user queries, sanitization/flagging of injection directives embedded in documents, and explicit `<untrusted_data>` fencing in agent prompts.
