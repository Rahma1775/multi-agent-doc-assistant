"""Hybrid RAG-lite search_docs tool (BM25 + TF-IDF Cosine + RRF) with full Unicode/Arabic support."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from backend.ingestion.store import DocumentStore
from backend.schemas import DocumentChunk, ScopeType, SearchHit, SearchResponse

# Matches any Unicode word token (Latin, Arabic, digits, etc.) without stripping non-ASCII scripts
_UNICODE_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
# Arabic diacritics (tashkeel) and tatweel elongation character
_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_ARABIC_NORM_TABLE = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ى": "ي",
        "ة": "ه",
    }
)

_STOPWORDS: frozenset[str] = (
    frozenset(ENGLISH_STOP_WORDS)
    - {
        "no",
        "not",
        "one",
        "two",
        "three",
        "five",
        "six",
        "first",
        "second",
        "less",
        "more",
        "most",
        "least",
        "max",
        "min",
    }
) | {
    # Common Arabic stopwords (normalized forms)
    "في",
    "من",
    "الي",
    "علي",
    "عن",
    "مع",
    "هذا",
    "هذه",
    "التي",
    "الذي",
    "ما",
    "هل",
    "هو",
    "هي",
    "ان",
    "او",
    "كل",
    "بين",
    "كان",
    "كانت",
    "تم",
}


def normalize_for_search(text: str) -> str:
    """Normalize Unicode/Arabic/Latin text for consistent tokenization without losing non-English scripts."""
    norm = unicodedata.normalize("NFKC", text).lower()
    norm = _ARABIC_DIACRITICS_RE.sub("", norm)
    norm = norm.translate(_ARABIC_NORM_TABLE)
    return norm


def tokenize_unicode(text: str) -> list[str]:
    """Tokenize multilingual (English, Arabic, etc.) text with stopword filtering and light stemming."""
    norm = normalize_for_search(text)
    tokens = _UNICODE_TOKEN_RE.findall(norm)
    out: list[str] = []
    for tok in tokens:
        if len(tok) < 2 and not tok.isdigit():
            continue
        if tok in _STOPWORDS:
            continue
        # Light ASCII English plural normalization only (never mangle Arabic/non-ASCII endings)
        if tok.isascii():
            if len(tok) > 4 and tok.endswith("ies"):
                tok = tok[:-3] + "y"
            elif len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
                tok = tok[:-1]
        elif tok.startswith("ال") and len(tok) > 3:
            # Index/query both definite and stem forms ('النظام' + 'نظام') for stronger Arabic recall
            out.append(tok)
            tok = tok[2:]
        out.append(tok)
    return out


@dataclass
class _HybridIndex:
    chunks: list[DocumentChunk]
    token_sets: list[frozenset[str]]
    bm25: BM25Okapi
    vectorizer: TfidfVectorizer
    tfidf_matrix: object  # scipy sparse matrix


class DocumentSearchTool:
    """Hybrid BM25 + TF-IDF document search tool returning passages with [id] citations."""

    def __init__(self, store: DocumentStore) -> None:
        self.store = store
        self._cache_version: int = -1
        self._index_cache: dict[tuple[ScopeType, tuple[str, ...]], _HybridIndex] = {}

    def rebuild_index(self) -> int:
        """Immediately invalidate cached indices and rebuild the active 'all' hybrid index."""
        self._index_cache.clear()
        self._cache_version = self.store.version
        chunks = self.store.get_chunks(scope="all")
        if chunks:
            self._index_cache[("all", ())] = self._build_index(chunks)
        return len(chunks)

    def _build_index(self, chunks: list[DocumentChunk]) -> _HybridIndex:
        searchable_texts = [
            f"{c.filename} {c.doc_id} {c.unit_label} {c.text}" for c in chunks
        ]
        tokenized_corpus = [tokenize_unicode(t) for t in searchable_texts]
        tokenized_corpus = [toks if toks else ["_empty_"] for toks in tokenized_corpus]
        token_sets = [frozenset(toks) for toks in tokenized_corpus]
        bm25 = BM25Okapi(tokenized_corpus)

        # Share the exact same Unicode/Arabic-aware tokenizer with TF-IDF (unigrams + bigrams)
        vectorizer = TfidfVectorizer(
            tokenizer=tokenize_unicode,
            preprocessor=None,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        tfidf_matrix = vectorizer.fit_transform(searchable_texts)
        return _HybridIndex(
            chunks=chunks,
            token_sets=token_sets,
            bm25=bm25,
            vectorizer=vectorizer,
            tfidf_matrix=tfidf_matrix,
        )

    def _get_index(
        self,
        scope: ScopeType = "all",
        doc_ids: list[str] | None = None,
    ) -> _HybridIndex | None:
        if self._cache_version != self.store.version:
            self._index_cache.clear()
            self._cache_version = self.store.version

        key = (scope, tuple(sorted(doc_ids)) if doc_ids else ())
        if key not in self._index_cache:
            chunks = self.store.get_chunks(scope=scope, doc_ids=doc_ids)
            if not chunks:
                return None
            self._index_cache[key] = self._build_index(chunks)
        return self._index_cache[key]

    def search_docs(
        self,
        query: str,
        top_k: int = 6,
        scope: ScopeType = "all",
        doc_ids: list[str] | None = None,
        min_tfidf: float = 0.03,
        min_bm25: float = 0.5,
    ) -> SearchResponse:
        """Search indexed documents using hybrid BM25 + TF-IDF Cosine + RRF.

        Returns relevant passages tagged with deterministic [chunk_id] citations.
        """
        cleaned_query = query.strip()
        if not cleaned_query:
            return SearchResponse(query=query, scope=scope, total_candidates=0, hits=[])

        index = self._get_index(scope=scope, doc_ids=doc_ids)
        if index is None:
            return SearchResponse(query=query, scope=scope, total_candidates=0, hits=[])

        q_tokens = tokenize_unicode(cleaned_query)
        unique_q_tokens = set(q_tokens)
        bm25_raw = (
            np.asarray(index.bm25.get_scores(q_tokens), dtype=float)
            if q_tokens
            else np.zeros(len(index.chunks), dtype=float)
        )
        q_vec = index.vectorizer.transform([cleaned_query])
        tfidf_raw = linear_kernel(q_vec, index.tfidf_matrix).ravel()

        # Filter to chunks with genuine lexical/phrase signal and reasonable query coverage
        candidate_indices: list[int] = []
        for i in range(len(index.chunks)):
            has_signal = (bm25_raw[i] >= min_bm25) or (tfidf_raw[i] >= min_tfidf)
            if not has_signal:
                continue
            matched_terms = len(unique_q_tokens & index.token_sets[i]) if unique_q_tokens else 0
            # For multi-term queries (>= 3 terms), reject single generic-word noise hits
            if len(unique_q_tokens) >= 3 and matched_terms < 2 and tfidf_raw[i] < 0.15:
                continue
            candidate_indices.append(i)

        if not candidate_indices:
            return SearchResponse(
                query=query,
                scope=scope,
                total_candidates=len(index.chunks),
                hits=[],
            )

        # Compute Reciprocal Rank Fusion (RRF) ranks among valid candidates
        bm25_ranked = sorted(candidate_indices, key=lambda i: bm25_raw[i], reverse=True)
        tfidf_ranked = sorted(candidate_indices, key=lambda i: tfidf_raw[i], reverse=True)
        bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_ranked)}
        tfidf_rank = {idx: rank + 1 for rank, idx in enumerate(tfidf_ranked)}

        rrf_k = 30.0
        max_rrf = 2.0 / (rrf_k + 1.0)
        denom_terms = max(len(unique_q_tokens), 1)

        scored: list[tuple[float, int]] = []
        for idx in candidate_indices:
            bm25_sig = max(bm25_raw[idx], 0.0) / (max(bm25_raw[idx], 0.0) + 6.0)
            tfidf_sig = min(max(tfidf_raw[idx], 0.0) * 2.5, 1.0)
            coverage = len(unique_q_tokens & index.token_sets[idx]) / denom_terms
            rrf = (1.0 / (rrf_k + bm25_rank[idx])) + (1.0 / (rrf_k + tfidf_rank[idx]))
            rrf_norm = rrf / max_rrf

            # Absolute-calibrated hybrid score (avoids inflating weak hits to 1.0)
            combined = 0.35 * bm25_sig + 0.30 * tfidf_sig + 0.25 * coverage + 0.10 * rrf_norm
            scored.append((combined, idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        top_items = scored[:top_k]

        hits: list[SearchHit] = []
        for combined, idx in top_items:
            chunk = index.chunks[idx]
            hits.append(
                SearchHit(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    filename=chunk.filename,
                    source=chunk.source,
                    unit_label=chunk.unit_label,
                    slide_ref=chunk.slide_ref,
                    score=round(float(combined), 4),
                    bm25_score=round(float(bm25_raw[idx]), 4),
                    tfidf_score=round(float(tfidf_raw[idx]), 4),
                    text=chunk.text,
                )
            )

        return SearchResponse(
            query=query,
            scope=scope,
            total_candidates=len(index.chunks),
            hits=hits,
        )


def format_search_hits(hits: list[SearchHit]) -> str:
    """Format retrieved passages with exact [id] citations for agent prompts."""
    if not hits:
        return "NO_RESULTS_FOUND"
    blocks: list[str] = []
    for hit in hits:
        slide_info = f" | slide={hit.slide_ref}" if hit.slide_ref else ""
        header = f"[{hit.chunk_id}] (file={hit.filename} | {hit.unit_label}{slide_info} | score={hit.score:.2f})"
        blocks.append(f"{header}\n{hit.text}")
    return "\n\n---\n\n".join(blocks)
