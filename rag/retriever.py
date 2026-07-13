"""
retriever.py
────────────
Part 2 – Smart Retrieval

Implements:
  • Query classification   — maps a query to a category (factual, troubleshooting, billing …)
  • Synonym expansion      — expands query terms to cover natural language variants
  • Negation handling      — detects negations and adjusts strategy
  • Semantic retrieval     — via ChromaDB cosine similarity
  • BM25 keyword retrieval — exact-term matching via rank_bm25
  • Hybrid fusion          — Reciprocal Rank Fusion (RRF) merges both lists
  • Re-ranking             — boosts by recency, priority, and resolution status
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from rank_bm25 import BM25Okapi

from .vector_store import VectorStoreManager

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Query Classification
# ─────────────────────────────────────────────────────────────────────────────

QUERY_TYPES = {
    "troubleshooting": [
        "not working", "isn't working", "doesn't work", "issue", "problem",
        "error", "fail", "broken", "crash", "crashing", "stuck", "slow",
        "bug", "fix", "troubleshoot", "sync", "syncing", "can't", "cannot",
        "won't", "not syncing", "not loading", "help",
    ],
    "billing": [
        "charge", "charged", "billing", "bill", "payment", "paid", "pay",
        "refund", "invoice", "subscription", "cancel", "upgrade", "downgrade",
        "pro", "free plan", "price", "cost", "$",
    ],
    "security": [
        "security", "secure", "privacy", "encrypt", "encryption", "password",
        "two-factor", "2fa", "hack", "breach", "safe", "data protection",
        "login", "authenticate", "zero-knowledge",
    ],
    "developer": [
        "api", "sdk", "integrate", "integration", "webhook", "rate limit",
        "endpoint", "oauth", "rest", "code", "developer", "application",
    ],
    "comparison": [
        "difference", "compare", "vs", "versus", "free vs", "pro vs",
        "which", "better", "best plan", "between", "what's included",
    ],
    "cancellation": [
        "cancel", "cancellation", "stop subscription", "end subscription",
        "what happens if", "downgrade", "unsubscribe",
    ],
    "feature_usage": [
        "how do i", "how to", "can i", "share", "version history",
        "selective sync", "mobile", "upload", "download", "folder",
        "backup", "access",
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# Synonym / Expansion Map
# ─────────────────────────────────────────────────────────────────────────────

SYNONYMS: dict[str, list[str]] = {
    "slow": ["performance", "bandwidth", "throttling", "speed"],
    "fast": ["performance", "speed", "bandwidth"],
    "crash": ["crash", "crashing", "memory", "error", "fail"],
    "sync": ["synchronization", "synchronise", "syncing", "sync"],
    "login": ["sign in", "log in", "authentication", "access"],
    "password": ["credentials", "authentication", "password reset"],
    "share": ["sharing", "collaboration", "permissions", "folder sharing"],
    "cancel": ["cancellation", "downgrade", "unsubscribe", "terminate"],
    "version": ["history", "previous versions", "restore", "rollback"],
    "mobile": ["ios", "android", "app", "phone", "iphone"],
    "api": ["rest api", "sdk", "integration", "developer", "endpoint"],
    "secure": ["security", "encryption", "privacy", "aes-256", "2fa"],
    "billing": ["charge", "payment", "invoice", "subscription", "refund"],
}

NEGATION_WORDS = {"not", "no", "never", "cannot", "can't", "won't", "doesn't", "isn't", "aren't"}


@dataclass
class RetrievedChunk:
    """A retrieved chunk with its combined retrieval score."""

    chunk_id: str
    doc_id: str
    content: str
    metadata: dict[str, Any]
    semantic_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    final_score: float = 0.0
    source_type: str = ""
    title: str = ""


class HybridRetriever:
    """
    Hybrid retrieval combining semantic (ChromaDB) and keyword (BM25) search.

    Parameters
    ──────────
    vector_store : VectorStoreManager instance
    top_k        : number of final results to return (default 6)
    rrf_k        : RRF constant (default 60, standard value)
    """

    def __init__(
        self,
        vector_store: VectorStoreManager,
        top_k: int = 6,
        rrf_k: int = 60,
    ):
        self._vs = vector_store
        self.top_k = top_k
        self.rrf_k = rrf_k
        self._bm25: BM25Okapi | None = None
        self._bm25_corpus: list[dict[str, Any]] = []

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def build_bm25_index(self) -> None:
        """Build BM25 index from all stored chunks. Call once after indexing."""
        logger.info("Building BM25 index …")
        self._bm25_corpus = self._vs.get_all_chunks()
        tokenised = [self._tokenise(item["document"]) for item in self._bm25_corpus]
        self._bm25 = BM25Okapi(tokenised)
        logger.info("BM25 index built over %d chunks", len(self._bm25_corpus))

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """
        Main retrieval entry point.

        Steps
        ─────
        1. Classify query type
        2. Expand with synonyms
        3. Detect negations
        4. Semantic search (ChromaDB)
        5. BM25 keyword search
        6. RRF fusion
        7. Re-rank by recency + priority
        8. Return top_k results
        """
        k = top_k or self.top_k
        query_type = self.classify_query(query)
        has_negation = self._has_negation(query)
        expanded_query = self._expand_query(query)

        logger.info(
            "Query: '%s' | Type: %s | Negation: %s",
            query[:80],
            query_type,
            has_negation,
        )

        # 1. Semantic search
        semantic_results = self._vs.semantic_search(expanded_query, n_results=k * 2)

        # 2. BM25 keyword search
        bm25_results = self._bm25_search(expanded_query, top_n=k * 2)

        # 3. Merge via Reciprocal Rank Fusion
        merged = self._reciprocal_rank_fusion(semantic_results, bm25_results)

        # 4. Re-rank
        reranked = self._rerank(merged, query_type)

        # 5. Handle negation — if query is negation-heavy,
        #    prioritise troubleshooting docs and resolved tickets
        if has_negation:
            reranked = self._boost_resolved(reranked)

        return reranked[:k]

    def classify_query(self, query: str) -> str:
        """Return the most likely query category."""
        q_lower = query.lower()
        scores: dict[str, int] = {}
        for category, keywords in QUERY_TYPES.items():
            score = sum(1 for kw in keywords if kw in q_lower)
            if score:
                scores[category] = score

        if not scores:
            return "general"
        return max(scores, key=lambda c: scores[c])

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _expand_query(self, query: str) -> str:
        """Append synonym terms to the query string for richer matching."""
        extra_terms: list[str] = []
        q_lower = query.lower()
        for term, synonyms in SYNONYMS.items():
            if term in q_lower:
                extra_terms.extend(synonyms)
        if extra_terms:
            expanded = query + " " + " ".join(set(extra_terms))
            logger.debug("Expanded query: %s", expanded[:120])
            return expanded
        return query

    def _has_negation(self, query: str) -> bool:
        """Return True if the query contains negation words."""
        tokens = set(re.findall(r"\b\w+\b", query.lower()))
        return bool(tokens & NEGATION_WORDS)

    def _bm25_search(
        self, query: str, top_n: int
    ) -> list[dict[str, Any]]:
        """Run BM25 search and return results with normalised scores."""
        if self._bm25 is None or not self._bm25_corpus:
            return []
        tokens = self._tokenise(query)
        raw_scores = self._bm25.get_scores(tokens)
        max_score = max(raw_scores) if raw_scores.max() > 0 else 1.0

        indexed = sorted(
            enumerate(raw_scores), key=lambda x: x[1], reverse=True
        )[:top_n]

        results: list[dict[str, Any]] = []
        for idx, score in indexed:
            if score <= 0:
                continue
            item = self._bm25_corpus[idx]
            results.append(
                {
                    "id": item["id"],
                    "document": item["document"],
                    "metadata": item["metadata"],
                    "score": float(score / max_score),
                }
            )
        return results

    def _reciprocal_rank_fusion(
        self,
        semantic: list[dict[str, Any]],
        bm25: list[dict[str, Any]],
    ) -> list[RetrievedChunk]:
        """
        Merge two ranked lists using Reciprocal Rank Fusion (RRF).

        RRF score = Σ  1 / (k + rank_i)   for each list i that contains doc
        Higher is better.
        """
        k = self.rrf_k
        rrf_map: dict[str, dict[str, Any]] = {}

        def _process(results: list[dict[str, Any]], weight: float = 1.0):
            for rank, item in enumerate(results, start=1):
                doc_id = item["id"]
                if doc_id not in rrf_map:
                    rrf_map[doc_id] = {
                        "item": item,
                        "rrf_score": 0.0,
                        "semantic_score": 0.0,
                        "bm25_score": 0.0,
                    }
                rrf_score = weight / (k + rank)
                rrf_map[doc_id]["rrf_score"] += rrf_score

        _process(semantic, weight=1.2)   # slight semantic preference
        _process(bm25, weight=1.0)

        # Carry individual scores for inspection
        for item in semantic:
            if item["id"] in rrf_map:
                rrf_map[item["id"]]["semantic_score"] = item.get("score", 0.0)
        for item in bm25:
            if item["id"] in rrf_map:
                rrf_map[item["id"]]["bm25_score"] = item.get("score", 0.0)

        # Convert to RetrievedChunk objects
        chunks: list[RetrievedChunk] = []
        for entry in rrf_map.values():
            raw = entry["item"]
            meta = raw.get("metadata", {})
            chunks.append(
                RetrievedChunk(
                    chunk_id=raw["id"],
                    doc_id=meta.get("id", ""),
                    content=raw["document"],
                    metadata=meta,
                    semantic_score=entry["semantic_score"],
                    bm25_score=entry["bm25_score"],
                    rrf_score=entry["rrf_score"],
                    final_score=entry["rrf_score"],
                    source_type=meta.get("source_type", ""),
                    title=meta.get("title", ""),
                )
            )

        return sorted(chunks, key=lambda c: c.rrf_score, reverse=True)

    def _rerank(
        self, chunks: list[RetrievedChunk], query_type: str
    ) -> list[RetrievedChunk]:
        """
        Adjust scores based on:
          • Recency bonus  — newer last_updated dates score higher
          • Priority boost — 'high' priority tickets get a bump
          • Type relevance — troubleshooting/billing docs boosted for matching queries
        """
        now = datetime.now()

        for chunk in chunks:
            bonus = 0.0
            meta = chunk.metadata

            # ── Recency bonus (up to +0.1 for a document updated today)
            try:
                updated = datetime.fromisoformat(meta.get("last_updated", ""))
                age_days = max(0, (now - updated).days)
                recency = math.exp(-age_days / 365)  # decays over a year
                bonus += 0.05 * recency
            except (ValueError, TypeError):
                pass

            # ── Priority boost for high-priority resolved tickets
            if meta.get("priority") == "high" and meta.get("status") == "resolved":
                bonus += 0.08

            # ── Type-relevance boost
            doc_type = meta.get("doc_type", "")
            if query_type == "troubleshooting" and "troubleshoot" in doc_type:
                bonus += 0.10
            elif query_type == "billing" and "account" in doc_type:
                bonus += 0.10
            elif query_type == "security" and "security" in doc_type:
                bonus += 0.10
            elif query_type == "developer" and "developer" in doc_type:
                bonus += 0.10

            chunk.final_score = chunk.rrf_score + bonus

        return sorted(chunks, key=lambda c: c.final_score, reverse=True)

    def _boost_resolved(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Give resolved tickets a slight boost when query involves negation."""
        for chunk in chunks:
            if chunk.metadata.get("status") == "resolved":
                chunk.final_score += 0.05
        return sorted(chunks, key=lambda c: c.final_score, reverse=True)

    @staticmethod
    def _tokenise(text: str) -> list[str]:
        """Simple whitespace + lowercase tokeniser for BM25."""
        return re.findall(r"\b\w+\b", text.lower())
