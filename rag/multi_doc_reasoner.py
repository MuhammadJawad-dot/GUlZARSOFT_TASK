"""
multi_doc_reasoner.py
─────────────────────
Complexity Challenge B — Multi-Document Reasoning

When a query requires synthesising information from more than one source
(e.g. "What are the differences between Free and Pro?"), this module:

1. Groups retrieved chunks by their parent document.
2. Extracts a concise summary from each unique source.
3. Builds a structured synthesis context that explicitly shows the LLM
   WHICH document each piece of information comes from.
4. Detects version conflicts between sources and flags them.
5. Detects pending/unresolved tickets and surfaces them to the generator.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class SourceSummary:
    """Condensed view of one source document's contribution."""

    doc_id: str
    title: str
    source_type: str          # "product_doc" | "support_ticket"
    version: str
    status: str               # "resolved" | "pending" | "active"
    content_snippet: str      # first N chars of the chunk content
    is_pending: bool = False
    has_version_conflict: bool = False


@dataclass
class ReasoningContext:
    """
    Structured context fed to the response generator so it can produce
    citations and flag conflicts without extra processing.
    """

    sources: list[SourceSummary]
    combined_text: str        # full text used in the prompt
    doc_ids: list[str]        # unique parent doc IDs involved
    has_conflicts: bool = False
    has_pending_issues: bool = False
    conflict_note: str = ""
    pending_note: str = ""


class MultiDocReasoner:
    """
    Prepares a multi-document reasoning context from a list of retrieved chunks.

    Usage
    ─────
        reasoner = MultiDocReasoner()
        ctx = reasoner.build_context(retrieved_chunks)
        # Pass ctx.combined_text to the LLM prompt
    """

    MAX_SNIPPET_LEN = 1200   # chars per source in combined context

    def build_context(self, chunks: list[Any]) -> ReasoningContext:
        """
        Build a ReasoningContext from retrieved chunks.

        Parameters
        ──────────
        chunks : list[RetrievedChunk] from HybridRetriever.retrieve()
        """
        # ── Group chunks by parent document, preserving retrieval order
        seen_docs: dict[str, SourceSummary] = {}
        doc_full_content: dict[str, list[str]] = {}

        for chunk in chunks:
            doc_id = chunk.doc_id or chunk.chunk_id.rsplit("_chunk_", 1)[0]
            meta = chunk.metadata

            if doc_id not in seen_docs:
                seen_docs[doc_id] = SourceSummary(
                    doc_id=doc_id,
                    title=meta.get("title", doc_id),
                    source_type=meta.get("source_type", "unknown"),
                    version=meta.get("version", ""),
                    status=meta.get("status", "active"),
                    content_snippet="",
                    is_pending=meta.get("status") == "pending",
                )
                doc_full_content[doc_id] = []

            doc_full_content[doc_id].append(chunk.content)

        # ── Assemble snippet per source
        for doc_id, summary in seen_docs.items():
            combined = "\n\n".join(doc_full_content[doc_id])
            summary.content_snippet = combined[: self.MAX_SNIPPET_LEN]
            if len(combined) > self.MAX_SNIPPET_LEN:
                summary.content_snippet += " …[truncated]"

        sources = list(seen_docs.values())

        # ── Detect version conflicts
        has_conflicts, conflict_note = self._detect_version_conflicts(sources)

        # ── Detect pending issues
        has_pending = any(s.is_pending for s in sources)
        pending_note = ""
        if has_pending:
            pending_ids = [s.doc_id for s in sources if s.is_pending]
            pending_note = (
                f"⚠ Note: {', '.join(pending_ids)} is a PENDING support ticket "
                "— the issue described has NOT yet been fully resolved."
            )

        # ── Build the combined context text for the LLM
        combined_text = self._format_combined_text(sources, conflict_note, pending_note)

        logger.info(
            "Multi-doc context: %d sources | conflicts=%s | pending=%s",
            len(sources),
            has_conflicts,
            has_pending,
        )

        return ReasoningContext(
            sources=sources,
            combined_text=combined_text,
            doc_ids=list(seen_docs.keys()),
            has_conflicts=has_conflicts,
            has_pending_issues=has_pending,
            conflict_note=conflict_note,
            pending_note=pending_note,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _detect_version_conflicts(
        self, sources: list[SourceSummary]
    ) -> tuple[bool, str]:
        """
        Flag if different sources reference different product versions.
        This is a lightweight heuristic — a more robust approach would
        compare semantic content, but version tags are a reliable signal.
        """
        versions = {s.version for s in sources if s.version and s.version != ""}
        if len(versions) > 1:
            note = (
                f"⚠ Version conflict detected: sources reference versions "
                f"{', '.join(sorted(versions))}. "
                "Prefer the most recent version (v2.1) unless the query is version-specific."
            )
            for s in sources:
                s.has_version_conflict = True
            return True, note
        return False, ""

    def _format_combined_text(
        self,
        sources: list[SourceSummary],
        conflict_note: str,
        pending_note: str,
    ) -> str:
        """Produce the structured context block shown to the LLM."""
        lines: list[str] = []

        if conflict_note:
            lines.append(conflict_note)
            lines.append("")

        if pending_note:
            lines.append(pending_note)
            lines.append("")

        for i, src in enumerate(sources, start=1):
            type_label = (
                "Product Documentation"
                if src.source_type == "product_doc"
                else "Support Ticket"
            )
            status_label = f" [{src.status.upper()}]" if src.status not in ("active", "") else ""
            version_label = f" (version {src.version})" if src.version else ""
            lines.append(
                f"--- SOURCE {i}: [{src.doc_id}] {src.title} "
                f"| {type_label}{version_label}{status_label} ---"
            )
            lines.append(src.content_snippet)
            lines.append("")

        return "\n".join(lines)
