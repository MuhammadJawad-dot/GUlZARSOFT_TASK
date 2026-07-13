"""
document_processor.py
─────────────────────
Part 1 – Document Processing & Indexing

Loads product_docs.json and support_tickets.json, normalises them into a
uniform Document dataclass, and attaches rich metadata for later filtering
and re-ranking.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Uniform representation of a product-doc or support-ticket chunk."""

    doc_id: str                    # e.g. "doc_001" or "ticket_002"
    source_type: str               # "product_doc" | "support_ticket"
    title: str
    content: str
    doc_type: str                  # user_guide | troubleshooting | billing | …
    version: str                   # e.g. "v2.1"
    last_updated: str              # ISO date string, used for recency ranking
    tags: list[str] = field(default_factory=list)
    status: str = "active"        # resolved / pending / active
    priority: str = "normal"      # high / medium / low
    category: str = ""            # ticket category
    metadata: dict[str, Any] = field(default_factory=dict)

    # Derived helper ─ parsed date for numeric comparisons
    @property
    def updated_datetime(self) -> datetime:
        try:
            return datetime.fromisoformat(self.last_updated)
        except (ValueError, TypeError):
            return datetime.min


class DocumentProcessor:
    """
    Loads and normalises all source documents.

    Usage
    ─────
        processor = DocumentProcessor(data_dir)
        docs = processor.load_all()
    """

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def load_all(self) -> list[Document]:
        """Return a combined list of product-docs + support-tickets."""
        product_docs = self._load_product_docs()
        tickets = self._load_support_tickets()
        all_docs = product_docs + tickets
        logger.info(
            "Loaded %d product docs + %d support tickets = %d total documents",
            len(product_docs),
            len(tickets),
            len(all_docs),
        )
        return all_docs

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _load_product_docs(self) -> list[Document]:
        path = self.data_dir / "product_docs.json"
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)

        docs: list[Document] = []
        for item in raw.get("product_docs", []):
            doc = Document(
                doc_id=item["id"],
                source_type="product_doc",
                title=item.get("title", ""),
                content=item.get("content", ""),
                doc_type=item.get("type", ""),
                version=item.get("version", ""),
                last_updated=item.get("last_updated", ""),
                tags=item.get("tags", []),
                metadata={
                    "id": item["id"],
                    "source_type": "product_doc",
                    "title": item.get("title", ""),
                    "doc_type": item.get("type", ""),
                    "version": item.get("version", ""),
                    "last_updated": item.get("last_updated", ""),
                    "tags": ",".join(item.get("tags", [])),
                },
            )
            docs.append(doc)
            logger.debug("Loaded product doc: %s — %s", doc.doc_id, doc.title)

        return docs

    def _load_support_tickets(self) -> list[Document]:
        path = self.data_dir / "support_tickets.json"
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)

        tickets: list[Document] = []
        for item in raw.get("support_tickets", []):
            ticket = Document(
                doc_id=item["id"],
                source_type="support_ticket",
                title=item.get("title", ""),
                content=item.get("content", ""),
                doc_type="support_ticket",
                version=item.get("user_version", ""),
                last_updated=item.get("resolved_date") or item.get("created_date", ""),
                tags=item.get("tags", []),
                status=item.get("status", "unknown"),
                priority=item.get("priority", "medium"),
                category=item.get("category", ""),
                metadata={
                    "id": item["id"],
                    "source_type": "support_ticket",
                    "title": item.get("title", ""),
                    "doc_type": "support_ticket",
                    "version": item.get("user_version", ""),
                    "last_updated": item.get("resolved_date") or item.get("created_date", ""),
                    "tags": ",".join(item.get("tags", [])),
                    "status": item.get("status", "unknown"),
                    "priority": item.get("priority", "medium"),
                    "category": item.get("category", ""),
                },
            )
            tickets.append(ticket)
            logger.debug(
                "Loaded ticket: %s — %s [%s]",
                ticket.doc_id,
                ticket.title,
                ticket.status,
            )

        return tickets
