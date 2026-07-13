"""
chunker.py
──────────
Part 1 – Intelligent Chunking

Splits documents into chunks that:
  • Preserve numbered step sequences (1. … 2. … 3. …) in the same chunk
  • Keep section headers (** … **) with their body
  • Carry full source metadata forward on every chunk
  • Respect configurable size limits with overlap
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from .document_processor import Document

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """A single embeddable text unit with complete metadata."""

    chunk_id: str                   # e.g. "doc_001_chunk_0"
    doc_id: str                     # parent document id
    content: str                    # text to embed
    metadata: dict[str, Any] = field(default_factory=dict)


class SmartChunker:
    """
    Produces overlapping text chunks that preserve document structure.

    Strategy
    ────────
    1. Split on double-newlines (paragraph boundaries).
    2. Detect numbered-step paragraphs and keep consecutive steps together.
    3. Detect **Section** headers and attach them to the following body.
    4. Merge small paragraphs until the chunk_size limit is reached.
    5. Apply overlap between consecutive chunks for context continuity.

    Parameters
    ──────────
    chunk_size   : approx. max characters per chunk (default 800)
    chunk_overlap: characters of overlap between adjacent chunks (default 150)
    """

    # Regex: line starting with a digit and period, e.g. "1. " or "2) "
    _STEP_RE = re.compile(r"^\s*\d+[\.\)]\s")
    # Regex: markdown bold section header "**Header:**"
    _HEADER_RE = re.compile(r"^\*\*[^*]+\*\*")

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        """Chunk all documents and return a flat list of Chunk objects."""
        all_chunks: list[Chunk] = []
        for doc in documents:
            chunks = self._chunk_document(doc)
            all_chunks.extend(chunks)
            logger.debug(
                "Chunked %s → %d chunks", doc.doc_id, len(chunks)
            )
        logger.info("Total chunks produced: %d", len(all_chunks))
        return all_chunks

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _chunk_document(self, doc: Document) -> list[Chunk]:
        """Chunk a single Document, respecting its internal structure."""
        paragraphs = self._split_into_paragraphs(doc.content)
        logical_blocks = self._group_logical_blocks(paragraphs)
        raw_chunks = self._merge_into_size_chunks(logical_blocks)
        chunks: list[Chunk] = []

        for i, text in enumerate(raw_chunks):
            meta = dict(doc.metadata)      # shallow copy of parent metadata
            meta["chunk_index"] = i
            meta["total_chunks"] = len(raw_chunks)
            meta["chunk_id"] = f"{doc.doc_id}_chunk_{i}"
            # Prepend title so every chunk is self-contained when retrieved
            enriched_text = f"[{doc.title}]\n\n{text.strip()}"
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}_chunk_{i}",
                    doc_id=doc.doc_id,
                    content=enriched_text,
                    metadata=meta,
                )
            )

        return chunks

    def _split_into_paragraphs(self, text: str) -> list[str]:
        """Split on blank lines; also split on section-header lines."""
        raw = re.split(r"\n{2,}", text)
        result: list[str] = []
        for para in raw:
            # Further split on lines that begin with a **Header**
            lines = para.split("\n")
            current: list[str] = []
            for line in lines:
                if self._HEADER_RE.match(line) and current:
                    result.append("\n".join(current))
                    current = [line]
                else:
                    current.append(line)
            if current:
                result.append("\n".join(current))
        return [p.strip() for p in result if p.strip()]

    def _group_logical_blocks(self, paragraphs: list[str]) -> list[str]:
        """
        Keep numbered steps together with the preceding header/intro paragraph
        so the LLM always sees complete procedural context.
        """
        blocks: list[str] = []
        i = 0
        while i < len(paragraphs):
            para = paragraphs[i]
            # If this paragraph *starts* a numbered-step sequence,
            # consume consecutive step paragraphs into one block
            if self._STEP_RE.match(para):
                group = [para]
                i += 1
                while i < len(paragraphs) and self._STEP_RE.match(
                    paragraphs[i]
                ):
                    group.append(paragraphs[i])
                    i += 1
                blocks.append("\n".join(group))
            else:
                # Peek ahead: if next paragraph is a step-sequence,
                # merge this header into its group
                if (
                    i + 1 < len(paragraphs)
                    and self._STEP_RE.match(paragraphs[i + 1])
                ):
                    group = [para]
                    i += 1
                    while i < len(paragraphs) and self._STEP_RE.match(
                        paragraphs[i]
                    ):
                        group.append(paragraphs[i])
                        i += 1
                    blocks.append("\n".join(group))
                else:
                    blocks.append(para)
                    i += 1
        return blocks

    def _merge_into_size_chunks(self, blocks: list[str]) -> list[str]:
        """
        Merge logical blocks into chunks ≤ chunk_size characters.
        Applies overlap between consecutive chunks.
        """
        chunks: list[str] = []
        current_parts: list[str] = []
        current_len = 0

        for block in blocks:
            block_len = len(block)
            if current_len + block_len > self.chunk_size and current_parts:
                # Flush current chunk
                chunk_text = "\n\n".join(current_parts)
                chunks.append(chunk_text)
                # Overlap: carry the last portion of the current chunk forward
                overlap_text = chunk_text[-self.chunk_overlap :]
                current_parts = [overlap_text, block]
                current_len = len(overlap_text) + block_len
            else:
                current_parts.append(block)
                current_len += block_len

        if current_parts:
            chunks.append("\n\n".join(current_parts))

        return chunks
