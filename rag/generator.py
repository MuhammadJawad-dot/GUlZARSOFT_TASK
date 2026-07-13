"""
generator.py
────────────
Part 3 – Response Generation

Generates answers using Gemini (gemini-1.5-flash) with:
  • Source citations  — every claim linked to its source doc ID
  • Confidence score  — a self-assessed 0–1 score from the LLM
  • Graceful handling — "I don't know" when context is insufficient
  • Conflict flags    — warns when sources disagree (version conflicts)
  • Pending notices   — surfaces unresolved issues from support tickets
  • Rich formatting   — markdown-friendly, structured output
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from .multi_doc_reasoner import ReasoningContext

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Response dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RAGResponse:
    """Structured response returned by the generator."""

    answer: str
    confidence: float                  # 0.0 – 1.0
    citations: list[str] = field(default_factory=list)
    sources_used: list[str] = field(default_factory=list)
    query_type: str = ""
    has_conflicts: bool = False
    has_pending_issues: bool = False
    conflict_note: str = ""
    pending_note: str = ""
    insufficient_info: bool = False    # True when LLM couldn't find answer

    def format_for_display(self) -> str:
        """Render a clean, human-readable answer block."""
        lines: list[str] = []

        # Confidence badge
        conf_pct = int(self.confidence * 100)
        if conf_pct >= 80:
            badge = f"🟢 High confidence ({conf_pct}%)"
        elif conf_pct >= 50:
            badge = f"🟡 Medium confidence ({conf_pct}%)"
        else:
            badge = f"🔴 Low confidence ({conf_pct}%)"

        lines.append(badge)
        lines.append("")
        lines.append(self.answer)

        if self.citations:
            lines.append("")
            lines.append("**Sources:**")
            for cite in self.citations:
                lines.append(f"  • {cite}")

        if self.conflict_note:
            lines.append("")
            lines.append(self.conflict_note)

        if self.pending_note:
            lines.append("")
            lines.append(self.pending_note)

        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert AI assistant for the CloudSync customer support team.

Your role is to answer customer queries accurately using ONLY the provided source documents.

Rules:
1. Answer based SOLELY on the provided context. Do NOT use outside knowledge.
2. If the answer is not in the context, say exactly: "I don't have enough information to answer this question based on available documentation."
3. Always cite your sources using the format [SOURCE_ID] (e.g., [doc_001], [ticket_002]).
4. At the end of your response, include a confidence score on a new line in this exact format:
   CONFIDENCE: 0.85
   (Use a decimal from 0.0 to 1.0 based on how well the context supports your answer)
5. When sources conflict, acknowledge the conflict and prefer the most recent version.
6. For pending/unresolved issues, explicitly say the issue is still being investigated.
7. Keep your answers concise but complete. Use bullet points or numbered steps when helpful.
8. NEVER make up information not present in the sources."""


def _build_user_prompt(query: str, context: ReasoningContext, query_type: str) -> str:
    return f"""Query Type: {query_type}
Customer Query: {query}

Available Context (from {len(context.sources)} source(s)):
{context.combined_text}

Please answer the customer's question using ONLY the above context.
Remember to:
- Cite each source with [doc_id] notation
- End with: CONFIDENCE: <score>
- If insufficient information, use the standard "I don't have enough information" phrase"""


# ─────────────────────────────────────────────────────────────────────────────
# Generator class
# ─────────────────────────────────────────────────────────────────────────────

class ResponseGenerator:
    """
    Wraps Gemini Flash to produce structured RAG responses.

    Parameters
    ──────────
    api_key     : Google Gemini API key
    model       : Gemini model name (default: gemini-1.5-flash)
    temperature : LLM temperature (default 0.1 for factual responses)
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.1-flash-lite",
        temperature: float = 0.1,
    ):
        self._llm = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=temperature,
        )
        logger.info("ResponseGenerator initialised with model '%s'", model)

    def generate(
        self,
        query: str,
        context: ReasoningContext,
        query_type: str = "general",
    ) -> RAGResponse:
        """
        Generate a RAGResponse for the given query and multi-doc context.
        """
        # Early exit if no sources were retrieved
        if not context.sources:
            return RAGResponse(
                answer=(
                    "I don't have enough information to answer this question "
                    "based on available documentation."
                ),
                confidence=0.0,
                insufficient_info=True,
                query_type=query_type,
            )

        user_prompt = _build_user_prompt(query, context, query_type)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        logger.debug("Calling Gemini LLM …")
        response = self._llm.invoke(messages)
        raw_content = response.content
        if isinstance(raw_content, list):
            parts = []
            for part in raw_content:
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, dict) and "text" in part:
                    parts.append(part["text"])
            raw_text = "".join(parts)
        else:
            raw_text = str(raw_content)

        # Parse structured fields from the raw LLM output
        answer, confidence = self._parse_answer_and_confidence(raw_text)
        citations = self._extract_citations(raw_text, context)
        insufficient = self._is_insufficient(answer)

        return RAGResponse(
            answer=answer,
            confidence=confidence,
            citations=citations,
            sources_used=context.doc_ids,
            query_type=query_type,
            has_conflicts=context.has_conflicts,
            has_pending_issues=context.has_pending_issues,
            conflict_note=context.conflict_note,
            pending_note=context.pending_note,
            insufficient_info=insufficient,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _parse_answer_and_confidence(raw: str) -> tuple[str, float]:
        """
        Extract the main answer and the CONFIDENCE score.
        Expected last line format: 'CONFIDENCE: 0.85'
        """
        confidence = 0.5   # default if not found
        conf_match = re.search(r"CONFIDENCE:\s*([\d.]+)", raw, re.IGNORECASE)
        if conf_match:
            try:
                confidence = float(conf_match.group(1))
                confidence = max(0.0, min(1.0, confidence))
            except ValueError:
                pass

        # Remove the CONFIDENCE line from the displayed answer
        answer = re.sub(r"\n?CONFIDENCE:\s*[\d.]+", "", raw, flags=re.IGNORECASE).strip()
        return answer, confidence

    @staticmethod
    def _extract_citations(raw: str, context: ReasoningContext) -> list[str]:
        """
        Find all [doc_xxx] / [ticket_xxx] references in the answer and
        build human-readable citation strings.
        """
        # Map source IDs to titles for display
        title_map: dict[str, str] = {
            src.doc_id: src.title for src in context.sources
        }
        # Find all bracket references in the text
        found_ids = re.findall(r"\[(doc_\d+|ticket_\d+)\]", raw, re.IGNORECASE)
        seen: set[str] = set()
        citations: list[str] = []
        for sid in found_ids:
            if sid not in seen:
                seen.add(sid)
                title = title_map.get(sid, sid)
                source_type = next(
                    (s.source_type for s in context.sources if s.doc_id == sid),
                    "unknown",
                )
                label = "📄 Product Doc" if source_type == "product_doc" else "🎫 Support Ticket"
                citations.append(f"[{sid}] {label}: {title}")

        # If LLM forgot to add citations but we have sources, list them anyway
        if not citations and context.sources:
            for src in context.sources:
                label = "📄 Product Doc" if src.source_type == "product_doc" else "🎫 Support Ticket"
                citations.append(f"[{src.doc_id}] {label}: {src.title}")

        return citations

    @staticmethod
    def _is_insufficient(answer: str) -> bool:
        """Detect if the LLM reported insufficient information."""
        markers = [
            "i don't have enough information",
            "not enough information",
            "cannot find",
            "not in the provided",
            "no information available",
        ]
        lower = answer.lower()
        return any(m in lower for m in markers)
