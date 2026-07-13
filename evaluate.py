"""
evaluate.py
───────────
Automated evaluation of the RAG system against all test_queries.json queries.

Produces a structured report covering:
  • Per-query: answer quality, source coverage, confidence, citations
  • Aggregate metrics: avg confidence, source precision, "I don't know" rate
  • Export: evaluation_report.json + evaluation_report.md
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("evaluate")

BASE_DIR = Path(__file__).parent
CHROMA_DB_DIR = BASE_DIR / "chroma_db"
TEST_QUERIES_PATH = BASE_DIR / "test_queries.json"
REPORT_JSON = BASE_DIR / "evaluation_report.json"
REPORT_MD = BASE_DIR / "evaluation_report.md"


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class QueryResult:
    query_id: str
    query: str
    query_type: str
    difficulty: str
    expected_sources: list[str]
    retrieved_sources: list[str]
    answer: str
    confidence: float
    citations: list[str]
    has_conflicts: bool
    has_pending_issues: bool
    insufficient_info: bool
    latency_seconds: float
    # Computed metrics
    source_precision: float = 0.0    # fraction of retrieved that are expected
    source_recall: float = 0.0       # fraction of expected that are retrieved
    expected_terms_found: list[str] = field(default_factory=list)
    expected_terms_missing: list[str] = field(default_factory=list)
    content_coverage: float = 0.0    # fraction of expected_answer_contains found


@dataclass
class EvaluationReport:
    generated_at: str
    total_queries: int
    avg_confidence: float
    avg_source_precision: float
    avg_source_recall: float
    avg_content_coverage: float
    avg_latency_seconds: float
    insufficient_info_count: int
    results: list[QueryResult]


# ─────────────────────────────────────────────────────────────────────────────
# Evaluator
# ─────────────────────────────────────────────────────────────────────────────

class RAGEvaluator:
    def __init__(self, api_key: str):
        from rag.document_processor import DocumentProcessor
        from rag.chunker import SmartChunker
        from rag.vector_store import VectorStoreManager
        from rag.retriever import HybridRetriever
        from rag.multi_doc_reasoner import MultiDocReasoner
        from rag.generator import ResponseGenerator

        logger.info("Initialising RAG system for evaluation …")

        processor = DocumentProcessor(BASE_DIR)
        documents = processor.load_all()

        vs = VectorStoreManager(persist_dir=CHROMA_DB_DIR, api_key=api_key)

        if not vs.is_populated():
            logger.info("Building vector index …")
            chunker = SmartChunker(chunk_size=800, chunk_overlap=150)
            chunks = chunker.chunk_documents(documents)
            vs.add_chunks(chunks)

        self.retriever = HybridRetriever(vector_store=vs, top_k=6)
        self.retriever.build_bm25_index()
        self.reasoner = MultiDocReasoner()
        self.generator = ResponseGenerator(api_key=api_key)

        logger.info("RAG system ready for evaluation.")

    def load_test_queries(self) -> list[dict]:
        """Load test queries, handling the malformed JSON in test_queries.json."""
        with open(TEST_QUERIES_PATH, encoding="utf-8") as f:
            raw = f.read()

        # Try standard JSON parse first
        try:
            data = json.loads(raw)
            return data.get("test_queries", [])
        except json.JSONDecodeError as e:
            logger.warning("test_queries.json has JSON error: %s — attempting repair", e)

        # The file has a broken line: `  }notes": "..."` near the first query.
        # We extract individual query objects using a regex-based approach.
        import re
        # Find all JSON objects in the test_queries array
        # Strategy: find each {"id": "query_XXX", ...} block
        queries = []
        # Use a simple approach: split on '{"id": "query_' pattern
        pattern = re.compile(r'\{\s*"id"\s*:\s*"query_\d+".*?(?=\s*,\s*\{\s*"id"\s*:|\s*\]\s*,?\s*"evaluation_)', re.DOTALL)
        matches = pattern.findall(raw)

        for match in matches:
            # Clean up the match
            text = match.strip().rstrip(',').strip()
            try:
                obj = json.loads(text)
                queries.append(obj)
            except json.JSONDecodeError:
                # Try to extract just the key fields we need
                id_m = re.search(r'"id"\s*:\s*"([^"]+)"', text)
                query_m = re.search(r'"query"\s*:\s*"([^"]+)"', text)
                diff_m = re.search(r'"difficulty"\s*:\s*"([^"]+)"', text)
                type_m = re.search(r'"query_type"\s*:\s*"([^"]+)"', text)
                # Extract expected_sources array
                src_m = re.search(r'"expected_sources"\s*:\s*\[([^\]]+)\]', text)
                sources = []
                if src_m:
                    sources = re.findall(r'"([^"]+)"', src_m.group(1))
                # Extract expected_answer_contains array
                ans_m = re.search(r'"expected_answer_contains"\s*:\s*\[([^\]]+)\]', text)
                contains = []
                if ans_m:
                    contains = re.findall(r'"([^"]+)"', ans_m.group(1))

                if id_m and query_m:
                    queries.append({
                        "id": id_m.group(1),
                        "query": query_m.group(1),
                        "difficulty": diff_m.group(1) if diff_m else "unknown",
                        "query_type": type_m.group(1) if type_m else "general",
                        "expected_sources": sources,
                        "expected_answer_contains": contains,
                    })

        if queries:
            logger.info("Repaired JSON: extracted %d test queries", len(queries))
        else:
            # Last resort: hardcode the 12 known queries from the file
            logger.warning("JSON repair failed — using hardcoded queries")
            queries = [
                {"id": "query_001", "query": "How do I create a CloudSync account?", "difficulty": "easy", "query_type": "factual", "expected_sources": ["doc_001"], "expected_answer_contains": ["cloudsync.com/signup", "email address", "confirmation email"]},
                {"id": "query_002", "query": "My files aren't syncing between devices, what should I do?", "difficulty": "medium", "query_type": "troubleshooting", "expected_sources": ["doc_002", "ticket_002"], "expected_answer_contains": ["internet connection", "system tray", "restart application"]},
                {"id": "query_003", "query": "I was charged for Pro but don't remember upgrading", "difficulty": "medium", "query_type": "billing_issue", "expected_sources": ["doc_003", "ticket_003"], "expected_answer_contains": ["billing history", "account settings", "refund policy"]},
                {"id": "query_004", "query": "How can I access previous versions of my files?", "difficulty": "easy", "query_type": "feature_usage", "expected_sources": ["doc_004"], "expected_answer_contains": ["version history", "right-click", "30 days", "Pro accounts"]},
                {"id": "query_005", "query": "CloudSync is running very slowly, how do I fix this?", "difficulty": "hard", "query_type": "performance", "expected_sources": ["doc_004", "ticket_004"], "expected_answer_contains": ["bandwidth throttling", "settings", "network", "version"]},
                {"id": "query_006", "query": "What are the differences between Free and Pro accounts?", "difficulty": "easy", "query_type": "comparison", "expected_sources": ["doc_001", "doc_003", "doc_004"], "expected_answer_contains": ["5GB", "unlimited storage", "$9.99", "version history"]},
                {"id": "query_007", "query": "How do I share folders with other people?", "difficulty": "medium", "query_type": "feature_usage", "expected_sources": ["doc_004"], "expected_answer_contains": ["right-click", "share", "email addresses", "permission levels"]},
                {"id": "query_008", "query": "The mobile app keeps crashing when I upload photos", "difficulty": "hard", "query_type": "technical_issue", "expected_sources": ["doc_005", "ticket_006"], "expected_answer_contains": ["large photos", "memory", "app version", "update"]},
                {"id": "query_009", "query": "Can I use CloudSync API to integrate with my application?", "difficulty": "medium", "query_type": "developer", "expected_sources": ["doc_007"], "expected_answer_contains": ["REST API", "OAuth", "rate limits", "SDK"]},
                {"id": "query_010", "query": "I accepted a shared folder invitation but can't see the folder", "difficulty": "hard", "query_type": "known_issue", "expected_sources": ["ticket_005"], "expected_answer_contains": ["known issue", "development team", "UI bug"]},
                {"id": "query_011", "query": "How secure is my data in CloudSync?", "difficulty": "medium", "query_type": "security", "expected_sources": ["doc_006"], "expected_answer_contains": ["AES-256", "encryption", "zero-knowledge", "two-factor"]},
                {"id": "query_012", "query": "What happens if I cancel my Pro subscription?", "difficulty": "easy", "query_type": "cancellation", "expected_sources": ["doc_003"], "expected_answer_contains": ["end of billing period", "downgrade", "5GB limit", "read-only"]},
            ]
        return queries

    def evaluate_query(self, test_case: dict) -> QueryResult:
        query = test_case["query"]
        query_id = test_case["id"]
        expected_sources: list[str] = test_case.get("expected_sources", [])
        expected_contains: list[str] = test_case.get("expected_answer_contains", [])
        difficulty = test_case.get("difficulty", "unknown")

        start = time.time()
        query_type = self.retriever.classify_query(query)
        chunks = self.retriever.retrieve(query)
        context = self.reasoner.build_context(chunks)
        response = self.generator.generate(query, context, query_type=query_type)
        latency = round(time.time() - start, 2)

        retrieved_doc_ids = list({c.doc_id for c in chunks})

        # Compute source precision & recall
        expected_set = set(expected_sources)
        retrieved_set = set(retrieved_doc_ids)
        tp = expected_set & retrieved_set
        precision = len(tp) / len(retrieved_set) if retrieved_set else 0.0
        recall = len(tp) / len(expected_set) if expected_set else 0.0

        # Compute content coverage — check which expected terms appear in the answer
        answer_lower = response.answer.lower()
        found = [t for t in expected_contains if t.lower() in answer_lower]
        missing = [t for t in expected_contains if t.lower() not in answer_lower]
        coverage = len(found) / len(expected_contains) if expected_contains else 1.0

        return QueryResult(
            query_id=query_id,
            query=query,
            query_type=query_type,
            difficulty=difficulty,
            expected_sources=expected_sources,
            retrieved_sources=retrieved_doc_ids,
            answer=response.answer,
            confidence=response.confidence,
            citations=response.citations,
            has_conflicts=response.has_conflicts,
            has_pending_issues=response.has_pending_issues,
            insufficient_info=response.insufficient_info,
            latency_seconds=latency,
            source_precision=round(precision, 3),
            source_recall=round(recall, 3),
            expected_terms_found=found,
            expected_terms_missing=missing,
            content_coverage=round(coverage, 3),
        )

    def run(self) -> EvaluationReport:
        test_cases = self.load_test_queries()
        logger.info("Running evaluation on %d queries …", len(test_cases))
        results: list[QueryResult] = []

        for i, tc in enumerate(test_cases, start=1):
            logger.info("[%d/%d] Evaluating: %s", i, len(test_cases), tc["id"])
            try:
                result = self.evaluate_query(tc)
                results.append(result)
                logger.info(
                    "  → confidence=%.2f | recall=%.2f | coverage=%.2f | %.1fs",
                    result.confidence,
                    result.source_recall,
                    result.content_coverage,
                    result.latency_seconds,
                )
            except Exception as e:
                logger.error("Failed on %s: %s", tc["id"], e)
            
            # Sleep to respect Gemini API Free Tier rate limits (5 RPM)
            if i < len(test_cases):
                import time
                time.sleep(15)

        # Aggregate metrics
        n = len(results)
        avg_conf = sum(r.confidence for r in results) / n if n else 0
        avg_prec = sum(r.source_precision for r in results) / n if n else 0
        avg_rec = sum(r.source_recall for r in results) / n if n else 0
        avg_cov = sum(r.content_coverage for r in results) / n if n else 0
        avg_lat = sum(r.latency_seconds for r in results) / n if n else 0
        insuff = sum(1 for r in results if r.insufficient_info)

        report = EvaluationReport(
            generated_at=datetime.now().isoformat(),
            total_queries=n,
            avg_confidence=round(avg_conf, 3),
            avg_source_precision=round(avg_prec, 3),
            avg_source_recall=round(avg_rec, 3),
            avg_content_coverage=round(avg_cov, 3),
            avg_latency_seconds=round(avg_lat, 2),
            insufficient_info_count=insuff,
            results=results,
        )
        return report


# ─────────────────────────────────────────────────────────────────────────────
# Report writers
# ─────────────────────────────────────────────────────────────────────────────

def write_json_report(report: EvaluationReport) -> None:
    data = asdict(report)
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info("JSON report saved to %s", REPORT_JSON)


def write_markdown_report(report: EvaluationReport) -> None:
    lines: list[str] = []
    lines.append("# GulzarSoft RAG System — Evaluation Report")
    lines.append(f"\n_Generated: {report.generated_at}_\n")

    lines.append("## Summary Metrics\n")
    lines.append(f"| Metric | Value |")
    lines.append(f"|--------|-------|")
    lines.append(f"| Total queries evaluated | {report.total_queries} |")
    lines.append(f"| Average confidence | {report.avg_confidence:.1%} |")
    lines.append(f"| Average source precision | {report.avg_source_precision:.1%} |")
    lines.append(f"| Average source recall | {report.avg_source_recall:.1%} |")
    lines.append(f"| Average content coverage | {report.avg_content_coverage:.1%} |")
    lines.append(f"| Average latency | {report.avg_latency_seconds:.1f}s |")
    lines.append(f"| 'I don't know' responses | {report.insufficient_info_count} / {report.total_queries} |")

    lines.append("\n## Per-Query Results\n")
    lines.append("| ID | Query | Type | Difficulty | Conf | Prec | Recall | Coverage | Latency |")
    lines.append("|----|-------|------|-----------|------|------|--------|----------|---------|")
    for r in report.results:
        lines.append(
            f"| {r.query_id} | {r.query[:50]}… | {r.query_type} | {r.difficulty} "
            f"| {r.confidence:.0%} | {r.source_precision:.0%} | {r.source_recall:.0%} "
            f"| {r.content_coverage:.0%} | {r.latency_seconds}s |"
        )

    lines.append("\n## Detailed Results\n")
    for r in report.results:
        lines.append(f"### {r.query_id}: {r.query}")
        lines.append(f"- **Type:** {r.query_type} | **Difficulty:** {r.difficulty}")
        lines.append(f"- **Expected sources:** {', '.join(r.expected_sources)}")
        lines.append(f"- **Retrieved sources:** {', '.join(r.retrieved_sources)}")
        lines.append(f"- **Confidence:** {r.confidence:.0%}")
        lines.append(f"- **Source precision:** {r.source_precision:.0%} | **Recall:** {r.source_recall:.0%}")
        lines.append(f"- **Content coverage:** {r.content_coverage:.0%}")
        if r.expected_terms_missing:
            lines.append(f"- **Missing expected terms:** {', '.join(r.expected_terms_missing)}")
        if r.has_conflicts:
            lines.append("- ⚠ **Version conflict detected**")
        if r.has_pending_issues:
            lines.append("- ⚠ **Pending/unresolved issue**")
        if r.insufficient_info:
            lines.append("- ❌ **Insufficient information response**")
        lines.append(f"\n**Answer (excerpt):**\n> {r.answer[:300]}…\n")
        if r.citations:
            lines.append("**Citations:**")
            for c in r.citations:
                lines.append(f"  - {c}")
        lines.append("")

    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Markdown report saved to %s", REPORT_MD)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        logger.error("GEMINI_API_KEY not found. Set it in .env file.")
        sys.exit(1)

    evaluator = RAGEvaluator(api_key=api_key)
    report = evaluator.run()
    write_json_report(report)
    write_markdown_report(report)

    print("\n" + "═" * 60)
    print("  EVALUATION COMPLETE")
    print("═" * 60)
    print(f"  Queries evaluated   : {report.total_queries}")
    print(f"  Avg confidence      : {report.avg_confidence:.1%}")
    print(f"  Avg source recall   : {report.avg_source_recall:.1%}")
    print(f"  Avg content coverage: {report.avg_content_coverage:.1%}")
    print(f"  Avg latency         : {report.avg_latency_seconds:.1f}s")
    print(f"  Reports saved:")
    print(f"    → {REPORT_JSON}")
    print(f"    → {REPORT_MD}")
    print("═" * 60)


if __name__ == "__main__":
    main()
