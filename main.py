"""
main.py
───────
GulzarSoft Customer Support RAG System
Entry point for the interactive CLI.

Usage
─────
    python main.py                  # interactive Q&A
    python main.py --rebuild        # force rebuild of vector index
    python main.py --query "..."    # one-shot query mode

Architecture
────────────
  JSON data -> DocumentProcessor -> SmartChunker
            -> VectorStoreManager (ChromaDB/numpy + Gemini embeddings)
            -> HybridRetriever (semantic + BM25 + RRF + re-rank)
            -> MultiDocReasoner (Complexity Challenge B)
            -> ResponseGenerator (Gemini 2.5-flash + citations)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Configure logging early so all modules inherit it
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("google_genai").setLevel(logging.WARNING)

# Project imports
from rag.document_processor import DocumentProcessor
from rag.chunker import SmartChunker
from rag.vector_store import VectorStoreManager
from rag.retriever import HybridRetriever
from rag.multi_doc_reasoner import MultiDocReasoner
from rag.generator import ResponseGenerator

# Configuration
BASE_DIR = Path(__file__).parent
CHROMA_DB_DIR = BASE_DIR / "chroma_db"


def build_system(api_key: str, force_rebuild: bool = False):
    """
    Initialise all RAG components.

    If the vector store already contains documents and force_rebuild is False,
    the existing index is reused (fast startup).
    """
    print("=" * 60)
    print("  GulzarSoft Customer Support RAG System")
    print("  Powered by Gemini 3.5-flash + gemini-embedding")
    print("=" * 60)

    # 1. Document Processing
    print("[1/3] Loading knowledge base...")
    processor = DocumentProcessor(BASE_DIR)
    documents = processor.load_all()

    # 2. Vector Store
    print("[2/3] Connecting to vector database...")
    vs = VectorStoreManager(persist_dir=CHROMA_DB_DIR, api_key=api_key)

    # 3. Chunking + Indexing (only when needed)
    if force_rebuild or not vs.is_populated():
        print("      Indexing documents (this may take a moment)...")
        chunker = SmartChunker(chunk_size=800, chunk_overlap=150)
        chunks = chunker.chunk_documents(documents)

        vs.add_chunks(chunks)

    # 4. Retriever
    print("[3/3] Initialising AI search engine...")
    retriever = HybridRetriever(vector_store=vs, top_k=6)
    retriever.build_bm25_index()

    # 5. Multi-doc reasoner + Response generator
    reasoner = MultiDocReasoner()
    generator = ResponseGenerator(api_key=api_key)

    print("System ready!\n")
    return retriever, reasoner, generator


def answer_query(
    query: str,
    retriever: HybridRetriever,
    reasoner: MultiDocReasoner,
    generator: ResponseGenerator,
) -> None:
    """Run a single query through the full RAG pipeline and print the result cleanly."""
    
    # Show typing indicator / thought process placeholder
    print("Bot is thinking...")

    # Retrieval
    query_type = retriever.classify_query(query)
    chunks = retriever.retrieve(query)

    if not chunks:
        print("\nCloudSync Bot: I'm sorry, I couldn't find any information about that in the knowledge base.\n")
        return

    # Multi-doc reasoning
    context = reasoner.build_context(chunks)

    # Generation
    response = generator.generate(query, context, query_type=query_type)

    # Display
    print("\nCloudSync Bot:")
    print(response.format_for_display())
    print()


def run_cli(
    retriever: HybridRetriever,
    reasoner: MultiDocReasoner,
    generator: ResponseGenerator,
) -> None:
    """Interactive command-line Q&A loop."""
    print("\n" + "=" * 60)
    print("  CloudSync Customer Support Assistant")
    print("  Type 'exit' or 'quit' to stop")
    print("  Type 'help' to see example questions")
    print("=" * 60 + "\n")

    example_questions = [
        "How do I create a CloudSync account?",
        "My files aren't syncing between devices, what should I do?",
        "What are the differences between Free and Pro accounts?",
        "How secure is my data in CloudSync?",
        "Can I use CloudSync API to integrate with my application?",
    ]

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting ...")
            break

        if not query:
            continue

        if query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if query.lower() == "help":
            print("\nExample questions:")
            for q in example_questions:
                print(f"  - {q}")
            print()
            continue

        answer_query(query, retriever, reasoner, generator)


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="GulzarSoft Customer Support RAG System"
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild of the vector index",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="One-shot query mode -- answer a single question and exit",
    )
    args = parser.parse_args()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("GEMINI_API_KEY not found in .env file.")
        api_key = input("Please enter your Gemini API Key: ").strip()
        if not api_key:
            logger.error("No API key provided. Exiting.")
            sys.exit(1)

    retriever, reasoner, generator = build_system(
        api_key=api_key,
        force_rebuild=args.rebuild,
    )

    if args.query:
        # One-shot mode
        answer_query(args.query, retriever, reasoner, generator)
    else:
        # Interactive CLI mode
        run_cli(retriever, reasoner, generator)


if __name__ == "__main__":
    main()
