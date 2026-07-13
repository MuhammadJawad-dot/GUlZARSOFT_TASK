# GulzarSoft Customer Support RAG System

> **Retrieval-Augmented Generation for Customer Support**  
> GulzarSoft Employee Evaluation Task — AI Engineering

---

## Overview

A full RAG pipeline that helps customer support agents quickly retrieve accurate information from product documentation and historical support tickets to answer customer queries.

**Tech Stack:**  
- **LLM:** Google Gemini 2.5-flash  
- **Embeddings:** Gemini `gemini-embedding-001`  
- **Vector DB:** ChromaDB (persistent) with numpy fallback (auto-detected)  
- **Keyword Search:** BM25 (rank-bm25)  
- **Framework:** LangChain + FastAPI  

---

## Architecture

```
JSON Data Sources
  ├── product_docs.json     (7 product docs)
  └── support_tickets.json  (8 support tickets)
         │
         ▼
   DocumentProcessor
   (loads & normalises with metadata)
         │
         ▼
     SmartChunker
   (800-char chunks, step-preserving, overlapping)
         │
         ▼
  VectorStoreManager
  (Gemini embeddings → ChromaDB or Numpy fallback)
         │
         ▼
   HybridRetriever ◄──────────── User Query
   ├── Query Classification
   ├── Synonym Expansion
   ├── Negation Handling
   ├── Semantic Search (ChromaDB cosine)
   ├── BM25 Keyword Search
   ├── RRF Fusion (Reciprocal Rank Fusion)
   └── Re-ranking (recency + priority + type)
         │
         ▼
  MultiDocReasoner            ← Complexity Challenge B
  (version conflict detection, pending issue flags,
   structured multi-source context)
         │
         ▼
  ResponseGenerator (Gemini 1.5-flash)
  ├── Citations [doc_id] / [ticket_id]
  ├── Confidence score (0–1)
  ├── Conflict warnings
  └── Pending issue notices
```

---

## Part 1 — Document Processing & Indexing

| Component | File | Description |
|-----------|------|-------------|
| `DocumentProcessor` | `rag/document_processor.py` | Loads both JSON files, creates `Document` objects with full metadata |
| `SmartChunker` | `rag/chunker.py` | Preserves numbered steps & section headers; 800-char chunks with 150-char overlap |
| `VectorStoreManager` | `rag/vector_store.py` | Persistent ChromaDB with Gemini embeddings; batch upsert; cosine similarity |

**Why ChromaDB?**  
- Native metadata filtering (version, type, status)  
- Persistent local storage — index built once, reused on restart  
- Direct LangChain integration  
- No infrastructure required (unlike Qdrant/Pinecone)  

---

## Part 2 — Smart Retrieval

| Feature | Implementation |
|---------|----------------|
| Query classification | Keyword-based intent detection (8 categories) |
| Synonym expansion | 12 term expansions (slow→performance, sync→synchronization, …) |
| Negation handling | Detects negation words, boosts resolved tickets |
| Semantic search | ChromaDB cosine similarity (top-12 candidates) |
| Keyword search | BM25Okapi over all stored chunks |
| Hybrid fusion | Reciprocal Rank Fusion (RRF, k=60) with 1.2× semantic weight |
| Re-ranking | Recency (exp decay), priority (high=+0.08), type relevance (+0.10) |

---

## Part 3 — Response Generation

- **Citations:** Every claim linked to `[doc_001]` / `[ticket_002]` source IDs  
- **Confidence:** LLM self-reports score 0.0–1.0; displayed as 🟢/🟡/🔴  
- **Insufficient info:** Standardised "I don't have enough information…" response  
- **Conflict handling:** Version conflicts flagged with `⚠` note  
- **Pending issues:** Unresolved tickets surfaced with `⚠` notice  

---

## Complexity Challenge — B: Multi-Document Reasoning

`rag/multi_doc_reasoner.py` implements explicit multi-source synthesis:

1. **Groups** retrieved chunks by parent document ID  
2. **Detects version conflicts** when sources reference different versions (e.g. v2.0 vs v2.1)  
3. **Surfaces pending tickets** — flags issues that haven't been resolved yet  
4. **Builds structured context** with labelled source blocks shown to the LLM:

```
--- SOURCE 1: [doc_001] Getting Started with CloudSync | Product Documentation (v2.1) ---
...content...

--- SOURCE 2: [doc_003] Account Management and Billing | Product Documentation (v2.1) ---
...content...
```

This allows queries like *"What are the differences between Free and Pro?"* to correctly synthesise from `doc_001` + `doc_003` + `doc_004`.

---

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Key

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Run the System

**Interactive CLI (recommended for first run):**
```bash
python main.py
```

**One-shot query:**
```bash
python main.py --query "How do I create a CloudSync account?"
```

**Force rebuild of vector index:**
```bash
python main.py --rebuild
```

**Run evaluation:**
```bash
python evaluate.py
```

---

## Project Structure

```
gulzarsoft_task/
├── main.py                    # CLI entry point
├── evaluate.py                # Automated evaluation runner
├── requirements.txt           # Project dependencies
├── .env                       # API keys (not committed)
│
├── rag/                       # Core RAG module
│   ├── __init__.py
│   ├── document_processor.py  # Part 1: Load & parse JSON docs
│   ├── chunker.py             # Part 1: Intelligent chunking
│   ├── vector_store.py        # Part 1: ChromaDB + Gemini embeddings
│   ├── retriever.py           # Part 2: Hybrid retrieval + re-ranking
│   ├── multi_doc_reasoner.py  # Complexity B: Multi-doc synthesis
│   └── generator.py           # Part 3: Response generation + citations
│
├── chroma_db/                 # Persistent vector index (auto-created)
├── evaluation_report.json     # Auto-generated evaluation results
├── evaluation_report.md       # Human-readable evaluation report
│
└── data/                      # Source datasets
    ├── product_docs.json
    ├── support_tickets.json
    └── test_queries.json
```

---

## Evaluation Metrics

The `evaluate.py` script runs all 12 test queries and reports:

| Metric | Description |
|--------|-------------|
| **Confidence** | LLM's self-assessed answer quality (0–1) |
| **Source Precision** | Fraction of retrieved docs that are expected |
| **Source Recall** | Fraction of expected docs that were retrieved |
| **Content Coverage** | Fraction of expected answer terms found in response |
| **Latency** | End-to-end response time per query |

---

## Assumptions & Work Log

### Assumptions

1. The Gemini API key has access to both `gemini-1.5-flash` and `text-embedding-004`
2. Internet connection is available for API calls (not an offline system)
3. ChromaDB persists to the local `chroma_db/` directory
4. The JSON data files are in the same directory as `main.py`

### Design Decisions

| Decision | Rationale |
|----------|-----------|
| ChromaDB over FAISS | Metadata filtering, persistence, no infra needed |
| RRF fusion | Standard, tuning-free hybrid search merger |
| Multi-Doc Reasoning | Best fits the test queries (many require 2–3 sources) |
| gemini-1.5-flash | Fast, cost-effective, strong reasoning for RAG tasks |
| text-embedding-004 | Google's latest high-quality embedding model |
| chunk_size=800 | Balances semantic coherence with retrieval precision |
| top_k=6 | Enough for multi-doc queries without overwhelming the context |

### Work Log

1. **Read requirements** — Analysed PDF task, data files, test queries
2. **Architecture design** — Chose ChromaDB + Hybrid Retrieval + Multi-Doc Reasoning
3. **Part 1** — Built `DocumentProcessor`, `SmartChunker`, `VectorStoreManager`
4. **Part 2** — Built `HybridRetriever` with BM25 + semantic + RRF + re-ranking
5. **Complexity Challenge B** — Built `MultiDocReasoner` with conflict/pending detection
6. **Part 3** — Built `ResponseGenerator` with citations, confidence, graceful handling
7. **CLI + Evaluation** — Built `main.py` and `evaluate.py`
8. **Testing & validation** — Verified against test queries

---

## Contact

Submitted for GulzarSoft Employee Evaluation Task (AI-RAG)  
Email: zainali.offical789@gmail.com
