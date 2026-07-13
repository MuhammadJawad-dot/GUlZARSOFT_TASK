"""
smoke_test.py — Quick non-interactive end-to-end test
"""
import os, sys
sys.path.insert(0, '.')
from dotenv import load_dotenv
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("ERROR: GEMINI_API_KEY not set")
    sys.exit(1)

print("=" * 60)
print("  SMOKE TEST — GulzarSoft RAG System")
print("=" * 60)

# 1. Document processing
print("\n[1] Loading documents...")
from rag.document_processor import DocumentProcessor
proc = DocumentProcessor(".")
docs = proc.load_all()
print(f"    ✅ Loaded {len(docs)} documents ({sum(1 for d in docs if d.source_type=='product_doc')} docs, {sum(1 for d in docs if d.source_type=='support_ticket')} tickets)")

# 2. Chunking
print("\n[2] Chunking documents...")
from rag.chunker import SmartChunker
chunker = SmartChunker(chunk_size=800, chunk_overlap=150)
chunks = chunker.chunk_documents(docs)
print(f"    ✅ Created {len(chunks)} chunks")

# 3. Vector store
print("\n[3] Building ChromaDB vector store + Gemini embeddings...")
from rag.vector_store import VectorStoreManager
vs = VectorStoreManager(persist_dir="./chroma_db", api_key=api_key)
if not vs.is_populated():
    vs.add_chunks(chunks)
    print(f"    ✅ Indexed {len(chunks)} chunks into ChromaDB")
else:
    print(f"    ✅ Using existing index ({vs._collection.count()} items)")

# 4. BM25 + retriever
print("\n[4] Building BM25 index...")
from rag.retriever import HybridRetriever
retriever = HybridRetriever(vs, top_k=6)
retriever.build_bm25_index()
print(f"    ✅ BM25 index built")

# 5. Test retrieval
test_query = "What are the differences between Free and Pro accounts?"
print(f"\n[5] Test retrieval: '{test_query}'")
query_type = retriever.classify_query(test_query)
print(f"    Query classified as: {query_type}")
results = retriever.retrieve(test_query)
print(f"    Retrieved {len(results)} chunks:")
for r in results:
    print(f"      - [{r.doc_id}] score={r.final_score:.4f} | {r.title[:50]}")

# 6. Multi-doc reasoning
print("\n[6] Building multi-doc context...")
from rag.multi_doc_reasoner import MultiDocReasoner
reasoner = MultiDocReasoner()
ctx = reasoner.build_context(results)
print(f"    Sources involved: {ctx.doc_ids}")
print(f"    Has conflicts: {ctx.has_conflicts}")
print(f"    Has pending issues: {ctx.has_pending_issues}")

# 7. Response generation
print("\n[7] Generating response with Gemini 1.5-flash...")
from rag.generator import ResponseGenerator
gen = ResponseGenerator(api_key=api_key)
response = gen.generate(test_query, ctx, query_type=query_type)

print("\n" + "=" * 60)
print("  RESPONSE")
print("=" * 60)
print(response.format_for_display())
print("\n" + "=" * 60)
print(f"  Confidence: {response.confidence:.0%}")
print(f"  Citations: {response.citations}")
print(f"  Sources used: {response.sources_used}")
print(f"  Insufficient info: {response.insufficient_info}")
print("=" * 60)
print("\n✅ SMOKE TEST PASSED — System is working end-to-end!")
