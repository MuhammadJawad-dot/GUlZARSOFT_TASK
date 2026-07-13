import sys, os
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')
from dotenv import load_dotenv
load_dotenv()
api_key = os.getenv('GEMINI_API_KEY')

print('=== Step 1: Loading documents ===')
from rag.document_processor import DocumentProcessor
proc = DocumentProcessor('.')
docs = proc.load_all()
print(f'Loaded {len(docs)} documents')

print('=== Step 2: Chunking ===')
from rag.chunker import SmartChunker
chunker = SmartChunker()
chunks = chunker.chunk_documents(docs)
print(f'Created {len(chunks)} chunks')

print('=== Step 3: Vector Store ===')
from rag.vector_store import VectorStoreManager
vs = VectorStoreManager(persist_dir='./chroma_db', api_key=api_key)
print(f'Backend: {vs.backend}')
if not vs.is_populated():
    print('Indexing chunks (calling Gemini embeddings)...')
    vs.add_chunks(chunks)
    print(f'Indexed {len(chunks)} chunks')
else:
    print('Using existing index')

print('=== Step 4: BM25 + Retrieval ===')
from rag.retriever import HybridRetriever
retriever = HybridRetriever(vs, top_k=6)
retriever.build_bm25_index()
print('BM25 index built')

query = 'What are the differences between Free and Pro accounts?'
results = retriever.retrieve(query)
print(f'Retrieved {len(results)} chunks for query')
for r in results:
    print(f'  [{r.doc_id}] score={r.final_score:.4f} | {r.title[:40]}')

print('=== Step 5: Multi-doc Reasoning ===')
from rag.multi_doc_reasoner import MultiDocReasoner
reasoner = MultiDocReasoner()
ctx = reasoner.build_context(results)
print(f'Sources: {ctx.doc_ids}')
print(f'Has conflicts: {ctx.has_conflicts}')
print(f'Has pending: {ctx.has_pending_issues}')

print('=== Step 6: Response Generation ===')
from rag.generator import ResponseGenerator
gen = ResponseGenerator(api_key=api_key)
query_type = retriever.classify_query(query)
response = gen.generate(query, ctx, query_type=query_type)
print(f'Confidence: {response.confidence:.0%}')
print(f'Citations: {response.citations}')
print()
print('ANSWER:')
print(response.answer[:500])
print()
print('=== PIPELINE OK ===')
