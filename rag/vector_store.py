"""
vector_store.py
───────────────
Part 1 – Vector Database

Implements a persistent vector store using ChromaDB when available.
Falls back to a pure-Python numpy-based store for Python 3.14+ compatibility
(where chromadb's native extensions may not yet support the new ABI).

Both implementations expose the same interface so the rest of the codebase
is unaffected.

Embeddings: Gemini text-embedding-004 via LangChain.
Storage:    ChromaDB PersistentClient (preferred) or NumpyVectorStore (fallback).
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from pathlib import Path
from typing import Any, List

import numpy as np
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from .chunker import Chunk

logger = logging.getLogger(__name__)

# Type aliases
Documents = List[str]
Embeddings = List[List[float]]

COLLECTION_ALL = "all_documents"


# ─────────────────────────────────────────────────────────────────────────────
# Gemini Embedding Function
# ─────────────────────────────────────────────────────────────────────────────

class GeminiEmbeddingFunction:
    """
    Wraps LangChain's GoogleGenerativeAIEmbeddings.
    Compatible with both ChromaDB's EmbeddingFunction protocol and our
    custom numpy-based vector store.
    """

    def __init__(self, api_key: str, model: str = "models/gemini-embedding-001"):
        self._embedder = GoogleGenerativeAIEmbeddings(
            model=model,
            google_api_key=api_key,
        )
        self._model = model

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002
        logger.debug("Embedding %d document(s) via Gemini …", len(input))
        return self._embedder.embed_documents(list(input))

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        return self._embedder.embed_query(text)


# ─────────────────────────────────────────────────────────────────────────────
# Pure-Python numpy-based vector store (fallback)
# ─────────────────────────────────────────────────────────────────────────────

class NumpyVectorStore:
    """
    Lightweight in-process vector store using numpy for cosine similarity.
    Persists to disk via pickle. Used when chromadb is unavailable or
    incompatible with the current Python version.
    """

    def __init__(self, persist_path: Path):
        self._path = persist_path / "numpy_store.pkl"
        self._ids: list[str] = []
        self._documents: list[str] = []
        self._metadatas: list[dict] = []
        self._embeddings: np.ndarray = np.empty((0,), dtype=np.float32)
        self._load()

    def count(self) -> int:
        return len(self._ids)

    def upsert(
        self,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
    ) -> None:
        """Insert or update entries."""
        for i, (id_, doc, emb, meta) in enumerate(
            zip(ids, documents, embeddings, metadatas)
        ):
            if id_ in self._ids:
                idx = self._ids.index(id_)
                self._documents[idx] = doc
                self._metadatas[idx] = meta
                self._embeddings[idx] = np.array(emb, dtype=np.float32)
            else:
                self._ids.append(id_)
                self._documents.append(doc)
                self._metadatas.append(meta)
                vec = np.array(emb, dtype=np.float32)
                if self._embeddings.size == 0:
                    self._embeddings = vec.reshape(1, -1)
                else:
                    self._embeddings = np.vstack([self._embeddings, vec])
        self._save()

    def query(
        self,
        query_embeddings: list[list[float]],
        n_results: int = 10,
    ) -> dict:
        """Return top-n results by cosine similarity."""
        if not self._ids:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        q = np.array(query_embeddings[0], dtype=np.float32)
        # Cosine similarity
        norms = np.linalg.norm(self._embeddings, axis=1, keepdims=True)
        q_norm = np.linalg.norm(q)
        if q_norm == 0 or np.any(norms == 0):
            scores = np.zeros(len(self._ids))
        else:
            scores = (self._embeddings @ q) / (norms.ravel() * q_norm + 1e-10)

        n = min(n_results, len(self._ids))
        top_indices = np.argsort(scores)[::-1][:n]

        return {
            "ids": [[self._ids[i] for i in top_indices]],
            "documents": [[self._documents[i] for i in top_indices]],
            "metadatas": [[self._metadatas[i] for i in top_indices]],
            "distances": [[float(1.0 - scores[i]) for i in top_indices]],
        }

    def get_all(self) -> dict:
        """Return all stored entries."""
        return {
            "ids": list(self._ids),
            "documents": list(self._documents),
            "metadatas": list(self._metadatas),
        }

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "wb") as f:
            pickle.dump(
                {
                    "ids": self._ids,
                    "documents": self._documents,
                    "metadatas": self._metadatas,
                    "embeddings": self._embeddings,
                },
                f,
            )

    def _load(self) -> None:
        if self._path.exists():
            with open(self._path, "rb") as f:
                data = pickle.load(f)
            self._ids = data["ids"]
            self._documents = data["documents"]
            self._metadatas = data["metadatas"]
            self._embeddings = data["embeddings"]
            logger.info(
                "Loaded %d vectors from %s", len(self._ids), self._path
            )


# ─────────────────────────────────────────────────────────────────────────────
# VectorStoreManager — unified interface
# ─────────────────────────────────────────────────────────────────────────────

class VectorStoreManager:
    """
    Creates and manages a persistent vector store.

    Attempts to use ChromaDB first. If chromadb is unavailable or fails to
    initialise (e.g. Python 3.14 ABI incompatibility), falls back automatically
    to a pure-Python numpy-based store.

    All public methods are identical regardless of the backend used.

    Parameters
    ----------
    persist_dir : directory where the vector store data is saved
    api_key     : Google Gemini API key
    """

    def __init__(self, persist_dir: str | Path, api_key: str):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self._embedding_fn = GeminiEmbeddingFunction(api_key=api_key)
        self._backend: str = "numpy"  # will be set below
        self._chroma_col = None       # chromadb collection handle (if used)
        self._numpy_store: NumpyVectorStore | None = None

        self._init_backend()

    def _init_backend(self) -> None:
        """Try chromadb first; fall back to numpy on any error."""
        try:
            import chromadb  # noqa: PLC0415
            client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._chroma_col = client.get_or_create_collection(
                name=COLLECTION_ALL,
                metadata={"hnsw:space": "cosine"},
            )
            self._backend = "chromadb"
            logger.info(
                "Backend: ChromaDB %s — %d items indexed",
                chromadb.__version__,
                self._chroma_col.count(),
            )
        except Exception as e:
            logger.warning(
                "ChromaDB unavailable (%s) — falling back to numpy backend",
                e,
            )
            self._numpy_store = NumpyVectorStore(self.persist_dir)
            self._backend = "numpy"
            logger.info(
                "Backend: NumpyVectorStore — %d items indexed",
                self._numpy_store.count(),
            )

    # ──────────────────────────────────────────────────────────────────────────
    # Indexing
    # ──────────────────────────────────────────────────────────────────────────

    def is_populated(self) -> bool:
        """Return True if the store already contains documents."""
        if self._backend == "chromadb":
            return self._chroma_col.count() > 0  # type: ignore[union-attr]
        return self._numpy_store.count() > 0  # type: ignore[union-attr]

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """
        Embed chunks via Gemini and persist them in the vector store.
        Pre-computes all embeddings, then upserts in batches.
        """
        if not chunks:
            logger.warning("add_chunks called with empty list — nothing to do")
            return

        ids = [c.chunk_id for c in chunks]
        documents = [c.content for c in chunks]
        metadatas = [self._sanitise_metadata(c.metadata) for c in chunks]

        # Embed in batches of 20 to respect Gemini rate limits
        embed_batch = 20
        total = len(chunks)
        all_embeddings: list[list[float]] = []

        for start in range(0, total, embed_batch):
            end = min(start + embed_batch, total)
            logger.debug(
                "Embedding batch %d-%d / %d via Gemini …", start + 1, end, total
            )
            batch = self._embedding_fn(documents[start:end])
            all_embeddings.extend(batch)

        # Upsert in batches of 100
        upsert_batch = 100
        for start in range(0, total, upsert_batch):
            end = min(start + upsert_batch, total)
            if self._backend == "chromadb":
                self._chroma_col.upsert(  # type: ignore[union-attr]
                    ids=ids[start:end],
                    documents=documents[start:end],
                    embeddings=all_embeddings[start:end],
                    metadatas=metadatas[start:end],
                )
            else:
                self._numpy_store.upsert(  # type: ignore[union-attr]
                    ids=ids[start:end],
                    documents=documents[start:end],
                    embeddings=all_embeddings[start:end],
                    metadatas=metadatas[start:end],
                )
            logger.debug("Upserted %d-%d / %d", start + 1, end, total)

        count = (
            self._chroma_col.count()
            if self._backend == "chromadb"
            else self._numpy_store.count()
        )
        logger.info(
            "Indexed %d chunks via %s. Total: %d", total, self._backend, count
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Retrieval
    # ──────────────────────────────────────────────────────────────────────────

    def semantic_search(
        self,
        query: str,
        n_results: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Semantic (vector) search via Gemini query embedding.

        Returns a list of dicts: id, document, metadata, distance, score.
        """
        query_embedding = self._embedding_fn.embed_query(query)

        if self._backend == "chromadb":
            count = self._chroma_col.count()  # type: ignore[union-attr]
            n = min(n_results, count or 1)
            kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": n,
                "include": ["documents", "metadatas", "distances"],
            }
            if where:
                kwargs["where"] = where
            results = self._chroma_col.query(**kwargs)  # type: ignore[union-attr]
            ids = results["ids"][0]
            docs = results["documents"][0]
            metas = results["metadatas"][0]
            distances = results["distances"][0]
        else:
            n = min(n_results, self._numpy_store.count() or 1)
            results = self._numpy_store.query(
                query_embeddings=[query_embedding], n_results=n
            )
            ids = results["ids"][0]
            docs = results["documents"][0]
            metas = results["metadatas"][0]
            distances = results["distances"][0]

        output: list[dict[str, Any]] = []
        for rid, doc, meta, dist in zip(ids, docs, metas, distances):
            score = max(0.0, 1.0 - dist)
            output.append(
                {
                    "id": rid,
                    "document": doc,
                    "metadata": meta,
                    "distance": dist,
                    "score": round(score, 4),
                }
            )
        return output

    def get_embedder(self) -> GeminiEmbeddingFunction:
        """Expose the embedding function for use in the retriever."""
        return self._embedding_fn

    def get_all_chunks(self) -> list[dict[str, Any]]:
        """Return all stored chunks (used to build BM25 index)."""
        if self._backend == "chromadb":
            if self._chroma_col.count() == 0:  # type: ignore[union-attr]
                return []
            result = self._chroma_col.get(  # type: ignore[union-attr]
                include=["documents", "metadatas"]
            )
            return [
                {"id": rid, "document": doc, "metadata": meta}
                for rid, doc, meta in zip(
                    result["ids"], result["documents"], result["metadatas"]
                )
            ]
        else:
            if self._numpy_store.count() == 0:  # type: ignore[union-attr]
                return []
            result = self._numpy_store.get_all()  # type: ignore[union-attr]
            return [
                {"id": rid, "document": doc, "metadata": meta}
                for rid, doc, meta in zip(
                    result["ids"], result["documents"], result["metadatas"]
                )
            ]

    @property
    def backend(self) -> str:
        """Return 'chromadb' or 'numpy'."""
        return self._backend

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _sanitise_metadata(meta: dict[str, Any]) -> dict[str, Any]:
        """
        Metadata values must be str | int | float | bool.
        Convert anything else to strings for compatibility.
        """
        clean: dict[str, Any] = {}
        for k, v in meta.items():
            if isinstance(v, (str, int, float, bool)):
                clean[k] = v
            elif v is None:
                clean[k] = ""
            else:
                clean[k] = str(v)
        return clean
