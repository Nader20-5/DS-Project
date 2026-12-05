"""Member 2: search_lending_policies(query, k) -> dict (see CONTRACTS.md)."""

import os
import chromadb
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DIR = os.path.join(PROJECT_ROOT, "artifacts", "chroma_db")
COLLECTION_NAME = "lending_policies"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

_collection = None
_embedder = None


def _get_resources():
    """Load ChromaDB collection and embedding model once."""
    global _collection, _embedder
    if _collection is None:
        if not os.path.isdir(CHROMA_DIR):
            raise FileNotFoundError(
                f"ChromaDB not found at {CHROMA_DIR}. Run scripts/build_chroma.py first."
            )
        _collection = chromadb.PersistentClient(path=CHROMA_DIR).get_collection(name=COLLECTION_NAME)
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _collection, _embedder


def search_lending_policies(query: str, k: int = 3) -> dict:
    """Search lending policy documents for explanations, rules, DTI guidance, and repayment tips.

    Args:
        query: Non-empty search query (max 500 characters).
        k: Number of top matching chunks to return (integer from 1 to 5, default 3).
    """
    try:
        if not isinstance(query, str) or not query.strip():
            return {"status": "error", "message": "query must not be empty"}
        if len(query) > 500:
            return {"status": "error", "message": "query must be at most 500 characters"}
        if isinstance(k, bool) or not isinstance(k, int) or not (1 <= k <= 5):
            return {"status": "error", "message": "k must be an integer between 1 and 5"}

        clean_query = query.strip()
        collection, embedder = _get_resources()
        total = collection.count()
        if total == 0:
            return {"status": "ok", "query": clean_query, "results": []}

        query_emb = embedder.encode([clean_query], normalize_embeddings=True).tolist()
        raw = collection.query(
            query_embeddings=query_emb,
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )

        results = []
        for doc, meta, dist in zip(raw["documents"][0], raw["metadatas"][0], raw["distances"][0]):
            score = round(max(0.0, min(1.0, 1.0 - float(dist))), 4)
            results.append({"text": doc, "source": (meta or {}).get("source", "unknown"), "score": score})

        results.sort(key=lambda item: item["score"], reverse=True)
        return {"status": "ok", "query": clean_query, "results": results}

    except Exception as e:
        return {"status": "error", "message": f"RAG search error: {str(e)}"}


if __name__ == "__main__":
    import json

    print(json.dumps(search_lending_policies("how to reduce debt to income ratio", k=3), indent=2))
    print(json.dumps(search_lending_policies("", k=3), indent=2))
    print(json.dumps(search_lending_policies("what is DTI", k=10), indent=2))
