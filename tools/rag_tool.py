"""Member 2: search_lending_policies(query, k) -> dict (see CONTRACTS.md)."""

import os
import chromadb
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DIR = os.path.join(PROJECT_ROOT, "artifacts", "chroma_db")
COLLECTION_NAME = "lending_policies"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

_client = None
_collection = None
_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def _get_collection():
    global _client, _collection
    if _collection is None:
        if not os.path.isdir(CHROMA_DIR):
            raise FileNotFoundError(
                f"ChromaDB directory not found at {CHROMA_DIR}. Run scripts/build_chroma.py first."
            )
        _client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = _client.get_collection(name=COLLECTION_NAME)
    return _collection


def search_lending_policies(query: str, k: int = 3) -> dict:
    """Search lending policy documents for explanations, rules, DTI guidance, and repayment tips.

    Args:
        query: Non-empty search query (max 500 characters).
        k: Number of top matching policy chunks to return (integer from 1 to 5, default 3).
    """
    try:
        if not isinstance(query, str) or not query.strip():
            return {"status": "error", "message": "query must not be empty"}

        if len(query) > 500:
            return {"status": "error", "message": "query must be at most 500 characters"}

        if isinstance(k, bool) or not isinstance(k, int) or not (1 <= k <= 5):
            return {"status": "error", "message": "k must be an integer between 1 and 5"}

        clean_query = query.strip()
        collection = _get_collection()
        total_docs = collection.count()
        if total_docs == 0:
            return {"status": "ok", "query": clean_query, "results": []}

        embedder = _get_embedder()
        query_embedding = embedder.encode([clean_query], normalize_embeddings=True).tolist()

        raw = collection.query(
            query_embeddings=query_embedding,
            n_results=min(k, total_docs),
            include=["documents", "metadatas", "distances"],
        )

        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        results = []
        for doc, meta, dist in zip(docs, metas, dists):
            score = round(max(0.0, min(1.0, 1.0 - float(dist))), 4)
            source = (meta or {}).get("source", "unknown")
            results.append(
                {
                    "text": doc,
                    "source": source,
                    "score": score,
                }
            )

        results.sort(key=lambda item: item["score"], reverse=True)

        return {
            "status": "ok",
            "query": clean_query,
            "results": results,
        }

    except Exception as e:
        return {"status": "error", "message": f"RAG search error: {str(e)}"}


if __name__ == "__main__":
    import json

    print("=== VALID TESTS ===")
    for q, k_val in [
        ("how to reduce debt to income ratio", 3),
        ("early repayment settlement fee", 2),
        ("medical loan previous default", 3),
    ]:
        print(f"\nQuery: {q!r} (k={k_val})")
        print(json.dumps(search_lending_policies(q, k=k_val), indent=2))

    print("\n=== INVALID TESTS ===")
    for q, k_val in [
        ("", 3),
        ("   ", 3),
        ("a" * 501, 3),
        ("what is DTI", 0),
        ("what is DTI", 10),
    ]:
        print(f"\nQuery len={len(q)}, k={k_val}:")
        print(json.dumps(search_lending_policies(q, k=k_val), indent=2))
