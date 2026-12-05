"""Member 2: Read data/policies, chunk, embed, and store in artifacts/chroma_db."""

import os
import chromadb
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICIES_DIR = os.path.join(PROJECT_ROOT, "data", "policies")
CHROMA_DIR = os.path.join(PROJECT_ROOT, "artifacts", "chroma_db")
COLLECTION_NAME = "lending_policies"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 80


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping word-boundary chunks, keeping the title on each chunk."""
    clean_text = text.strip()
    if not clean_text:
        return []

    title = clean_text.splitlines()[0].strip()
    chunks = []
    start = 0

    while start < len(clean_text):
        end = min(start + chunk_size, len(clean_text))
        if end < len(clean_text):
            space = clean_text.rfind(" ", start, end)
            if space > start:
                end = space

        piece = clean_text[start:end].strip()
        if piece:
            chunks.append(piece if piece.startswith(title) else f"{title}\n{piece}")

        if end >= len(clean_text):
            break
        next_start = max(end - overlap, start + 1)
        next_space = clean_text.find(" ", next_start, end)
        start = next_space + 1 if next_space != -1 else next_start

    return chunks


def build_chroma_index(
    policies_dir: str = POLICIES_DIR,
    chroma_dir: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    embedding_model: str = EMBEDDING_MODEL,
) -> dict:
    """Read policy .txt files, chunk, embed, and persist in ChromaDB."""
    files = sorted(
        f for f in os.listdir(policies_dir)
        if f.endswith(".txt") and os.path.isfile(os.path.join(policies_dir, f))
    )
    if not files:
        raise ValueError(f"No .txt policy files found in {policies_dir}")

    ids, documents, metadatas = [], [], []
    for filename in files:
        with open(os.path.join(policies_dir, filename), "r", encoding="utf-8") as f:
            chunks = chunk_text(f.read())
        for i, chunk in enumerate(chunks):
            ids.append(f"{filename}__chunk_{i}")
            documents.append(chunk)
            metadatas.append({"source": filename})

    embeddings = SentenceTransformer(embedding_model).encode(
        documents, normalize_embeddings=True
    ).tolist()

    os.makedirs(chroma_dir, exist_ok=True)
    client = chromadb.PersistentClient(path=chroma_dir)
    if collection_name in [c.name for c in client.list_collections()]:
        client.delete_collection(name=collection_name)

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

    return {
        "files_indexed": len(files),
        "chunks_indexed": len(documents),
        "chroma_dir": chroma_dir,
        "collection_name": collection_name,
    }


if __name__ == "__main__":
    summary = build_chroma_index()
    print(f"ChromaDB built: {summary['files_indexed']} files, {summary['chunks_indexed']} chunks -> {summary['chroma_dir']}")
