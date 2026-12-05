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


def _split_long_paragraph(paragraph: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split a paragraph longer than chunk_size on word boundaries with overlap."""
    words = paragraph.split()
    if not words:
        return []

    chunks = []
    current_words = []
    current_len = 0

    for word in words:
        added_len = len(word) + (1 if current_words else 0)
        if current_words and current_len + added_len > chunk_size:
            chunks.append(" ".join(current_words))
            # Keep trailing words up to overlap characters
            overlap_words = []
            overlap_len = 0
            for prev_word in reversed(current_words):
                next_len = len(prev_word) + (1 if overlap_words else 0)
                if overlap_len + next_len > overlap:
                    break
                overlap_words.insert(0, prev_word)
                overlap_len += next_len
            current_words = overlap_words + [word]
            current_len = sum(len(w) for w in current_words) + max(0, len(current_words) - 1)
        else:
            current_words.append(word)
            current_len += added_len

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split a policy document into coherent, title-contextualized chunks."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []

    doc_title = paragraphs[0].splitlines()[0].strip()
    raw_chunks = []
    buffer = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if buffer:
                raw_chunks.append(buffer)
                buffer = ""
            raw_chunks.extend(_split_long_paragraph(para, chunk_size=chunk_size, overlap=overlap))
            continue

        candidate = f"{buffer}\n\n{para}" if buffer else para
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            raw_chunks.append(buffer)
            buffer = para

    if buffer:
        raw_chunks.append(buffer)

    contextualized = []
    for chunk in raw_chunks:
        if doc_title and not chunk.startswith(doc_title):
            contextualized.append(f"{doc_title}\n{chunk}")
        else:
            contextualized.append(chunk)

    return contextualized


def build_chroma_index(
    policies_dir: str = POLICIES_DIR,
    chroma_dir: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    embedding_model: str = EMBEDDING_MODEL,
) -> dict:
    """Read policy .txt files, chunk, embed, and persist in ChromaDB."""
    if not os.path.isdir(policies_dir):
        raise FileNotFoundError(f"Policies directory not found: {policies_dir}")

    policy_files = sorted(
        f for f in os.listdir(policies_dir)
        if f.endswith(".txt") and os.path.isfile(os.path.join(policies_dir, f))
    )
    if not policy_files:
        raise ValueError(f"No .txt policy files found in {policies_dir}")

    ids = []
    documents = []
    metadatas = []

    for filename in policy_files:
        file_path = os.path.join(policies_dir, filename)
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read().strip()

        chunks = chunk_text(content)
        for idx, chunk in enumerate(chunks):
            ids.append(f"{filename}__chunk_{idx}")
            documents.append(chunk)
            metadatas.append({"source": filename})

    embedder = SentenceTransformer(embedding_model)
    embeddings = embedder.encode(documents, normalize_embeddings=True).tolist()

    os.makedirs(chroma_dir, exist_ok=True)
    client = chromadb.PersistentClient(path=chroma_dir)

    # Recreate collection for clean, idempotent rebuilds
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(name=collection_name)

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    return {
        "files_indexed": len(policy_files),
        "chunks_indexed": len(documents),
        "chroma_dir": chroma_dir,
        "collection_name": collection_name,
    }


if __name__ == "__main__":
    summary = build_chroma_index()
    print(
        f"ChromaDB built successfully: {summary['files_indexed']} files, "
        f"{summary['chunks_indexed']} chunks -> {summary['chroma_dir']} "
        f"(collection='{summary['collection_name']}')"
    )
