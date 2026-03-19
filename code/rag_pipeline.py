"""
Sanskrit RAG Pipeline
=====================
A complete Retrieval-Augmented Generation system for Sanskrit documents.
Runs 100% on CPU. No GPU needed.

What this file does:
  1. Loads Sanskrit text documents
  2. Splits them into small chunks
  3. Creates vector embeddings using a multilingual model
  4. Stores them in a FAISS vector database
  5. Lets you search for relevant chunks by query
"""

import os
import json
import time
import pickle
from pathlib import Path
from typing import List, Tuple

# ─────────────────────────────────────────────
# STEP 1 – Document Loader
# ─────────────────────────────────────────────

def load_documents(data_dir: str) -> List[dict]:
    """
    Reads all .txt files from the data folder.
    Returns a list of dicts: [{source, text}, ...]
    """
    docs = []
    data_path = Path(data_dir)
    txt_files = list(data_path.glob("*.txt"))

    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in '{data_dir}'")

    for filepath in txt_files:
        text = filepath.read_text(encoding="utf-8")
        docs.append({"source": filepath.name, "text": text})
        print(f"  ✓ Loaded: {filepath.name} ({len(text)} characters)")

    return docs


# ─────────────────────────────────────────────
# STEP 2 – Text Chunker
# ─────────────────────────────────────────────

def chunk_text(docs: List[dict], chunk_size: int = 400, overlap: int = 80) -> List[dict]:
    """
    Splits each document into smaller overlapping chunks.

    Why overlap? So that information at the boundary of one chunk
    is not lost — it appears at the start of the next chunk too.

    chunk_size : number of characters per chunk
    overlap    : how many characters to repeat between chunks
    """
    chunks = []
    chunk_id = 0

    for doc in docs:
        text = doc["text"]
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if len(chunk_text) > 30:   # skip very tiny fragments
                chunks.append({
                    "id": chunk_id,
                    "source": doc["source"],
                    "text": chunk_text,
                    "start_char": start
                })
                chunk_id += 1

            start += chunk_size - overlap   # slide window with overlap

    print(f"  ✓ Created {len(chunks)} chunks from {len(docs)} document(s)")
    return chunks


# ─────────────────────────────────────────────
# STEP 3 – Embeddings + FAISS Vector Store
# ─────────────────────────────────────────────

def build_vector_store(chunks: List[dict], store_path: str = "vector_store"):
    """
    Creates sentence embeddings for each chunk and saves them
    in a FAISS index (a fast similarity search library).

    We use 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
    because it supports many languages including Sanskrit/Devanagari script.
    """
    from sentence_transformers import SentenceTransformer
    import faiss
    import numpy as np

    print("\n[Embeddings] Loading multilingual embedding model...")
    print("  (This downloads ~120MB the first time. Please wait.)")

    model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    texts = [c["text"] for c in chunks]

    print(f"  ✓ Encoding {len(texts)} chunks...")
    t0 = time.time()
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=8)
    print(f"  ✓ Encoding done in {time.time()-t0:.1f}s")

    # Build FAISS index (Inner Product similarity on L2-normalised vectors = cosine similarity)
    dim = embeddings.shape[1]
    embeddings = embeddings.astype("float32")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    # Save everything to disk
    os.makedirs(store_path, exist_ok=True)
    faiss.write_index(index, os.path.join(store_path, "index.faiss"))
    with open(os.path.join(store_path, "chunks.pkl"), "wb") as f:
        pickle.dump(chunks, f)

    print(f"  ✓ Vector store saved to '{store_path}/'")
    return model, index, chunks


def load_vector_store(store_path: str = "vector_store"):
    """
    Loads a previously built FAISS index from disk.
    Use this after the first run so you don't re-embed every time.
    """
    from sentence_transformers import SentenceTransformer
    import faiss

    index = faiss.read_index(os.path.join(store_path, "index.faiss"))
    with open(os.path.join(store_path, "chunks.pkl"), "rb") as f:
        chunks = pickle.load(f)

    model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    print(f"  ✓ Loaded vector store: {index.ntotal} vectors, {len(chunks)} chunks")
    return model, index, chunks


# ─────────────────────────────────────────────
# STEP 4 – Retriever
# ─────────────────────────────────────────────

def retrieve(query: str, model, index, chunks: List[dict], top_k: int = 3) -> List[Tuple[dict, float]]:
    """
    Takes a user query, embeds it, and finds the most similar chunks.
    Returns a list of (chunk, similarity_score) tuples.
    """
    import faiss
    import numpy as np

    query_vec = model.encode([query]).astype("float32")
    faiss.normalize_L2(query_vec)

    scores, indices = index.search(query_vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            results.append((chunks[idx], float(score)))

    return results


# ─────────────────────────────────────────────
# Quick self-test (run this file directly)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    DATA_DIR   = "../data"
    STORE_PATH = "../vector_store"

    print("=" * 55)
    print("  Sanskrit RAG – Building Vector Store")
    print("=" * 55)

    print("\n[Step 1] Loading documents...")
    docs = load_documents(DATA_DIR)

    print("\n[Step 2] Chunking text...")
    chunks = chunk_text(docs, chunk_size=400, overlap=80)

    print("\n[Step 3] Building embeddings & FAISS index...")
    model, index, chunks = build_vector_store(chunks, store_path=STORE_PATH)

    print("\n[Step 4] Quick retrieval test...")
    test_query = "कालीदासः कः आसीत्"   # "Who was Kalidasa?"
    results = retrieve(test_query, model, index, chunks, top_k=2)

    print(f"\nQuery: {test_query}")
    for i, (chunk, score) in enumerate(results, 1):
        print(f"\n  Result {i} (score={score:.3f}) [{chunk['source']}]")
        print(f"  {chunk['text'][:200]}...")

    print("\n✅ Vector store ready. Now run: python main.py")
