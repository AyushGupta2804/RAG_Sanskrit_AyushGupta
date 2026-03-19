"""
main.py
=======
This is the main script you run to interact with the Sanskrit RAG system.

Usage:
  python main.py                    → interactive mode (ask questions)
  python main.py --build            → rebuild the vector store
  python main.py --llm              → use LLM for generation (needs ~4GB RAM)
  python main.py --query "..."      → single query mode

How RAG works (in simple words):
  User asks a question
        ↓
  Question is converted to a vector (numbers)
        ↓
  FAISS finds the most similar chunks from the Sanskrit documents
        ↓
  Those chunks are given to the LLM / generator as context
        ↓
  Generator produces a human-readable answer
"""

import argparse
import os
import sys
import time

# ── paths ──────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "..", "data")
STORE_PATH = os.path.join(BASE_DIR, "..", "vector_store")

# ── imports ────────────────────────────────────────────────────────────
sys.path.insert(0, BASE_DIR)
from rag_pipeline import load_documents, chunk_text, build_vector_store, load_vector_store, retrieve
from generator import generate


# ──────────────────────────────────────────────────────────────────────
def setup_store(force_rebuild: bool = False):
    """
    Builds or loads the FAISS vector store.
    If the store already exists, it loads it (fast).
    If it doesn't exist or force_rebuild=True, it builds from scratch.
    """
    index_path = os.path.join(STORE_PATH, "index.faiss")

    if os.path.exists(index_path) and not force_rebuild:
        print("[Setup] Loading existing vector store...")
        return load_vector_store(STORE_PATH)
    else:
        print("[Setup] Building vector store from scratch...")
        docs   = load_documents(DATA_DIR)
        chunks = chunk_text(docs, chunk_size=400, overlap=80)
        return build_vector_store(chunks, store_path=STORE_PATH)


# ──────────────────────────────────────────────────────────────────────
def run_query(query: str, model, index, chunks, use_llm: bool = False, top_k: int = 3):
    """
    Full RAG pipeline for a single query.
    """
    print(f"\n{'─'*55}")
    print(f"Query: {query}")
    print(f"{'─'*55}")

    # Retrieve
    t0 = time.time()
    results = retrieve(query, model, index, chunks, top_k=top_k)
    retrieve_time = time.time() - t0

    if not results:
        print("No relevant documents found.")
        return

    print(f"\n[Retriever] Found {len(results)} relevant chunk(s) in {retrieve_time:.2f}s")
    for i, (chunk, score) in enumerate(results, 1):
        print(f"\n  Chunk {i} | Score: {score:.3f} | Source: {chunk['source']}")
        print(f"  Preview: {chunk['text'][:150]}...")

    # Generate
    t1 = time.time()
    answer = generate(query, results, use_llm=use_llm)
    gen_time = time.time() - t1

    print(f"\n{'═'*55}")
    print("ANSWER:")
    print(f"{'═'*55}")
    print(answer)
    print(f"\n[Timing] Retrieval: {retrieve_time:.2f}s | Generation: {gen_time:.2f}s")


# ──────────────────────────────────────────────────────────────────────
def interactive_mode(model, index, chunks, use_llm: bool = False):
    """
    Starts an interactive question-answer session.
    Type 'exit' or 'quit' to stop.
    """
    print("\n" + "="*55)
    print("  Sanskrit RAG System – Interactive Mode")
    print("  Type your query in Sanskrit, English, or transliteration.")
    print("  Type 'exit' to quit.")
    print("="*55)

    sample_queries = [
        "कालीदासः कः आसीत्",
        "Who was Kalidasa?",
        "What happened with Shankhnad and sugar?",
        "गोवर्धनदासस्य भृत्यः कः आसीत्",
        "What is the story of the bell in the forest?",
        "भोजराजः किं घोषितवान्",
    ]

    print("\nSample queries you can try:")
    for i, q in enumerate(sample_queries, 1):
        print(f"  {i}. {q}")

    while True:
        print()
        query = input("Your query ▶ ").strip()

        if not query:
            continue
        if query.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break
        if query.isdigit():
            idx = int(query) - 1
            if 0 <= idx < len(sample_queries):
                query = sample_queries[idx]
                print(f"Running: {query}")

        run_query(query, model, index, chunks, use_llm=use_llm)


# ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Sanskrit RAG System")
    parser.add_argument("--build",  action="store_true", help="Force rebuild vector store")
    parser.add_argument("--llm",    action="store_true", help="Use LLM for generation (needs RAM)")
    parser.add_argument("--query",  type=str, default=None, help="Run a single query")
    parser.add_argument("--top-k",  type=int, default=3, help="Number of chunks to retrieve")
    args = parser.parse_args()

    print("\n" + "="*55)
    print("  Sanskrit RAG System")
    print("  Immverse AI – AI/ML Intern Assignment")
    print("="*55)

    # 1. Load or build vector store
    model, index, chunks = setup_store(force_rebuild=args.build)

    # 2. Single query or interactive
    if args.query:
        run_query(args.query, model, index, chunks, use_llm=args.llm, top_k=args.top_k)
    else:
        interactive_mode(model, index, chunks, use_llm=args.llm)


if __name__ == "__main__":
    main()
