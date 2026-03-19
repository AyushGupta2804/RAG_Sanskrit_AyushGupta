"""
query_interface.py
==================
A dedicated query interface for the Sanskrit RAG System.
Accepts user input in:
  1. Sanskrit (Devanagari script)     → e.g. कालीदासः कः आसीत्
  2. Transliterated Sanskrit (IAST)   → e.g. kālidāsaḥ kaḥ āsīt
  3. English                          → e.g. Who was Kalidasa?
"""

import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from rag_pipeline import load_vector_store, retrieve
from generator   import generate

STORE_PATH = os.path.join(BASE_DIR, "..", "vector_store")

# ── Input type detector ───────────────────────────────────────────────

def detect_input_type(text: str) -> str:
    """
    Detects whether the query is:
      - Sanskrit Devanagari  (contains Unicode range 0900-097F)
      - Transliterated       (Latin letters + diacritics like ā ī ū ṭ ḍ ṇ ś ṣ)
      - English              (plain Latin letters)
    """
    devanagari_chars = sum(1 for c in text if '\u0900' <= c <= '\u097F')
    diacritic_chars  = sum(1 for c in text if c in 'āīūṭḍṇśṣṃṁḥñṅ')

    if devanagari_chars > 0:
        return "Sanskrit (Devanagari)"
    elif diacritic_chars > 0:
        return "Transliterated Sanskrit (IAST)"
    else:
        return "English"


# ── Query history tracker ─────────────────────────────────────────────

query_history = []

def save_to_history(query, input_type, answer, score, time_taken):
    query_history.append({
        "query"     : query,
        "type"      : input_type,
        "answer"    : answer,
        "score"     : score,
        "time"      : time_taken
    })


def show_history():
    if not query_history:
        print("\n  No queries asked yet in this session.")
        return
    print(f"\n{'═'*60}")
    print(f"  Query History — {len(query_history)} queries this session")
    print(f"{'═'*60}")
    for i, h in enumerate(query_history, 1):
        print(f"\n  {i}. [{h['type']}] {h['query']}")
        print(f"     Score: {h['score']:.3f} | Time: {h['time']:.2f}s")
    print()


# ── Pretty banner ─────────────────────────────────────────────────────

def print_banner():
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║       Sanskrit RAG System — Query Interface              ║")
    print("║       Immverse Innovations — AI/ML Intern Assignment     ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print("║  Accepts queries in 3 formats:                           ║")
    print("║   1. Sanskrit Devanagari  →  कालीदासः कः आसीत्          ║")
    print("║   2. Transliterated       →  kalidasa kah asit           ║")
    print("║   3. English              →  Who was Kalidasa?           ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print("║  Commands:  'history' | 'samples' | 'exit'               ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()


def print_samples():
    samples = [
        ("Sanskrit",        "कालीदासः कः आसीत्"),
        ("Sanskrit",        "भोजराजः किं घोषितवान्"),
        ("Sanskrit",        "शंखनादः कः आसीत्"),
        ("Sanskrit",        "घण्टायाः कथा का अस्ति"),
        ("Sanskrit",        "भक्तः किं अशिक्षत्"),
        ("Sanskrit",        "शीतं बहु बाधति इति कः उक्तवान्"),
        ("Transliterated",  "kalidasa kah asit"),
        ("Transliterated",  "bhoja raja kim ghoshitavan"),
        ("Transliterated",  "shankhnad kah asit"),
        ("English",         "Who was Kalidasa?"),
        ("English",         "What did King Bhoj announce?"),
        ("English",         "Who was Shankhanad?"),
        ("English",         "What is the story of the bell in the forest?"),
        ("English",         "What lesson did the devotee learn?"),
        ("English",         "What happened with the cold and grammar?"),
    ]
    print(f"\n{'─'*60}")
    print("  Sample Queries")
    print(f"{'─'*60}")
    current_type = ""
    for i, (qtype, query) in enumerate(samples, 1):
        if qtype != current_type:
            print(f"\n  ── {qtype} ──")
            current_type = qtype
        print(f"  {i:2}. {query}")
    print(f"{'─'*60}")
    print("  Tip: type a number (1-15) to run that sample query")
    print()
    return [q for _, q in samples]


# ── Main query runner ─────────────────────────────────────────────────

def run_query(query: str, model, index, chunks, use_llm: bool = False):
    input_type = detect_input_type(query)

    print(f"\n{'─'*60}")
    print(f"  Query      : {query}")
    print(f"  Input type : {input_type}")
    print(f"{'─'*60}")

    # Retrieve
    t0 = time.time()
    results = retrieve(query, model, index, chunks, top_k=3)
    retrieve_time = time.time() - t0

    if not results:
        print("  ❌ No relevant passages found.")
        return

    top_score = results[0][1]
    print(f"\n  [Retriever] {len(results)} chunk(s) found in {retrieve_time:.2f}s")
    print(f"  [Retriever] Best match score: {top_score:.3f}  ", end="")

    # Confidence indicator
    if top_score >= 0.40:
        print("🟢 High confidence")
    elif top_score >= 0.28:
        print("🟡 Medium confidence")
    else:
        print("🔴 Low confidence")

    # Show chunk previews
    for i, (chunk, score) in enumerate(results, 1):
        preview = chunk['text'][:80].replace('\n', ' ')
        print(f"\n  Chunk {i} | Score: {score:.3f}")
        print(f"  Preview: {preview}...")

    # Generate answer
    t1 = time.time()
    answer = generate(query, results, use_llm=use_llm)
    gen_time = time.time() - t1

    print(f"\n{'═'*60}")
    print("  ANSWER")
    print(f"{'═'*60}")
    print(answer)
    print(f"\n  Retrieval: {retrieve_time:.2f}s | Generation: {gen_time:.2f}s")
    print(f"{'═'*60}")

    save_to_history(query, input_type, answer, top_score, retrieve_time + gen_time)


# ── Main interactive loop ─────────────────────────────────────────────

def main():
    use_llm = "--llm" in sys.argv

    # Load vector store
    print("\n  [Setup] Loading vector store...")
    try:
        model, index, chunks = load_vector_store(STORE_PATH)
    except Exception as e:
        print(f"\n  ❌ Vector store not found. Run this first:")
        print(f"     python main.py --build")
        sys.exit(1)

    print_banner()

    sample_list = None

    while True:
        try:
            raw = input("  Your query ▶  ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n  Goodbye! \n")
            break

        if not raw:
            continue

        # Commands
        if raw.lower() in ("exit", "quit", "q"):
            print("\n  Goodbye! \n")
            break

        if raw.lower() == "history":
            show_history()
            continue

        if raw.lower() == "samples":
            sample_list = print_samples()
            continue

        # Number shortcut → run sample query
        if raw.isdigit() and sample_list:
            idx = int(raw) - 1
            if 0 <= idx < len(sample_list):
                raw = sample_list[idx]
                print(f"  Running: {raw}")
            else:
                print(f"  ⚠️  Enter a number between 1 and {len(sample_list)}")
                continue

        run_query(raw, model, index, chunks, use_llm=use_llm)
        print()


if __name__ == "__main__":
    main()
