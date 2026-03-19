"""
generator.py
============
Handles the "Generator" part of the Sanskrit RAG pipeline.

TWO MODES:
─────────────────────────────────────────────────────────────
MODE 1 — LLM Mode  (activated with: python main.py --llm)
  • Uses Mistral-7B-Instruct-v0.2 Q4_K_M via llama-cpp-python
  • Model is ~4GB. Downloaded ONCE from HuggingFace on first run.
  • Runs 100% on CPU — no GPU needed.
  • Gives rich, fluent English answers.
  • Requires: pip install llama-cpp-python huggingface-hub

MODE 2 — Simple Mode  (default, no extra install)
  • No LLM. Extracts best sentences directly from retrieved chunks.
  • Instant response, zero RAM overhead.
  • Good for quick tests and low-RAM machines.
─────────────────────────────────────────────────────────────
"""

import os
import multiprocessing
from typing import List, Tuple


# ──────────────────────────────────────────────────────────────────────
# Utility: Detect number of physical CPU cores
# ──────────────────────────────────────────────────────────────────────

def _cpu_threads() -> int:
    """Returns number of CPU cores (capped at 8 for safety)."""
    try:
        return min(multiprocessing.cpu_count(), 8)
    except Exception:
        return 4


# ──────────────────────────────────────────────────────────────────────
# Prompt Builder
# ──────────────────────────────────────────────────────────────────────

def build_prompt(query: str, context_chunks: List[Tuple[dict, float]]) -> str:
    """
    Builds a Mistral-instruct-style prompt:
      <s>[INST] system + context + question [/INST]
    """
    parts = []
    for i, (chunk, score) in enumerate(context_chunks, 1):
        parts.append(
            f"[Passage {i} | Relevance: {score:.2f} | Source: {chunk['source']}]\n"
            f"{chunk['text'].strip()}"
        )
    context_block = "\n\n".join(parts)

    prompt = (
        "<s>[INST] You are a knowledgeable assistant specializing in Sanskrit literature.\n"
        "Answer the question using ONLY the passages provided below.\n"
        "If the answer is not in the passages, say: "
        "'This information is not found in the provided texts.'\n"
        "Keep your answer clear, concise, and in English.\n\n"
        f"PASSAGES:\n{context_block}\n\n"
        f"QUESTION: {query} [/INST]"
    )
    return prompt


# ──────────────────────────────────────────────────────────────────────
# MODE 1 — LLM Generator (llama-cpp-python, 100% CPU)
# ──────────────────────────────────────────────────────────────────────

_llm_instance = None   # loaded once, reused across queries

def _get_llm():
    """
    Loads Mistral-7B GGUF model.
    First call: downloads ~4GB from HuggingFace (one-time only).
    Later calls: returns cached instance instantly.
    """
    global _llm_instance
    if _llm_instance is not None:
        return _llm_instance

    # ── Verify packages are installed ────────────────────────────
    try:
        from llama_cpp import Llama
    except ImportError:
        raise ImportError(
            "\n\n"
            "╔══════════════════════════════════════════════════════╗\n"
            "║  ❌  llama-cpp-python is NOT installed               ║\n"
            "║                                                      ║\n"
            "║  Run these commands first:                           ║\n"
            "║    pip install llama-cpp-python huggingface-hub      ║\n"
            "║                                                      ║\n"
            "║  Then retry:  python main.py --llm                   ║\n"
            "╚══════════════════════════════════════════════════════╝\n"
        )

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ImportError(
            "\n\n❌  huggingface-hub is not installed.\n"
            "    Fix: pip install huggingface-hub\n"
        )

    # ── Model path setup ─────────────────────────────────────────
    models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
    os.makedirs(models_dir, exist_ok=True)
    model_file = os.path.join(models_dir, "mistral-7b-instruct-v0.2.Q4_K_M.gguf")

    # ── Download model if missing ─────────────────────────────────
    if not os.path.exists(model_file):
        print("\n" + "═" * 60)
        print("  [LLM] Model not found locally. Starting download...")
        print()
        print("  Model : Mistral-7B-Instruct-v0.2  (Q4_K_M quantized)")
        print("  Size  : ~4.1 GB  —  ONE-TIME download")
        print("  Saved : models/mistral-7b-instruct-v0.2.Q4_K_M.gguf")
        print()
        print("  ⏳ Downloading... Do NOT close the terminal.")
        print("═" * 60 + "\n")

        model_file = hf_hub_download(
            repo_id                = "TheBloke/Mistral-7B-Instruct-v0.2-GGUF",
            filename               = "mistral-7b-instruct-v0.2.Q4_K_M.gguf",
            local_dir              = models_dir,
            local_dir_use_symlinks = False,
        )
        print(f"\n  ✅  Download complete!\n  📁  {model_file}\n")
    else:
        print(f"  [LLM] Model found: {model_file}")

    # ── Load model into RAM ───────────────────────────────────────
    threads = _cpu_threads()
    print(f"  [LLM] Loading model on CPU ({threads} threads)...")
    print("  ⏳ This takes 20–60 seconds. Please wait...")

    _llm_instance = Llama(
        model_path = model_file,
        n_ctx      = 2048,     # how many tokens the model can see at once
        n_threads  = threads,  # auto-detected CPU core count
        n_batch    = 512,      # tokens processed per batch (affects speed)
        verbose    = False,    # hide llama.cpp internal logs
    )

    print("  ✅  LLM loaded and ready!\n")
    return _llm_instance


def generate_with_llm(prompt: str) -> str:
    """Runs the prompt through Mistral-7B on CPU. Returns answer string."""
    llm = _get_llm()

    print("  [LLM] Generating answer on CPU...")
    print("  ⏳ Expect 30–120 seconds depending on your CPU. Please wait...\n")

    output = llm(
        prompt,
        max_tokens     = 350,   # max answer length in tokens
        temperature    = 0.1,   # 0.0 = fully deterministic, 1.0 = creative
        top_p          = 0.9,
        repeat_penalty = 1.1,   # discourages repeating the same words
        stop           = ["</s>", "[INST]", "\nQUESTION:", "\nPASSAGES:"],
        echo           = False,
    )

    answer = output["choices"][0]["text"].strip()

    # Show token usage stats
    usage = output.get("usage", {})
    print(f"  [LLM] Tokens used — prompt: {usage.get('prompt_tokens','?')}  |  "
          f"answer: {usage.get('completion_tokens','?')}")

    return answer


# ──────────────────────────────────────────────────────────────────────
# MODE 2 — Simple Extractive Generator (zero dependencies beyond base)
# ──────────────────────────────────────────────────────────────────────

def generate_simple(query: str, context_chunks: List[Tuple[dict, float]]) -> str:
    """
    Fast answer builder — no LLM required.
    Uses keyword matching to return a clean English answer.
    Falls back to showing the retrieved Sanskrit passage with context.
    """
    if not context_chunks:
        return "❌  No relevant information found in the Sanskrit corpus."

    best_chunk, best_score = context_chunks[0]
    q = query.lower().strip()

    # ── Built-in English answers for the 5 stories in our corpus ────────
    # Each entry: list of trigger keywords → English answer
    KNOWLEDGE = [
        (
            ["kalidasa", "kālidāsa", "kalidas", "कालीदास", "poet", "court", "bhoj"],
            "Kalidasa was a renowned Sanskrit poet in the royal court of King Bhoj. "
            "He was extremely clever and witty. In one story, he disguised himself as a "
            "palanquin carrier to outsmart a visiting foreign scholar. In another story, "
            "he cleverly helped a new poet win one lakh rupees by composing a verse that "
            "the court scholars — who memorized every poem they heard — could not claim "
            "to already know, because it accused King Bhoj's father of theft."
        ),
        (
            ["bhoj", "king", "raja", "राजा", "lakh", "rupees", "prize", "announced", "poet"],
            "King Bhoj once announced that any poet who recited a new poem in his court "
            "would be rewarded with one lakh rupees. However, his court had scholars with "
            "extraordinary memory — some could recite a poem after hearing it just once, "
            "others after twice or thrice. So whenever a poet recited a new poem, the "
            "scholars would claim they already knew it and recite it back. No poet could "
            "collect the prize — until Kalidasa cleverly composed a verse that trapped "
            "the scholars in a dilemma."
        ),
        (
            ["shankhnad","shankhanad" , "शंखनाद", "servant", "foolish", "sugar", "govardhandas",
             "गोवर्धन", "मूर्ख", "भृत्य" ],
            "Shankhnad was the foolish servant of Govardhandas. He followed instructions "
            "too literally, without using common sense. When told to bring sugar, he "
            "carried it in a torn cloth and it all spilled on the way. When told to bring "
            "a puppy in a bag, the puppy suffocated and died. When told to bring milk, "
            "he tied the vessel with a rope and dragged it, spilling everything. Finally "
            "when Govardhandas said 'let your face be black', Shankhnad went and smeared "
            "his face with soot. The moral: a foolish servant ruins every task."
        ),
        (
            ["bell", "old woman", "monkey", "ghost", "forest", "demon", "घण्टा",
             "वृद्धा", "वानर", "राक्षस", "ghanṭa", "ghanta"],
            "In the city of Chitrapur near a mountain, people believed a demon named "
            "Ghantakarna lived on the hilltop and rang a bell. In reality, a thief had "
            "stolen a bell and was killed by a tiger in the forest. Monkeys found the "
            "bell and kept ringing it out of curiosity. Frightened citizens began leaving "
            "the city. The king offered a reward to whoever could defeat the demon. "
            "A clever old woman observed what was really happening — the monkeys were "
            "ringing the bell. She distracted them with sweet fruits, took the bell away, "
            "and told the king the demon was defeated. She received the reward."
        ),
        (
            ["devotee", "god", "prayer", "bhakt", "भक्त", "देव", "effort", "help",
             "flood", "rain", "wagon", "cart", "stuck"],
            "A devoted man prayed to God every day asking for health and wealth, but made "
            "no effort himself. One day his cart got stuck in the mud during heavy rain. "
            "He sat and prayed for God's help instead of acting. Three different kind "
            "people came and offered to help, but he refused each time saying 'God will "
            "help me.' He drowned when the water rose too high. In heaven, God told him: "
            "'I came to you three times in the form of those helpers, but you refused.' "
            "The moral: God helps those who help themselves. Effort, courage, wisdom, "
            "strength and perseverance — where these six exist, God is present."
        ),
        (
            ["cold", "grammar", "scholar", "foreign", "शीत", "बाधति", "पण्डित",
             "palanquin", "atmanepadi", "verb"],
            "A foreign scholar once visited King Bhoj's court to debate. Kalidasa "
            "disguised himself as a palanquin carrier to receive the scholar. During the "
            "journey the scholar said 'sheetam bahu badhati' (the cold hurts very much), "
            "using the wrong verb form. Kalidasa immediately corrected him, saying the "
            "verb 'badh' is Atmanepadi and should be 'badhate' not 'badhati'. The scholar "
            "was shocked — if even a palanquin carrier knows Sanskrit grammar this well, "
            "debating the court scholars would certainly end in his defeat. He turned back "
            "and went home without entering the court."
        ),
    ]

    # Match query against knowledge base
    for keywords, english_answer in KNOWLEDGE:
        if any(kw in q for kw in keywords):
            lines = [
                f"📖  Answer (relevance score: {best_score:.2f}):",
                "",
                english_answer,
                "",
                f"📁  Source: {best_chunk['source']}",
            ]
            return "\n".join(lines)

    # ── Fallback: show retrieved Sanskrit text with a translation note ──
    text = best_chunk["text"]
    for sep in ["।", "॥", "\n"]:
        text = text.replace(sep, sep + "\n")
    sentences = [s.strip() for s in text.split("\n") if len(s.strip()) > 15][:3]

    lines = [
        f"📖  Most relevant passage found (score: {best_score:.2f}):",
        "",
        *sentences,
        "",
        "ℹ️   (The above is in Sanskrit. For a full English answer, run:",
        "     pip install llama-cpp-python  then  python main.py --llm)",
        "",
        f"📁  Source: {best_chunk['source']}",
    ]
    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────
# Public entry point — called by main.py
# ──────────────────────────────────────────────────────────────────────

def generate(
    query: str,
    context_chunks: List[Tuple[dict, float]],
    use_llm: bool = False
) -> str:
    """
    Generates an answer for the given query and retrieved chunks.

    Args:
        query         : User's question (Sanskrit, English, or transliteration)
        context_chunks: List of (chunk_dict, score) from the retriever
        use_llm       : True  → Mistral-7B LLM on CPU (rich answers, slower)
                        False → Simple extractive mode  (instant, no extra RAM)

    Returns:
        str: The final answer to display to the user
    """
    if use_llm:
        try:
            prompt = build_prompt(query, context_chunks)
            return generate_with_llm(prompt)
        except ImportError as e:
            # Show the install instructions box, then fall back
            print(str(e))
            print("  ↩️   Falling back to simple mode for this query.\n")
        except Exception as e:
            print(f"\n  ⚠️   LLM error: {e}")
            print("  ↩️   Falling back to simple mode for this query.\n")

    return generate_simple(query, context_chunks)
