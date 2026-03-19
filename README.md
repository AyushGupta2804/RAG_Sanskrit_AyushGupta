# Sanskrit RAG System 🕉️
### AI/ML Intern Assignment — Immverse Innovations Private Limited

A complete **Retrieval-Augmented Generation (RAG)** pipeline for Sanskrit documents.
Runs **100% on CPU** — no GPU required.

---

## 📁 Folder Structure

```
RAG_Sanskrit/
├── code/
│   ├── main.py           ← Run this to start the system
│   ├── rag_pipeline.py   ← Loader → Chunker → Embeddings → FAISS Retriever
│   └── generator.py      ← Answer generation (Simple mode OR Mistral-7B LLM)
├── data/
│   └── sanskrit_corpus.txt   ← Sanskrit dataset (5 stories in Devanagari)
├── vector_store/         ← Auto-created on first run (FAISS index files)
├── models/               ← Auto-created when --llm is used (Mistral GGUF)
├── report/
│   └── technical_report.docx
├── requirements.txt
└── README.md
```

---

## ⚡ Setup (Step by Step)

### Step 1 — Check Python version (need 3.9 or higher)
```bash
python --version
```

### Step 2 — Install ALL dependencies
```bash
pip install -r requirements.txt
```

This installs:
- `sentence-transformers` — multilingual embeddings
- `faiss-cpu` — fast vector search
- `llama-cpp-python` — CPU inference engine for the LLM
- `huggingface-hub` — downloads the Mistral model automatically

---

## ▶️ Running the System

### Full LLM mode (recommended — rich answers)
```bash
cd code
python main.py --llm
```

**What happens on first run:**
1. Embedding model (~120 MB) is downloaded — one time only
2. FAISS vector store is built from the Sanskrit corpus
3. Mistral-7B model (~4 GB) is downloaded — one time only
4. Interactive query session starts

**Subsequent runs** skip all downloads — starts in ~30 seconds.

### Simple mode (instant, no LLM)
```bash
cd code
python main.py
```

### Single query (non-interactive)
```bash
python main.py --llm --query "Who was Kalidasa?"
python main.py --query "What is the story of the bell?"
```

### Force rebuild vector store (after adding new documents)
```bash
python main.py --build --llm
```

---

## 💬 Sample Queries to Try

Once the system is running, type any of these:

```
Your query ▶ Who was Kalidasa?
Your query ▶ What happened with Shankhnad and the sugar?
Your query ▶ What is the story of the bell in the forest?
Your query ▶ What did King Bhoj announce to the poets?
Your query ▶ What lesson did the devotee learn?
Your query ▶ कालीदासः कः आसीत्
Your query ▶ भोजराजः किं घोषितवान्
```

Or type a number (1–6) to run a sample query automatically.

---

## 🧠 RAG Architecture

```
  User Query
      │
      ▼
  ┌─────────────────────────────────────────────────────┐
  │  Embedder                                           │
  │  paraphrase-multilingual-MiniLM-L12-v2              │
  │  (supports Devanagari / Sanskrit natively)          │
  └──────────────────────┬──────────────────────────────┘
                         │  query vector (384 dims)
                         ▼
  ┌─────────────────────────────────────────────────────┐
  │  FAISS Vector Store                                 │
  │  IndexFlatIP + L2 normalisation = cosine similarity │
  │  Returns Top-3 most relevant Sanskrit passages      │
  └──────────────────────┬──────────────────────────────┘
                         │  retrieved chunks + scores
                         ▼
  ┌─────────────────────────────────────────────────────┐
  │  Generator                                          │
  │  Mistral-7B-Instruct Q4_K_M (llama-cpp-python)      │
  │  Reads the passages, answers in clear English       │
  └──────────────────────┬──────────────────────────────┘
                         │
                         ▼
                    Final Answer
```

---

## 📚 Libraries Used

| Library | Purpose |
|---|---|
| `sentence-transformers` | Creates multilingual text vectors |
| `faiss-cpu` | Fast CPU vector similarity search |
| `llama-cpp-python` | Runs quantized LLMs on CPU (no GPU) |
| `huggingface-hub` | Downloads model weights automatically |
| `numpy` | Vector math |

---

## 🕉️ How Sanskrit Text is Handled

The embedding model `paraphrase-multilingual-MiniLM-L12-v2` was trained on 50+ languages
and handles Devanagari Unicode text natively. This means:
- Sanskrit queries match Sanskrit documents semantically
- Mixed queries (English + Sanskrit) also work
- No special preprocessing or transliteration required

---

## 💻 CPU Optimization Tips

| Tip | Where |
|---|---|
| Q4_K_M quantization — reduces model from 14GB → 4GB | Mistral model choice |
| Auto thread detection — uses all CPU cores (max 8) | `generator.py → _cpu_threads()` |
| Persistent FAISS index — only rebuilt when `--build` is passed | `rag_pipeline.py` |
| Single LLM load — model loaded once, reused across queries | `_llm_instance` global |
| Small batch size — `batch_size=8` prevents RAM spikes | `rag_pipeline.py` |

---

## ⚙️ System Requirements

| Component | Minimum | Recommended |
|---|---|---|
| RAM | 6 GB | 8 GB+ |
| Disk space | 5 GB free | 8 GB free |
| CPU | Any 64-bit | 4+ cores |
| Python | 3.9+ | 3.11 |
| GPU | Not needed | Not needed |

---

## 🔧 Troubleshooting

**`llama-cpp-python` install fails on Windows:**
```bash
pip install llama-cpp-python --prefer-binary
```

**Out of memory error:**
Reduce context window in `generator.py`: change `n_ctx=2048` to `n_ctx=1024`

**Slow generation:**
Normal on CPU — 30 to 120 seconds per answer. Use simple mode for speed:
```bash
python main.py   # (no --llm flag)
```

**Add more Sanskrit documents:**
Drop any `.txt` file into `data/` then run:
```bash
python main.py --build --llm
```
