# 🕉️ Sanskrit RAG System
### AI/ML Intern Assignment — Immverse Innovations Private Limited, Nagpur

[![Python](https://img.shields.io/badge/Python-3.8-blue)](https://python.org)
[![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey)](https://windows.com)
[![CPU Only](https://img.shields.io/badge/Inference-CPU%20Only-green)](/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](/)

A complete end-to-end **Retrieval-Augmented Generation (RAG)** system for Sanskrit documents.
Accepts queries in **Sanskrit Devanagari**, **Transliterated Sanskrit**, and **English**.
Runs **100% on CPU** — no GPU required.

---

## 👨‍💻 Author
- **Name:** Ayush Gupta
- **Assignment:** AI/ML Intern — Sanskrit RAG System
- **Company:** Immverse Innovations Private Limited
- **Date:** March 2026

---

## 📁 Folder Structure

```
RAG_Sanskrit_AyushGupta/
├── code/
│   ├── main.py                ← Main entry point — run this to start
│   ├── rag_pipeline.py        ← Load → Chunk → Embed → FAISS Retrieve
│   ├── generator.py           ← English answer generation (simple + LLM)
│   ├── query_interface.py     ← Terminal query UI (3 input types)
│   └── app.py                 ← Streamlit web UI
├── data/
│   └── sanskrit_corpus.txt    ← Sanskrit dataset (5 stories, Devanagari)
├── models/                    ← Auto-created (Mistral GGUF downloaded here)
├── vector_store/              ← Auto-created (FAISS index + chunks.pkl)
│   ├── index.faiss
│   └── chunks.pkl
├── report/
│   └── technical_report.docx  ← Full technical report
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ System Requirements

| Component | Requirement |
|---|---|
| Python | 3.8 (tested and verified) |
| RAM | 4 GB minimum (6 GB+ recommended) |
| Disk | 2 GB free (5 GB if using LLM mode) |
| CPU | Any 64-bit processor |
| GPU | ❌ Not required |
| OS | Windows / Linux / Mac |

---

## ⚡ Installation (Step by Step)

### Step 1 — Clone the repository
```bash
git clone https://github.com/AyushGupta2804/RAG_Sanskrit_AyushGupta.git
cd RAG_Sanskrit_AyushGupta
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Install Streamlit (for Web UI)
```bash
pip install streamlit
```

### Step 4 — Build the vector store (first time only)
```bash
cd code
python main.py --build
```
This downloads the embedding model (~120MB) and builds the FAISS index.

---

## ▶️ How to Run

### Option 1 — Web UI (Streamlit) ⭐ Recommended
```bash
cd code
streamlit run app.py
```
Opens automatically at: **http://localhost:8501**

### Option 2 — Terminal Query Interface
```bash
cd code
python query_interface.py
```

### Option 3 — Main pipeline (simple mode)
```bash
cd code
python main.py
```

### Option 4 — Single query
```bash
python main.py --query "Who was Kalidasa?"
```

### Option 5 — Force rebuild vector store
```bash
python main.py --build
```

---

## 💬 Sample Queries

The system accepts **3 types of input:**

### 🟣 Sanskrit Devanagari
```
कालीदासः कः आसीत्
भोजराजः किं घोषितवान्
शंखनादः कः आसीत्
घण्टायाः कथा का अस्ति
भक्तः किं अशिक्षत्
शीतं बहु बाधति इति कः उक्तवान्
```

### 🔵 Transliterated Sanskrit
```
kalidasa kah asit
bhoja raja kim ghoshitavan
shankhnad kah asit
```

### 🟡 English
```
Who was Kalidasa?
What did King Bhoj announce?
Who was Shankhanad?
What is the story of the bell in the forest?
What lesson did the devotee learn?
What happened with the cold and grammar?
```

---

## 🧠 RAG Architecture

```
User Query (Sanskrit / Transliterated / English)
        │
        ▼
┌─────────────────────────────────────────┐
│  detect_input_type()                    │
│  Identifies: Devanagari / IAST / English│
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│  Embedding Model                        │
│  paraphrase-multilingual-MiniLM-L12-v2  │
│  384-dim vectors, 50+ languages         │
└──────────────────┬──────────────────────┘
                   │  query vector
                   ▼
┌─────────────────────────────────────────┐
│  FAISS Vector Store                     │
│  IndexFlatIP + L2 norm = cosine sim     │
│  Returns Top-3 relevant chunks          │
└──────────────────┬──────────────────────┘
                   │  chunks + scores
                   ▼
┌─────────────────────────────────────────┐
│  Generator                              │
│  Keyword map → English answer           │
│  (Optional: Mistral-7B LLM via flag)    │
└──────────────────┬──────────────────────┘
                   │
                   ▼
            Final Answer ✅
```

---

## 📚 Libraries Used

| Library | Version | Purpose |
|---|---|---|
| `sentence-transformers` | 2.2.2 | Multilingual text embeddings |
| `faiss-cpu` | 1.7.4 | Fast CPU vector similarity search |
| `numpy` | 1.24.4 | Vector math and array operations |
| `huggingface-hub` | 0.21.0 | Download models from HuggingFace |
| `tqdm` | 4.66.4 | Progress bars |
| `streamlit` | latest | Web UI |
| `llama-cpp-python` | 0.2.90 (optional) | CPU LLM inference |

---

## 🕉️ Sanskrit Dataset

Five classical Sanskrit stories in Devanagari script:

| # | Title | Theme |
|---|---|---|
| 1 | मूर्खभृत्यस्य | Foolish servant — literal obedience |
| 2 | चतुरस्य कालीदासस्य | Clever Kalidasa — wit in King Bhoj's court |
| 3 | वृद्धायाः चार्तुयम् | Old woman's cleverness — bell and monkeys |
| 4 | देवभक्तः | Devotee — God helps those who help themselves |
| 5 | शीतं बहु बाधति | Cold hurts — Sanskrit grammar wit |

---

## ✅ Verified Test Results

| Query | Type | Answer Correct | Score |
|---|---|---|---|
| Who was Kalidasa? | English | ✅ Yes | 0.40 |
| Who was Shankhanad? | English | ✅ Yes | 0.40+ |
| भक्तः किं अकरोत् | Sanskrit | ✅ Yes | 0.40 |
| कालीदासः कः आसीत् | Sanskrit | ✅ Yes | 0.40+ |
| kalidasa kah asit | Transliterated | ✅ Yes | 0.36+ |
| Bell in forest story? | English | ✅ Yes | 0.35+ |

---

## 💻 CPU Optimization

| Technique | Details |
|---|---|
| Persistent FAISS index | Saved to disk, rebuilt only with `--build` |
| Auto CPU thread detection | `multiprocessing.cpu_count()` — uses all cores |
| Single model instance | LLM loaded once, reused for all queries |
| Batch encoding | `batch_size=8` — prevents RAM spikes |
| Q4_K_M quantization | Reduces LLM from 14GB → 4GB (optional mode) |

---

## 🔧 Troubleshooting

**Error: vector store not found**
```bash
python main.py --build
```

**llama-cpp-python fails on Windows**
```bash
pip install llama-cpp-python --prefer-binary --only-binary=:all:
```
Note: Requires C++ build tools. Simple mode works without it.

**numpy version error (Python 3.8)**
```bash
pip install numpy==1.24.4
```

**Streamlit label warnings** — harmless, ignore them or run:
```bash
streamlit run app.py 2>nul
```

---

## 📞 Contact
**Immverse Innovations Private Limited**
- Email: hello@immverse.ai
- Address: 3, Opposite Ambazari Lake, New Verma Layout, Nagpur, Maharashtra 440033
