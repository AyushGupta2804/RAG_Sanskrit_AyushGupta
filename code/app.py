"""
app.py - Streamlit Web UI for Sanskrit RAG System
Run with: streamlit run app.py
"""

import streamlit as st
import sys, os, time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

# ── Page config ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sanskrit RAG System",
    page_icon="🕉️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background: #0f1117; }

    /* Title */
    .main-title {
        text-align: center;
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #f5a623, #f07b2f);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        text-align: center;
        color: #888;
        font-size: 1rem;
        margin-bottom: 2rem;
    }

    /* Query box */
    .stTextInput > div > div > input {
        background: #1e2130;
        border: 1px solid #3a3f5c;
        border-radius: 12px;
        color: #fff;
        font-size: 1.1rem;
        padding: 14px 18px;
    }
    .stTextInput > div > div > input:focus {
        border-color: #f5a623;
        box-shadow: 0 0 0 2px rgba(245,166,35,0.2);
    }

    /* Answer box */
    .answer-box {
        background: linear-gradient(135deg, #1a1f35, #1e2438);
        border: 1px solid #2e3560;
        border-left: 4px solid #f5a623;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        color: #e8e8e8;
        font-size: 1.05rem;
        line-height: 1.8;
    }

    /* Chunk cards */
    .chunk-card {
        background: #1a1f35;
        border: 1px solid #2a3050;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
        font-size: 0.88rem;
        color: #aaa;
    }
    .chunk-score {
        display: inline-block;
        background: #2a3050;
        color: #f5a623;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 6px;
    }

    /* Input type badge */
    .badge {
        display: inline-block;
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    .badge-devanagari { background: #1a3a2a; color: #4ecb71; border: 1px solid #4ecb71; }
    .badge-transliterated { background: #1a2a3a; color: #4ea8cb; border: 1px solid #4ea8cb; }
    .badge-english { background: #2a1a3a; color: #a84ecb; border: 1px solid #a84ecb; }

    /* Confidence */
    .conf-high   { color: #4ecb71; font-weight: 600; }
    .conf-medium { color: #f5a623; font-weight: 600; }
    .conf-low    { color: #cb4e4e; font-weight: 600; }

    /* Sidebar */
    .css-1d391kg { background: #0d1117; }

    /* Metric cards */
    .metric-card {
        background: #1a1f35;
        border: 1px solid #2a3050;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        text-align: center;
    }
    .metric-val { font-size: 1.5rem; font-weight: 700; color: #f5a623; }
    .metric-lbl { font-size: 0.75rem; color: #888; margin-top: 2px; }

    /* History item */
    .history-item {
        background: #1a1f35;
        border: 1px solid #2a3050;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        margin: 0.4rem 0;
        cursor: pointer;
        font-size: 0.9rem;
        color: #ccc;
    }

    /* Sample button */
    .stButton > button {
        background: #1e2438;
        border: 1px solid #3a3f5c;
        color: #ccc;
        border-radius: 8px;
        font-size: 0.85rem;
        padding: 0.4rem 0.8rem;
        width: 100%;
        text-align: left;
    }
    .stButton > button:hover {
        border-color: #f5a623;
        color: #f5a623;
    }

    /* Hide streamlit branding */
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 2rem; }
</style>
""", unsafe_allow_html=True)


# ── Load RAG system ────────────────────────────────────────────────────
@st.cache_resource
def load_rag():
    STORE = os.path.join(BASE_DIR, "..", "vector_store")
    try:
        from rag_pipeline import load_vector_store
        model, index, chunks = load_vector_store(STORE)
        return model, index, chunks, None
    except Exception as e:
        return None, None, None, str(e)


# ── Detect input type ──────────────────────────────────────────────────
def detect_type(text):
    devanagari = sum(1 for c in text if '\u0900' <= c <= '\u097F')
    diacritics  = sum(1 for c in text if c in 'āīūṭḍṇśṣṃṁḥñṅ')
    if devanagari > 0:   return "Sanskrit Devanagari", "badge-devanagari", "🟣"
    if diacritics  > 0:  return "Transliterated Sanskrit", "badge-transliterated", "🔵"
    return "English", "badge-english", "🟡"


# ── Confidence label ───────────────────────────────────────────────────
def conf_label(score):
    if score >= 0.40: return "🟢 High confidence", "conf-high"
    if score >= 0.28: return "🟡 Medium confidence", "conf-medium"
    return "🔴 Low confidence", "conf-low"


# ── Session state ──────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "current_query" not in st.session_state:
    st.session_state.current_query = ""


# ── Sample queries ─────────────────────────────────────────────────────
SAMPLES = {
    "🇮🇳 Sanskrit": [
        "कालीदासः कः आसीत्",
        "भोजराजः किं घोषितवान्",
        "शंखनादः कः आसीत्",
        "घण्टायाः कथा का अस्ति",
        "भक्तः किं अशिक्षत्",
        "शीतं बहु बाधति इति कः उक्तवान्",
    ],
    "🔤 Transliterated": [
        "kalidasa kah asit",
        "bhoja raja kim ghoshitavan",
        "shankhnad kah asit",
    ],
    "🇬🇧 English": [
        "Who was Kalidasa?",
        "What did King Bhoj announce?",
        "Who was Shankhanad?",
        "What is the story of the bell in the forest?",
        "What lesson did the devotee learn?",
        "What happened with the cold and grammar?",
    ]
}


# ══════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🕉️ Sanskrit RAG")
    st.markdown("---")

    # Sample queries
    st.markdown("### 📚 Sample Queries")
    for group, queries in SAMPLES.items():
        st.markdown(f"**{group}**")
        for q in queries:
            if st.button(q, key=f"sample_{q}"):
                st.session_state.current_query = q

    st.markdown("---")

    # Query history
    st.markdown("### 🕐 History")
    if st.session_state.history:
        for i, h in enumerate(reversed(st.session_state.history[-8:])):
            st.markdown(
                f'<div class="history-item">📌 {h["query"][:40]}{"..." if len(h["query"])>40 else ""}</div>',
                unsafe_allow_html=True
            )
    else:
        st.markdown('<span style="color:#666;font-size:0.85rem">No queries yet</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### ⚙️ Info")
    st.markdown("""
    <div style='font-size:0.8rem;color:#888;line-height:1.8'>
    🔹 Model: MiniLM Multilingual<br>
    🔹 Vector DB: FAISS (CPU)<br>
    🔹 Inference: CPU Only<br>
    🔹 Scripts: Devanagari + Latin
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
#  MAIN AREA
# ══════════════════════════════════════════════════════════════════════

# Title
st.markdown('<div class="main-title">🕉️ Sanskrit RAG System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Retrieval-Augmented Generation for Sanskrit Documents · Immverse Innovations</div>', unsafe_allow_html=True)

# Load system
model, index, chunks, err = load_rag()

if err:
    st.error(f"⚠️ Could not load vector store. Run `python main.py --build` first.\n\nError: {err}")
    st.stop()

# ── Stats row ──────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown('<div class="metric-card"><div class="metric-val">5</div><div class="metric-lbl">Sanskrit Stories</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="metric-card"><div class="metric-val">{len(chunks)}</div><div class="metric-lbl">Text Chunks</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown('<div class="metric-card"><div class="metric-val">3</div><div class="metric-lbl">Input Types</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown(f'<div class="metric-card"><div class="metric-val">{len(st.session_state.history)}</div><div class="metric-lbl">Queries Asked</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Query input ────────────────────────────────────────────────────────
query = st.text_input(
    "",
    value=st.session_state.current_query,
    placeholder="Ask in Sanskrit (कालीदासः कः आसीत्), transliterated, or English...",
    label_visibility="collapsed"
)

col_ask, col_clear = st.columns([1, 5])
with col_ask:
    ask_btn = st.button("🔍  Ask", use_container_width=True, type="primary")
with col_clear:
    if st.button("🗑️ Clear", use_container_width=False):
        st.session_state.current_query = ""
        st.rerun()

# ── Run query ──────────────────────────────────────────────────────────
if (ask_btn or query) and query.strip():
    from rag_pipeline import retrieve
    from generator import generate

    input_type, badge_cls, emoji = detect_type(query)

    # Retrieve
    t0 = time.time()
    results = retrieve(query, model, index, chunks, top_k=3)
    rt = time.time() - t0

    # Generate
    t1 = time.time()
    answer = generate(query, results, use_llm=False)
    gt = time.time() - t1

    # Clean answer text (remove emoji prefix lines for display)
    clean_answer = answer
    for prefix in ["📖  Answer (relevance score:", "📖  Most relevant passage found", "📁  Source:", "ℹ️"]:
        lines = [l for l in clean_answer.split("\n") if not l.startswith(prefix[:3])]
        clean_answer = "\n".join(lines)
    clean_answer = clean_answer.strip().strip("\n")

    top_score = results[0][1] if results else 0
    conf_text, conf_cls = conf_label(top_score)

    # Save to history
    st.session_state.history.append({
        "query": query,
        "type": input_type,
        "answer": clean_answer,
        "score": top_score,
        "rt": rt,
        "gt": gt
    })

    # ── Display ───────────────────────────────────────────────────
    st.markdown(f'<span class="badge {badge_cls}">{emoji} {input_type}</span>', unsafe_allow_html=True)

    # Timing row
    m1, m2, m3 = st.columns(3)
    m1.metric("⏱️ Retrieval", f"{rt:.2f}s")
    m2.metric("⚡ Generation", f"{gt:.3f}s")
    m3.metric("🎯 Top Score", f"{top_score:.3f}")

    # Confidence
    st.markdown(f'<span class="{conf_cls}">{conf_text}</span>', unsafe_allow_html=True)

    # Answer
    st.markdown("#### 💬 Answer")
    st.markdown(f'<div class="answer-box">{clean_answer}</div>', unsafe_allow_html=True)

    # Retrieved chunks
    with st.expander("📄 View Retrieved Sanskrit Chunks", expanded=False):
        for i, (chunk, score) in enumerate(results, 1):
            st.markdown(f"""
            <div class="chunk-card">
                <span class="chunk-score">Chunk {i} · Score: {score:.3f}</span><br>
                {chunk['text'][:300]}...
            </div>
            """, unsafe_allow_html=True)

    # Reset sample query
    st.session_state.current_query = ""

else:
    # Welcome screen
    st.markdown("""
    <div style='text-align:center;padding:3rem 0;color:#555'>
        <div style='font-size:3rem;margin-bottom:1rem'>🕉️</div>
        <div style='font-size:1.1rem;margin-bottom:0.5rem;color:#777'>
            Type a query above or pick a sample from the sidebar
        </div>
        <div style='font-size:0.9rem;color:#555'>
            Supports Sanskrit · Transliterated · English
        </div>
    </div>
    """, unsafe_allow_html=True)
