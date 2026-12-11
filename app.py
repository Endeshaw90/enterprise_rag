# app.py — BSS_RAG Enterprise Knowledge Assistant
# Features: ChatGPT-Style UI · Conversation Memory · Persistent History · LLM Engine Selector
import os
import html
import json
from pathlib import Path
import streamlit as st

from loaders import load_documents, filter_new_documents, commit_ingested_hashes
from vectorstore import create_vectorstore, load_vectorstore, update_vectorstore
from sparse_search import BM25SearchEngine
from hybrid_retriever import hybrid_retrieve
from rag_pipeline import execute_rag, normalize_query

st.set_page_config(
    page_title="BSS_RAG | Enterprise Knowledge Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS — ChatGPT Dark Glassmorphism + Pinned Input + Clean Typography
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── App background ── */
.stApp {
    background-color: #0b0f19;
    color: #f0f4f8;
}

/* ── Main content — leave room for pinned input ── */
.main .block-container {
    padding-bottom: 130px !important;
    max-width: 100% !important;
    padding-top: 1.5rem !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background-color: #0d1526;
    border-right: 1px solid #1e2d45;
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stCaption {
    color: #94a3b8 !important;
}

/* ── Chat messages ── */
div[data-testid="stChatMessage"] {
    background: rgba(20, 30, 50, 0.6) !important;
    border: 1px solid #1e2d45 !important;
    border-radius: 12px !important;
    margin-bottom: 10px !important;
    padding: 14px 18px !important;
}

/* ── User message: slightly different shade ── */
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: rgba(34, 60, 90, 0.5) !important;
    border-color: #2a4a6b !important;
}

/* ── Markdown inside messages ── */
div[data-testid="stChatMessage"] .stMarkdown {
    color: #e8f0fe !important;
    line-height: 1.75 !important;
    font-size: 0.95rem !important;
}
div[data-testid="stChatMessage"] .stMarkdown h2 {
    color: #93c5fd !important;
    font-size: 1.1rem !important;
    margin-top: 1rem !important;
    border-bottom: 1px solid #1e3a5f;
    padding-bottom: 4px;
}
div[data-testid="stChatMessage"] .stMarkdown h3 {
    color: #67e8f9 !important;
    font-size: 1rem !important;
    margin-top: 0.8rem !important;
}
div[data-testid="stChatMessage"] .stMarkdown code {
    background: rgba(56, 189, 248, 0.12) !important;
    color: #38bdf8 !important;
    border-radius: 4px !important;
    padding: 1px 5px !important;
}
div[data-testid="stChatMessage"] .stMarkdown blockquote {
    border-left: 3px solid #22c55e !important;
    background: rgba(34, 197, 94, 0.07) !important;
    padding: 8px 14px !important;
    border-radius: 0 8px 8px 0 !important;
    color: #d1fae5 !important;
    margin: 6px 0 !important;
}
div[data-testid="stChatMessage"] .stMarkdown ul li,
div[data-testid="stChatMessage"] .stMarkdown ol li {
    color: #cbd5e1 !important;
    margin-bottom: 3px !important;
}
div[data-testid="stChatMessage"] .stMarkdown strong {
    color: #f1f5f9 !important;
}
div[data-testid="stChatMessage"] .stMarkdown em {
    color: #94a3b8 !important;
    font-size: 0.85rem !important;
}
div[data-testid="stChatMessage"] .stMarkdown hr {
    border-color: #1e2d45 !important;
    margin: 10px 0 !important;
}
div[data-testid="stChatMessage"] .stMarkdown table {
    width: 100%;
    border-collapse: collapse;
}
div[data-testid="stChatMessage"] .stMarkdown th {
    background: #1e3a5f !important;
    color: #93c5fd !important;
    padding: 6px 10px !important;
    text-align: left !important;
}
div[data-testid="stChatMessage"] .stMarkdown td {
    color: #cbd5e1 !important;
    padding: 5px 10px !important;
    border-bottom: 1px solid #1e2d45 !important;
}

/* ── Pinned bottom chat input (ChatGPT style) ── */
div[data-testid="stChatInput"] {
    background-color: #111827 !important;
    border: 2px solid #22c55e !important;
    border-radius: 16px !important;
    box-shadow: 0 0 20px rgba(34, 197, 94, 0.3), 0 4px 24px rgba(0,0,0,0.5) !important;
    z-index: 1000 !important;
}
div[data-testid="stChatInput"] * {
    background-color: transparent !important;
}
div[data-testid="stChatInput"] textarea {
    color: #ffffff !important;
    background-color: transparent !important;
    font-size: 0.97rem !important;
}
div[data-testid="stChatInput"] textarea::placeholder {
    color: #64748b !important;
    opacity: 1 !important;
}

/* ── Sidebar inputs ── */
div[data-baseweb="input"], div[data-baseweb="base-input"] {
    background-color: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
}
div[data-baseweb="input"] input {
    color: #ffffff !important;
    background-color: transparent !important;
}

/* ── Radio mode selector ── */
.stRadio > div {
    flex-direction: row;
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 30px;
    padding: 4px 8px;
    gap: 8px;
}
.stRadio label {
    color: #cbd5e1 !important;
    font-weight: 600;
}

/* ── Citation / source badges ── */
button[data-testid="baseButton-secondary"] {
    background-color: rgba(56, 189, 248, 0.10) !important;
    color: #38bdf8 !important;
    border: 1px solid rgba(56, 189, 248, 0.35) !important;
    border-radius: 8px !important;
    font-size: 0.8rem !important;
}
button[data-testid="baseButton-secondary"]:hover {
    background-color: rgba(56, 189, 248, 0.22) !important;
    border-color: #38bdf8 !important;
}

/* ── Selectbox ── */
div[data-testid="stSelectbox"] > div {
    background-color: #1e293b !important;
    border: 1px solid #334155 !important;
    color: #f8fafc !important;
}

/* ── Spinner ── */
.stSpinner > div {
    border-top-color: #22c55e !important;
}

/* ── Success / info / warning boxes ── */
div[data-testid="stNotification"] {
    background: rgba(20,30,50,0.9) !important;
    border-radius: 10px !important;
}

/* ── Document inspector ── */
.glass-card {
    background: rgba(20, 30, 50, 0.75);
    backdrop-filter: blur(10px);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 12px;
}
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# CONSTANTS & HELPERS
# ──────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
HISTORY_FILE = str(PROJECT_ROOT / "faiss_index" / "chat_history.json")
REGISTRY_FILE = str(PROJECT_ROOT / "faiss_index" / "ingested_registry.json")
MAX_HISTORY_DISPLAY = 40  # max messages shown in chat view

PERSIST_CHAT = os.environ.get("PERSIST_CHAT_HISTORY", "false").lower() == "true"

def load_persisted_chat():
    if PERSIST_CHAT and os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []

def save_persisted_chat(chat_history):
    if not PERSIST_CHAT:
        return
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(chat_history, f, indent=2, ensure_ascii=False)

# ──────────────────────────────────────────────────────────────────────────────
# SESSION STATE INIT
# ──────────────────────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = load_persisted_chat()
@st.cache_data(show_spinner=False)
def resolve_original_file(filename: str, full_path: str = "") -> str:
    if full_path and os.path.exists(full_path):
        return full_path
    docs_dir = PROJECT_ROOT / "BSS_docs"
    if docs_dir.exists():
        for match in docs_dir.rglob(filename):
            if match.is_file():
                return str(match)
    return ""

@st.cache_data(show_spinner=False)
def read_original_page(file_path: str, page_num: int):
    """Returns (page_text, total_pages) from the original PDF/TXT/DOCX file."""
    if not file_path or not os.path.exists(file_path):
        return None, 1
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        total = len(reader.pages)
        idx = max(0, min(page_num - 1, total - 1))
        return reader.pages[idx].extract_text() or "(No extractable text on this page)", total
    if ext in (".txt", ".json"):
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read(), 1
    if ext == ".docx":
        import docx2txt
        return docx2txt.process(file_path) or "", 1
    return None, 1

if "active_doc" not in st.session_state:
    st.session_state.active_doc = None
if "viewer_page" not in st.session_state:
    st.session_state.viewer_page = None
@st.cache_resource(show_spinner="Initializing knowledge base index...")
def init_knowledge_base():
    vs = load_vectorstore("faiss_index")
    bm25 = BM25SearchEngine()
    target_path = str(PROJECT_ROOT / "BSS_docs")

    if vs is None and os.path.exists(target_path):
        docs = load_documents(target_path, chunk_size=1200, chunk_overlap=300)
        if docs:
            vs = create_vectorstore(docs, "faiss_index")

    if vs and hasattr(vs, "docstore") and hasattr(vs.docstore, "_dict") and vs.docstore._dict:
        bm25.index_documents(list(vs.docstore._dict.values()))
    elif os.path.exists(target_path):
        raw_docs = load_documents(target_path, chunk_size=1200, chunk_overlap=300)
        if raw_docs:
            bm25.index_documents(raw_docs)

    return vs, bm25

_shared_vs, _shared_bm25 = init_knowledge_base()
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = _shared_vs
if "bm25_engine" not in st.session_state:
    st.session_state.bm25_engine = _shared_bm25

# ──────────────────────────────────────────────────────────────────────────────
# SIDEBAR — Control Panel & LLM Configuration
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    # Brand header
    st.markdown("""
    <div style="display:flex;align-items:center;gap:12px;margin-bottom:18px;">
        <div style="background:linear-gradient(135deg,#22c55e,#38bdf8);width:40px;height:40px;
                    border-radius:10px;display:flex;align-items:center;justify-content:center;
                    font-weight:800;color:white;font-size:1.1rem;">B</div>
        <div>
            <div style="font-size:0.68rem;color:#22c55e;font-weight:700;letter-spacing:1.5px;">
                KNOWLEDGE BASE CHAT
            </div>
            <div style="font-size:1.35rem;font-weight:800;color:#f8fafc;line-height:1.1;">BSS_RAG</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.caption("Ask your documents | Grounded answers with verifiable citations.")

    # ── LLM Engine ──
    st.markdown("### 🧠 AI Model Engine")
    llm_choice = st.selectbox(
        "Select Provider",
        options=[
            "Groq (Llama-3.3-70B) — Free & Fast ⚡",
            "Google Gemini (gemini-1.5-flash)",
            "OpenAI (GPT-4o-mini)",
            "Ollama (Local Llama 3)",
            "Built-in Smart Synthesizer"
        ],
        index=0,
        help="Groq is FREE and very fast. Get a key at console.groq.com"
    )

    api_key = ""
    if "Groq" in llm_choice:
        api_key = st.text_input(
            "Groq API Key",
            type="password",
            value=os.environ.get("GROQ_API_KEY", ""),
            placeholder="gsk_...",
            help="Free key from console.groq.com — Llama-3.3-70B quality answers"
        )
        if not api_key:
            st.info("🆓 Get a **free Groq key** → [console.groq.com](https://console.groq.com)")
    elif "Gemini" in llm_choice:
        api_key = st.text_input(
            "Google Gemini API Key",
            type="password",
            value=os.environ.get("GEMINI_API_KEY", ""),
            placeholder="AIzaSy...",
            help="From aistudio.google.com"
        )
    elif "OpenAI" in llm_choice:
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            value=os.environ.get("OPENAI_API_KEY", ""),
            placeholder="sk-...",
            help="GPT-4o-mini — pay per use"
        )
    elif "Ollama" in llm_choice:
        st.info("Ensure Ollama is running at `http://localhost:11434`")

    st.markdown("---")

    # ── Corpus Composer ──
    st.markdown("### ⚙️ Corpus Composer")
    default_dir = str(PROJECT_ROOT / "BSS_docs") if (PROJECT_ROOT / "BSS_docs").exists() else str(PROJECT_ROOT / "data" / "BSS_Safaricom")
    corpus_path = st.text_input("Corpus Directory", value=default_dir)

    if st.button("🔄 Ingest New Documents", use_container_width=True):
        with st.spinner(f"Scanning '{corpus_path}' for new documents..."):
            all_docs = load_documents(corpus_path, chunk_size=1200, chunk_overlap=300)
            if all_docs:
                new_docs, existing_count = filter_new_documents(all_docs, REGISTRY_FILE, commit=False)
                if new_docs:
                    st.session_state.vectorstore = update_vectorstore(new_docs, "faiss_index")
                    commit_ingested_hashes(new_docs, REGISTRY_FILE)
                    st.session_state.bm25_engine.add_documents(new_docs)
                    st.success(f"✨ Ingested **{len(new_docs)}** new chunks!")
                else:
                    st.info(f"⚡ All up-to-date! ({existing_count} chunks already indexed)")
            else:
                st.warning(f"No documents found in '{corpus_path}'.")

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.active_doc = None
        save_persisted_chat([])
        st.rerun()

    st.markdown("---")

    # ── Live Stats ──
    doc_count = len(st.session_state.bm25_engine.documents) if st.session_state.bm25_engine else 0
    turn_count = len(st.session_state.chat_history)
    st.markdown(f"""
    <div style="display:flex;gap:8px;margin-top:6px;">
        <div style="background:#0f172a;border:1px solid #1e3a5f;border-radius:10px;
                    padding:10px;flex:1;text-align:center;">
            <div style="font-size:1.4rem;font-weight:700;color:#38bdf8;">{doc_count}</div>
            <div style="font-size:0.68rem;color:#64748b;">Indexed Chunks</div>
        </div>
        <div style="background:#0f172a;border:1px solid #1e3a5f;border-radius:10px;
                    padding:10px;flex:1;text-align:center;">
            <div style="font-size:1.4rem;font-weight:700;color:#4ade80;">{turn_count}</div>
            <div style="font-size:0.68rem;color:#64748b;">Chat Turns</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if turn_count > 0:
        st.markdown(f"""
        <div style="margin-top:10px;padding:8px 12px;background:rgba(34,197,94,0.08);
                    border:1px solid rgba(34,197,94,0.2);border-radius:8px;font-size:0.78rem;color:#4ade80;">
            🧠 <b>Memory ON</b> — Using last {min(turn_count, 4)} turns as conversation context
        </div>
        """, unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# MAIN VIEWPORT — Two-column layout: Chat | Document Inspector
# ──────────────────────────────────────────────────────────────────────────────
col_chat, col_viewer = st.columns([1.65, 1.0])

# ─── LEFT: CHAT PANEL ───
with col_chat:
    st.markdown("""
    <div style="margin-bottom:4px;">
        <span style="font-size:0.7rem;font-weight:700;color:#22c55e;letter-spacing:1.5px;">
            ENTERPRISE INTELLIGENCE
        </span>
        <h2 style="margin:2px 0 0 0;font-weight:800;color:#f8fafc;font-size:1.5rem;">
            BSS &amp; AI Knowledge Assistant
        </h2>
    </div>
    """, unsafe_allow_html=True)

    # Response mode selector
    mode_choice = st.radio(
        "Response Mode",
        options=[
            "🤖 AI Synthesized Notes",
            "📄 Direct Source Extraction"
        ],
        horizontal=True,
        help=(
            "**AI Synthesized Notes**: Organized, explained answer structured by the AI.\n\n"
            "**Direct Source Extraction**: Verbatim formatted evidence from indexed documents."
        )
    )
    selected_mode = "generative_ai" if "AI Synthesized" in mode_choice else "direct_source"

    # ── Greeting / Starter Prompts (only when history is empty) ──
    prompt_query = None
    if not st.session_state.chat_history:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown("""
👋 **Welcome to BSS_RAG!**

I answer questions grounded exclusively in your indexed documents — no hallucination, no guessing.
I also **remember your conversation** within each session for follow-up questions.

**Quick Starter Prompts:**
""")
            p1, p2 = st.columns(2)
            with p1:
                if st.button("📡 What is the Unified Product Catalogue (UPC)?", use_container_width=True):
                    prompt_query = "What is the Unified Product Catalogue (UPC) and what are its key menus and capabilities?"
                if st.button("💰 Explain Rating and Charging in BSS", use_container_width=True):
                    prompt_query = "Explain how Rating and Charging works in the Safaricom BSS platform."
            with p2:
                if st.button("🤖 Key concepts in AI Engineering", use_container_width=True):
                    prompt_query = "What are the core concepts and principles of AI Engineering?"
                if st.button("🛠️ What is the SDP Order Management?", use_container_width=True):
                    prompt_query = "What is the Service Delivery Platform (SDP) and how does Order Management work in BSS?"

    # ── Render Conversation History ──
    history_to_show = st.session_state.chat_history[-MAX_HISTORY_DISPLAY:]

    for idx_msg, msg in enumerate(history_to_show):
        # User bubble
        with st.chat_message("user", avatar="👤"):
            # Show correction notice inline if query was auto-corrected
            correction = msg.get("response", {}).get("query_corrected")
            st.markdown(f"**{msg['query']}**")
            if correction:
                st.markdown(correction)

        # Assistant bubble
        with st.chat_message("assistant", avatar="🤖"):
            answer_text = msg["response"].get("answer", "")
            st.markdown(answer_text)

            # Citation badges
            citations = msg["response"].get("citations", [])
            if citations:
                st.markdown(
                    "<div style='margin-top:8px;font-size:0.75rem;font-weight:600;"
                    "color:#64748b;letter-spacing:0.5px;'>📎 VERIFIED SOURCE CITATIONS:</div>",
                    unsafe_allow_html=True
                )
                badge_cols = st.columns(min(len(citations), 4))
                for c_idx, cit in enumerate(citations[:4]):
                    with badge_cols[c_idx]:
                        fname_short = cit["filename"][:20] + ("..." if len(cit["filename"]) > 20 else "")
                        label = f"📄 {fname_short} p.{cit['page']}"
                        if st.button(label, key=f"cit_{idx_msg}_{c_idx}", use_container_width=True):
                            st.session_state.active_doc = cit
                            st.session_state.viewer_page = int(cit.get('page', 1))
                            st.rerun()

# ─── RIGHT: DOCUMENT INSPECTOR PANEL ───
with col_viewer:
    st.markdown("""
    <div style="margin-bottom:4px;">
        <span style="font-size:0.7rem;font-weight:700;color:#38bdf8;letter-spacing:1.5px;">
            LIVE EVIDENCE
        </span>
        <h3 style="margin:2px 0 0 0;font-weight:800;color:#f8fafc;font-size:1.2rem;">
            Document Inspector
        </h3>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.active_doc:
        doc_info = st.session_state.active_doc
        fname = doc_info.get("filename", "Document")
        page = doc_info.get("page", "?")
        chunk_id = doc_info.get("chunk_id", "N/A")
        full_content = doc_info.get("full_content", doc_info.get("snippet", ""))

        st.markdown(f"""
        <div class="glass-card" style="border-left:4px solid #22c55e;">
            <div style="font-weight:700;color:#f8fafc;font-size:0.92rem;margin-bottom:6px;">📄 {fname}</div>
            <div style="display:flex;gap:8px;flex-wrap:wrap;">
                <span style="background:rgba(34,197,94,0.15);color:#22c55e;padding:2px 10px;
                              border-radius:12px;font-size:0.75rem;font-weight:600;">Page {page}</span>
                <span style="background:rgba(56,189,248,0.12);color:#38bdf8;padding:2px 10px;
                              border-radius:12px;font-size:0.75rem;font-weight:600;">
                    Chunk: {chunk_id}
                </span>
                <span style="background:rgba(74,222,128,0.12);color:#4ade80;padding:2px 10px;
                              border-radius:12px;font-size:0.75rem;font-weight:600;">
                    ✅ Verified Passage
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        orig_path = resolve_original_file(fname, doc_info.get("full_path", ""))
        ref_page = int(page) if str(page).isdigit() else 1
        current_page = st.session_state.viewer_page or ref_page
        orig_text, total_pages = read_original_page(orig_path, current_page)

        if orig_path and os.path.exists(orig_path):
            with open(orig_path, "rb") as orig_f:
                st.download_button(
                    label=f"⬇️ Open / Download Original ({fname})",
                    data=orig_f.read(),
                    file_name=fname,
                    use_container_width=True,
                )

        if orig_text is not None:
            if total_pages > 1:
                nav1, nav2, nav3 = st.columns([1, 1.6, 1])
                with nav1:
                    if st.button("◀ Prev", disabled=(current_page <= 1), use_container_width=True):
                        st.session_state.viewer_page = current_page - 1
                        st.rerun()
                with nav2:
                    st.markdown(
                        f"<div style='text-align:center;padding-top:6px;font-size:0.82rem;color:#93c5fd;'>"
                        f"Page <b>{current_page}</b> / {total_pages} (Ref: p.{ref_page})</div>",
                        unsafe_allow_html=True,
                    )
                with nav3:
                    if st.button("Next ▶", disabled=(current_page >= total_pages), use_container_width=True):
                        st.session_state.viewer_page = current_page + 1
                        st.rerun()
                if current_page != ref_page:
                    if st.button(f"↩ Jump back to Referenced Page {ref_page}", use_container_width=True):
                        st.session_state.viewer_page = ref_page
                        st.rerun()

            st.markdown(f"#### 📖 Original Document — Page {current_page}")
            st.markdown(f"""
            <div style="background:rgba(15,23,42,0.92);border:1px solid #38bdf8;border-radius:12px;
                        padding:16px;font-size:0.84rem;line-height:1.7;color:#e2e8f0;
                        font-family:'Courier New',monospace;max-height:420px;overflow-y:auto;">
                {html.escape(orig_text).replace(chr(10), '<br/>')}
            </div>
            """, unsafe_allow_html=True)

        with st.expander("🎯 Matched Chunk Excerpt", expanded=(orig_text is None)):
            st.markdown(f"""
            <div style="background:rgba(15,23,42,0.9);border:1px solid #22c55e;border-radius:10px;
                        padding:12px;font-size:0.82rem;line-height:1.65;color:#cbd5e1;
                        font-family:'Courier New',monospace;max-height:260px;overflow-y:auto;">
                {html.escape(full_content).replace(chr(10), '<br/>')}
            </div>
            """, unsafe_allow_html=True)

        if st.button("✕ Close Inspector", use_container_width=True):
            st.session_state.active_doc = None
            st.session_state.viewer_page = None
            st.rerun()
    else:
        st.markdown("""
        <div style="text-align:center;padding:60px 20px;background:rgba(15,23,42,0.4);
                    border-radius:14px;border:1px dashed #1e3a5f;">
            <div style="font-size:2.5rem;margin-bottom:10px;">📄</div>
            <div style="color:#475569;font-size:0.88rem;line-height:1.6;">
                No document selected.<br/>
                Ask a question, then click any <b style="color:#38bdf8;">citation badge</b>
                below an answer to inspect the exact source passage here.
            </div>
        </div>
        """, unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# PINNED BOTTOM CHAT INPUT (ChatGPT-style — native Streamlit fixed position)
# ──────────────────────────────────────────────────────────────────────────────
user_input = st.chat_input(
    "Ask about UPC, billing, rating, charging, SDP, AI engineering..."
)
final_query = prompt_query or user_input

if final_query:
    # 1. Retrieve from hybrid vector + BM25 search
    search_query = normalize_query(final_query)
    retrieved_docs = hybrid_retrieve(
        query=search_query,
        vectorstore=st.session_state.vectorstore,
        bm25_engine=st.session_state.bm25_engine,
        top_k=6  # High precision with overlap context
    )

    # 2. Run RAG pipeline — pass full chat history for memory
    with st.spinner("🔍 Searching knowledge base & synthesizing answer..."):
        response = execute_rag(
            query=final_query,
            retrieved_docs=retrieved_docs,
            mode=selected_mode,
            llm_provider=llm_choice,
            api_key=api_key,
            chat_history=st.session_state.chat_history  # ← conversation memory
        )

    # 3. Persist Q&A to history
    st.session_state.chat_history.append({
        "query": final_query,
        "response": response
    })
    save_persisted_chat(st.session_state.chat_history)

    # 4. Auto-open top citation in Document Inspector
    if response.get("citations"):
        st.session_state.active_doc = response["citations"][0]
        st.session_state.viewer_page = int(response["citations"][0].get("page", 1))

    st.rerun()
