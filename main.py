"""
🤖 RockyBot — GenAI News Research Tool for Equity Analysts
Main Streamlit application file.

Run with: streamlit run main.py
"""

import os
import time
import streamlit as st

# Import our custom modules
from utils.loader import load_urls
from utils.splitter import split_documents
from utils.embeddings import get_embeddings
from utils.vectorstore import create_vectorstore, save_vectorstore, load_vectorstore
from utils.qa_chain import get_qa_chain, ask_question


# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="RockyBot | News Research Tool",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS (Professional Dark Theme)
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Dark theme overrides */
    .stApp {
        background-color: #0a0f1c;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #0d1426;
        border-right: 1px solid #1a2744;
    }
    
    /* Custom title */
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00d4aa, #00a8e8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    
    .subtitle {
        color: #6b7c99;
        font-size: 1rem;
        margin-top: 0;
    }
    
    /* Chat message styling */
    .user-msg {
        background: linear-gradient(135deg, #003d5c, #00526b);
        padding: 12px 18px;
        border-radius: 18px 18px 4px 18px;
        margin: 8px 0;
        color: #e0f0ff;
        max-width: 80%;
        margin-left: auto;
        text-align: right;
    }
    
    .assistant-msg {
        background: #111b2e;
        padding: 12px 18px;
        border-radius: 18px 18px 18px 4px;
        margin: 8px 0;
        color: #c8d6e5;
        border: 1px solid #1a2744;
        max-width: 85%;
    }
    
    .source-tag {
        display: inline-block;
        background: #0d2137;
        color: #00d4aa;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        margin: 4px 4px 0 0;
        border: 1px solid #00d4aa33;
    }
    
    /* Status indicators */
    .status-success { color: #00d4aa; }
    .status-error { color: #ff6b6b; }
    .status-loading { color: #ffd93d; }
    
    /* Input styling */
    .stTextInput input {
        background-color: #111b2e !important;
        border: 1px solid #1a2744 !important;
        color: #c8d6e5 !important;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #00d4aa, #00a8e8) !important;
        color: #0a0f1c !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 2rem !important;
        width: 100% !important;
    }
    
    /* Example question cards */
    .example-card {
        background: #111b2e;
        border: 1px solid #1a2744;
        border-radius: 12px;
        padding: 16px;
        margin: 8px 0;
        cursor: pointer;
        transition: all 0.2s;
    }
    
    .example-card:hover {
        border-color: #00d4aa;
        background: #0d2137;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SESSION STATE INITIALIZATION
# ─────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "processed" not in st.session_state:
    st.session_state.processed = False
if "num_chunks" not in st.session_state:
    st.session_state.num_chunks = 0
if "num_articles" not in st.session_state:
    st.session_state.num_articles = 0


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="main-title">📰 RockyBot</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">AI News Research Tool for Equity Analysts</p>', unsafe_allow_html=True)
    st.markdown("---")
    
    st.markdown("### 🔗 Paste Article URLs")
    st.caption("Paste up to 3 news article or financial report URLs below.")
    
    url1 = st.text_input("URL 1", placeholder="https://example.com/article-1", label_visibility="collapsed")
    url2 = st.text_input("URL 2", placeholder="https://example.com/article-2", label_visibility="collapsed")
    url3 = st.text_input("URL 3", placeholder="https://example.com/article-3", label_visibility="collapsed")
    
    st.markdown("")
    process_clicked = st.button("⚡ Process Articles", use_container_width=True)
    
    # ── Processing Logic ──
    if process_clicked:
        urls = [url1, url2, url3]
        urls = [u for u in urls if u.strip()]
        
        if not urls:
            st.error("❌ Please enter at least one URL.")
        elif not os.getenv("GOOGLE_API_KEY") and not st.secrets.get("GOOGLE_API_KEY"):
            st.error("❌ No Gemini API key found. Add it to your .env file.")
        else:
            progress = st.empty()
            status_area = st.empty()
            
            try:
                # Step 1: Load URLs
                progress.markdown('<p class="status-loading">⏳ Fetching articles...</p>', unsafe_allow_html=True)
                documents = load_urls(urls)
                
                if not documents:
                    st.error("❌ Could not load any articles. Check your URLs.")
                else:
                    st.session_state.num_articles = len(documents)
                    progress.markdown(f'<p class="status-success">✅ Loaded {len(documents)} article(s)</p>', unsafe_allow_html=True)
                    time.sleep(0.5)
                    
                    # Step 2: Split text
                    progress.markdown('<p class="status-loading">⏳ Splitting into chunks...</p>', unsafe_allow_html=True)
                    chunks = split_documents(documents)
                    st.session_state.num_chunks = len(chunks)
                    progress.markdown(f'<p class="status-success">✅ Created {len(chunks)} chunks</p>', unsafe_allow_html=True)
                    time.sleep(0.5)
                    
                    # Step 3: Create embeddings + FAISS index
                    progress.markdown('<p class="status-loading">⏳ Building vector index...</p>', unsafe_allow_html=True)
                    embeddings = get_embeddings()
                    vectorstore = create_vectorstore(chunks, embeddings)
                    save_vectorstore(vectorstore)
                    st.session_state.vectorstore = vectorstore
                    progress.markdown('<p class="status-success">✅ FAISS index ready</p>', unsafe_allow_html=True)
                    time.sleep(0.5)
                    
                    # Step 4: Create QA chain
                    progress.markdown('<p class="status-loading">⏳ Initializing QA chain...</p>', unsafe_allow_html=True)
                    st.session_state.qa_chain = get_qa_chain(vectorstore)
                    st.session_state.processed = True
                    
                    progress.markdown('<p class="status-success">✅ Ready! Ask me anything.</p>', unsafe_allow_html=True)
            
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
    
    # ── Processing Stats ──
    if st.session_state.processed:
        st.markdown("---")
        st.markdown("### 📊 Index Stats")
        col1, col2 = st.columns(2)
        col1.metric("Articles", st.session_state.num_articles)
        col2.metric("Chunks", st.session_state.num_chunks)
        st.success("🟢 Index Active")


# ─────────────────────────────────────────────
# MAIN CHAT AREA
# ─────────────────────────────────────────────
st.markdown('<p class="main-title">📰 RockyBot</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Ask questions about your financial news articles</p>', unsafe_allow_html=True)

# ── Empty State (before processing) ──
if not st.session_state.processed:
    st.markdown("---")
    st.markdown("### 👋 Welcome! Here's how to get started:")
    st.markdown("""
    1. **Paste URLs** of financial news articles in the sidebar (up to 3)
    2. **Click "Process Articles"** to fetch, chunk, and index the content
    3. **Ask questions** below and get AI-powered answers with source citations
    """)
    
    st.markdown("### 💡 Example Questions You Can Ask:")
    example_questions = [
        "What was the company's revenue growth this quarter?",
        "What risks did management highlight in the earnings call?",
        "Summarize the key takeaways across all articles.",
        "What is the market outlook mentioned in these reports?",
        "Compare the financial performance discussed in different articles."
    ]
    for q in example_questions:
        st.markdown(f"""<div class="example-card">🔍 {q}</div>""", unsafe_allow_html=True)

# ── Chat History ──
if st.session_state.chat_history:
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="user-msg">{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="assistant-msg">{msg["content"]}</div>', unsafe_allow_html=True)
            if msg.get("sources"):
                sources_html = ""
                for src in msg["sources"]:
                    sources_html += f'<a href="{src}" target="_blank" class="source-tag">📎 {src[:50]}...</a> '
                st.markdown(sources_html, unsafe_allow_html=True)

# ── Question Input ──
st.markdown("---")
question = st.text_input(
    "Ask a question",
    placeholder="e.g., What was the revenue guidance for next quarter?",
    disabled=not st.session_state.processed,
    label_visibility="collapsed"
)

if question and st.session_state.processed:
    # Add user message
    st.session_state.chat_history.append({"role": "user", "content": question})
    
    # Get answer
    with st.spinner("🤔 Analyzing articles..."):
        result = ask_question(st.session_state.qa_chain, question)
    
    # Parse sources
    sources = []
    if result["sources"]:
        sources = [s.strip() for s in result["sources"].split(",") if s.strip()]
    
    # Add assistant message
    st.session_state.chat_history.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": sources
    })
    
    # Rerun to display updated chat
    st.rerun()
