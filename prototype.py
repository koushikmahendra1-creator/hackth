import streamlit as st
from pypdf import PdfReader
from io import BytesIO
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import hashlib

st.set_page_config(
    page_title="AyuGuide",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,300;0,400;0,600;1,300;1,400&family=Jost:wght@300;400;500&display=swap');

:root {
  --saffron: #C8813A;
  --cream: #F9F4EC;
  --parchment: #EDE4D3;
  --bark: #5C3D1E;
  --moss: #4A6741;
  --charcoal: #2C2416;
  --shadow: rgba(92,61,30,.12);
}

html, body, [class*="css"] { font-family: 'Jost', sans-serif; color: var(--charcoal); }
.stApp {
  background: var(--cream);
  background-image: radial-gradient(ellipse 80% 60% at 50% -10%, rgba(200,129,58,.13) 0%, transparent 70%);
}

.ayu-header { text-align:center; padding:3rem 1rem 1.5rem; }
.ayu-header::after {
  content:'';
  display:block;
  width:120px;
  height:2px;
  background:linear-gradient(90deg, transparent, var(--saffron), transparent);
  margin:1.2rem auto 0;
}
.ayu-title {
  font-family:'Cormorant Garamond',serif;
  font-size:clamp(2.8rem,7vw,5rem);
  font-weight:300;
  letter-spacing:.18em;
  color:var(--bark);
  line-height:1;
  margin:0;
}
.ayu-title span { color:var(--saffron); font-style:italic; }
.ayu-subtitle {
  font-size:.82rem;
  font-weight:300;
  letter-spacing:.35em;
  text-transform:uppercase;
  color:var(--moss);
  margin-top:.6rem;
}

.upload-card {
  background:linear-gradient(135deg,#fff9f2 0%,var(--parchment) 100%);
  border:1.5px solid rgba(200,129,58,.25);
  border-radius:20px;
  padding:2.4rem 2rem;
  box-shadow:0 8px 40px var(--shadow),inset 0 1px 0 rgba(255,255,255,.8);
}

.upload-label {
  font-family:'Cormorant Garamond',serif;
  font-size:1.4rem;
  color:var(--bark);
  margin-bottom:.4rem;
}

.upload-hint  {
  font-size:.78rem;
  letter-spacing:.12em;
  text-transform:uppercase;
  color:#9b8060;
}

.stButton > button {
  background:linear-gradient(135deg,var(--saffron) 0%,#b06b28 100%) !important;
  color:#fff !important;
  border:none !important;
  border-radius:50px !important;
  padding:.7rem 2.2rem !important;
  font-family:'Jost',sans-serif !important;
  font-size:.82rem !important;
  font-weight:500 !important;
  letter-spacing:.2em !important;
  text-transform:uppercase !important;
  box-shadow:0 4px 18px rgba(200,129,58,.35) !important;
}

.chat-header {
  font-family:'Cormorant Garamond',serif;
  font-size:1.6rem;
  font-weight:300;
  color:var(--bark);
  letter-spacing:.08em;
  padding-bottom:.5rem;
  border-bottom:1px solid rgba(200,129,58,.2);
  margin-bottom:1.2rem;
}

[data-testid="stChatInput"] > div {
  border:1.5px solid rgba(200,129,58,.3) !important;
  border-radius:50px !important;
  background:#fff !important;
  box-shadow:0 2px 12px var(--shadow) !important;
}

.ornament {
  text-align:center;
  color:var(--saffron);
  font-size:1.1rem;
  letter-spacing:.6em;
  opacity:.55;
  margin:.8rem 0;
}

.stat-chip {
  display:inline-block;
  background:rgba(200,129,58,.1);
  border:1px solid rgba(200,129,58,.25);
  border-radius:50px;
  padding:.25rem .9rem;
  font-size:.75rem;
  letter-spacing:.1em;
  color:var(--bark);
  font-weight:500;
}

[data-testid="stExpander"] {
  border:1px solid rgba(200,129,58,.18) !important;
  border-radius:12px !important;
  background:#fffaf4 !important;
}

#MainMenu, footer, header { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

for k, v in {
    "ready": False,
    "chunks": [],
    "index": None,
    "model": None,
    "messages": [],
    "last_answer_sources": [],
    "pdf_hash": "",
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_data(show_spinner=False)
def extract_text_cached(file_bytes: bytes):
    reader = PdfReader(BytesIO(file_bytes))
    return "\n".join(p.extract_text() or "" for p in reader.pages)

@st.cache_data(show_spinner=False)
def split_text_cached(text, chunk_size=800, overlap=120):
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start:start + chunk_size]
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

@st.cache_data(show_spinner=False)
def build_index_cached(chunks_tuple, model_name="all-MiniLM-L6-v2"):
    model = SentenceTransformer(model_name)
    emb = np.array(model.encode(list(chunks_tuple), convert_to_numpy=True), dtype="float32")
    faiss.normalize_L2(emb)
    idx = faiss.IndexFlatIP(emb.shape[1])
    idx.add(emb)
    return idx

def search_index(question, model, index, chunks, top_k=3):
    q = np.array(model.encode([question], convert_to_numpy=True), dtype="float32")
    faiss.normalize_L2(q)
    _, ids = index.search(q, top_k)
    return [chunks[i] for i in ids[0] if 0 <= i < len(chunks)]

def handle_question(question):
    st.session_state.messages.append({"role": "user", "content": question})
    relevant = search_index(question, st.session_state.model, st.session_state.index, st.session_state.chunks)
    answer = relevant[0] if relevant else "No relevant passage found in your manuscript."
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.last_answer_sources = relevant

st.markdown("""
<div class="ayu-header">
  <h1 class="ayu-title">Ayu<span>Guide</span></h1>
  <p class="ayu-subtitle">Ancient Wisdom · Modern Insight</p>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1, 1.6], gap="large")

with left:
    st.markdown('<div class="upload-card">', unsafe_allow_html=True)
    st.markdown('<p class="upload-label">📜 Upload Your Manuscript</p>', unsafe_allow_html=True)
    st.markdown('<p class="upload-hint">PDF • Ayurveda texts, books, research</p>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader("", type="pdf", label_visibility="collapsed")

    if uploaded_file:
        st.success(f"✓ {uploaded_file.name} ready to process")
        if st.button("⚗️ Process Manuscript"):
            with st.spinner("Extracting & indexing wisdom…"):
                file_bytes = uploaded_file.getvalue()
                pdf_hash = hashlib.md5(file_bytes).hexdigest()

                if pdf_hash == st.session_state.pdf_hash and st.session_state.ready:
                    st.info("This PDF is already processed.")
                else:
                    text = extract_text_cached(file_bytes)
                    if not text.strip():
                        st.error("No readable text found in this PDF.")
                    else:
                        chunks = split_text_cached(text)
                        model = load_model()
                        index = build_index_cached(tuple(chunks))
                        st.session_state.update(
                            chunks=chunks,
                            index=index,
                            model=model,
                            ready=True,
                            messages=[],
                            last_answer_sources=[],
                            pdf_hash=pdf_hash,
                        )
                        st.success(f"Indexed {len(chunks)} knowledge fragments.")
    else:
        st.info("Upload a PDF to begin your inquiry.")

    st.markdown('</div>', unsafe_allow_html=True)

    if st.session_state.ready:
        st.markdown('<div class="ornament">✦ ✦ ✦</div>', unsafe_allow_html=True)
        n = sum(1 for m in st.session_state.messages if m["role"] == "user")
        st.markdown(
            f'<div style="margin-top:.8rem;">'
            f'<span class="stat-chip">🌿 {len(st.session_state.chunks)} fragments</span>'
            f'&nbsp;<span class="stat-chip">💬 {n} exchanges</span></div>',
            unsafe_allow_html=True
        )

with right:
    if st.session_state.ready:
        st.markdown('<div class="chat-header">🕯 Consult the Texts</div>', unsafe_allow_html=True)

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        question = st.chat_input("Ask anything about your manuscript…")
        if question:
            with st.spinner("🌿 Consulting the texts…"):
                handle_question(question)
            st.rerun()

        if st.session_state.last_answer_sources:
            with st.expander("📖 Source Passages"):
                for i, chunk in enumerate(st.session_state.last_answer_sources, 1):
                    st.markdown(f"**Fragment {i}**")
                    st.write(chunk)
                    if i < len(st.session_state.last_answer_sources):
                        st.markdown('<div class="ornament">· · ·</div>', unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;
                    height:400px;text-align:center;opacity:.55;">
          <div style="font-size:3.5rem;margin-bottom:1rem;">📜</div>
          <p style="font-family:'Cormorant Garamond',serif;font-size:1.6rem;color:#5C3D1E;font-weight:300;margin:0;">
            Awaiting your manuscript
          </p>
          <p style="font-size:.8rem;letter-spacing:.15em;text-transform:uppercase;color:#9b8060;margin-top:.5rem;">
            Upload a PDF to begin
          </p>
        </div>
        """, unsafe_allow_html=True)