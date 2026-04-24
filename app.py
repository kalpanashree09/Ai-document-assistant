"""
Streamlit frontend for AI Document Assistant.
Run: streamlit run app.py
"""

import streamlit as st
import os, tempfile
from rag import ingest_pdf, ask

st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📄",
    layout="wide",
)

st.title("📄 AI Document Assistant")
st.caption("Upload any PDF · Ask questions · Get grounded answers with source references")

# ── Sidebar ──
with st.sidebar:
    st.header("⚙️ Setup")
    api_key = st.text_input("OpenAI API Key", type="password")
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

    st.markdown("---")
    uploaded_file = st.file_uploader("📎 Upload PDF", type=["pdf"])

    if uploaded_file and api_key:
        if st.button("📥 Process Document", type="primary", use_container_width=True):
            with st.spinner("Reading and indexing document..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
                    f.write(uploaded_file.read())
                    tmp_path = f.name
                try:
                    chain, n_pages, n_chunks = ingest_pdf(tmp_path)
                    st.session_state["chain"]    = chain
                    st.session_state["history"]  = []
                    st.session_state["doc_name"] = uploaded_file.name
                    st.session_state["n_pages"]  = n_pages
                    st.session_state["n_chunks"] = n_chunks
                    st.success(f"✅ Indexed {n_pages} pages → {n_chunks} chunks")
                except Exception as e:
                    st.error(f"Error processing PDF: {e}")
                finally:
                    os.unlink(tmp_path)

    if "doc_name" in st.session_state:
        st.markdown("---")
        st.markdown(f"**Active doc:** {st.session_state['doc_name']}")
        st.markdown(f"Pages: `{st.session_state['n_pages']}` · Chunks: `{st.session_state['n_chunks']}`")

    st.markdown("---")
    st.markdown("**Try asking:**")
    sample_qs = [
        "What is the main topic of this document?",
        "Summarise the key findings",
        "What are the conclusions?",
        "List the main points",
    ]
    for q in sample_qs:
        if st.button(q, use_container_width=True):
            st.session_state["prefill"] = q

# ── Chat area ──
if "chain" not in st.session_state:
    st.info("👈 Upload a PDF and enter your OpenAI API key in the sidebar to get started.")
else:
    # Display chat history
    for msg in st.session_state.get("history", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                st.caption(f"📖 Sources: Pages {msg['sources']}")

    # Chat input
    prefill = st.session_state.pop("prefill", "")
    question = st.chat_input("Ask anything about your document...", key="chat_input")
    if prefill and not question:
        question = prefill

    if question:
        st.session_state["history"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching document..."):
                try:
                    result = ask(st.session_state["chain"], question)
                    st.markdown(result["answer"])
                    if result["source_pages"]:
                        st.caption(f"📖 Referenced pages: {result['source_pages']}")
                    st.session_state["history"].append({
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["source_pages"],
                    })
                except Exception as e:
                    st.error(f"Error: {e}")
