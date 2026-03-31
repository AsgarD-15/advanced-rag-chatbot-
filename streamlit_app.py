"""Streamlit chat UI for the Advanced RAG Chatbot.

Features:
- Document upload sidebar
- Conversational chat interface
- Expandable source citations with relevance scores
- Settings panel for chunk size, top-k, and re-ranker toggle
"""

from __future__ import annotations

import streamlit as st
import requests

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Advanced RAG Chatbot",
    page_icon="🔍",
    layout="wide",
)

# ------------------------------------------------------------------
# Session state
# ------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# ------------------------------------------------------------------
# Sidebar -- settings + upload
# ------------------------------------------------------------------

with st.sidebar:
    st.header("Settings")
    collection_name = st.text_input("Collection name", value="documents")
    chunk_size = st.slider("Chunk size", 128, 2048, 512, step=64)
    chunk_overlap = st.slider("Chunk overlap", 0, 256, 64, step=16)
    top_k = st.slider("Top-K retrieval", 1, 30, 10)
    top_k_reranked = st.slider("Top-K after re-rank", 1, 15, 5)
    use_reranker = st.checkbox("Enable cross-encoder re-ranker", value=True)

    st.divider()
    st.header("Upload Documents")
    uploaded_files = st.file_uploader(
        "Drag and drop files (PDF, TXT, MD, DOCX)",
        type=["pdf", "txt", "md", "docx"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        for uf in uploaded_files:
            with st.spinner(f"Ingesting {uf.name}..."):
                try:
                    resp = requests.post(
                        f"{API_BASE}/ingest",
                        files={"file": (uf.name, uf.getvalue(), uf.type or "application/octet-stream")},
                        params={
                            "collection_name": collection_name,
                            "chunk_size": chunk_size,
                            "chunk_overlap": chunk_overlap,
                        },
                        timeout=120,
                    )
                    if resp.ok:
                        data = resp.json()
                        st.success(
                            f"Ingested **{uf.name}**: "
                            f"{data['num_chunks']} chunks into `{data['collection']}`"
                        )
                    else:
                        st.error(f"Failed: {resp.text}")
                except requests.ConnectionError:
                    st.error("Cannot connect to API. Is the server running?")

    st.divider()
    st.header("System Status")
    try:
        health = requests.get(f"{API_BASE}/health", timeout=5).json()
        st.metric("Qdrant", "Connected" if health["qdrant_connected"] else "Disconnected")
        st.metric("Re-ranker", "Available" if health["reranker_available"] else "Unavailable")
    except Exception:
        st.warning("API unreachable")

# ------------------------------------------------------------------
# Main chat area
# ------------------------------------------------------------------

st.title("Advanced RAG Chatbot")
st.caption("Ask questions about your uploaded documents.")

# Display history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander(f"Sources ({len(msg['citations'])} citations)"):
                for i, cit in enumerate(msg["citations"], 1):
                    score_pct = f"{cit['score'] * 100:.1f}%" if cit.get("score") else "N/A"
                    page_info = f", page {cit['page']}" if cit.get("page") else ""
                    st.markdown(
                        f"**[{i}] {cit['source']}{page_info}** "
                        f"(relevance: {score_pct})\n\n"
                        f"> {cit['text']}"
                    )
        if msg.get("metadata"):
            with st.expander("Pipeline metadata"):
                st.json(msg["metadata"])

# Chat input
if prompt := st.chat_input("Ask a question..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Call API
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                resp = requests.post(
                    f"{API_BASE}/query",
                    json={
                        "question": prompt,
                        "collection_name": collection_name,
                        "top_k": top_k,
                        "top_k_reranked": top_k_reranked,
                        "use_reranker": use_reranker,
                    },
                    timeout=120,
                )
                if resp.ok:
                    data = resp.json()
                    answer = data["answer"]
                    citations = data.get("citations", [])
                    metadata = data.get("metadata", {})

                    st.markdown(answer)

                    if citations:
                        with st.expander(f"Sources ({len(citations)} citations)"):
                            for i, cit in enumerate(citations, 1):
                                score_pct = (
                                    f"{cit['score'] * 100:.1f}%"
                                    if cit.get("score")
                                    else "N/A"
                                )
                                page_info = f", page {cit['page']}" if cit.get("page") else ""
                                st.markdown(
                                    f"**[{i}] {cit['source']}{page_info}** "
                                    f"(relevance: {score_pct})\n\n"
                                    f"> {cit['text']}"
                                )

                    if metadata:
                        with st.expander("Pipeline metadata"):
                            st.json(metadata)

                    # Save to history
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "citations": citations,
                            "metadata": metadata,
                        }
                    )
                else:
                    err = f"API error: {resp.status_code} -- {resp.text}"
                    st.error(err)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": err}
                    )
            except requests.ConnectionError:
                msg = "Cannot connect to the API server. Please ensure it is running on port 8000."
                st.error(msg)
                st.session_state.messages.append({"role": "assistant", "content": msg})
