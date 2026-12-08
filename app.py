"""
app.py — the Streamlit chat app: upload documents, ask questions, see answers
and the exact source passages they came from.

Run it from the project root:
    streamlit run app.py
Then your browser opens at http://localhost:8501

HOW STREAMLIT WORKS (the one thing to understand):
    Streamlit re-runs this ENTIRE script from top to bottom every time you click
    a button or send a message. So anything we need to remember between runs
    (like the chat history) must be stored in `st.session_state`, a dictionary
    that survives re-runs. Heavy objects (the embedding model, the database)
    are cached in components.py so they're only loaded once.

This file contains NO RAG logic of its own — it just calls the same functions as
the command-line scripts: ingest_files() from ingest.py and ask() from rag.py.
Keeping UI and logic separate is good design: you can test the logic without a UI.
"""

from pathlib import Path

import streamlit as st

from src import config
from src.components import get_vectorstore
from src.ingest import find_documents, ingest_files, reset_database
from src.rag import ask, describe_source

# -----------------------------------------------------------------------------
# Page setup (must be the first Streamlit command)
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Chat With Your Documents", page_icon="📄", layout="wide")
st.title("📄 Chat With Your Documents")
st.caption("Answers come only from the documents you upload — Retrieval-Augmented Generation (RAG) with LangChain.")


def chunk_count() -> int:
    """How many chunks are currently stored in Chroma."""
    return get_vectorstore()._collection.count()


# -----------------------------------------------------------------------------
# Sidebar: managing the knowledge base (the INGESTION side of RAG)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Add documents")

    # st.file_uploader gives us the uploaded files in memory.
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if st.button("Add to knowledge base", type="primary", disabled=not uploaded_files):
        # LangChain's loaders read files from disk, so save the uploads first.
        config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        saved_paths: list[Path] = []
        for f in uploaded_files:
            path = config.UPLOAD_DIR / f.name
            path.write_bytes(f.getvalue())
            saved_paths.append(path)

        # st.spinner shows a "working..." animation while the block runs.
        with st.spinner("Loading → chunking → embedding → storing..."):
            try:
                n = ingest_files(saved_paths, verbose=False)
                if n:
                    st.success(f"Added {n} chunks from {len(saved_paths)} file(s).")
                else:
                    st.warning("No text could be extracted (scanned PDFs need OCR).")
            except Exception as e:  # show the error in the UI instead of crashing
                st.error(f"Ingestion failed: {e}")

    if st.button("Ingest everything in data/ folder"):
        files = find_documents(config.DATA_DIR)
        if not files:
            st.warning("No supported files found in data/.")
        else:
            with st.spinner(f"Ingesting {len(files)} file(s)..."):
                n = ingest_files(files, verbose=False)
            st.success(f"Added {n} chunks from {len(files)} file(s).")

    st.divider()
    st.header("2. Knowledge base")
    st.metric("Chunks stored", chunk_count())

    if st.button("Clear knowledge base"):
        reset_database()
        st.session_state.messages = []
        st.rerun()  # re-run the script immediately so the count updates

    st.divider()
    st.header("Settings (from .env)")
    st.write(f"**LLM:** {config.LLM_PROVIDER}")
    st.write(f"**Embeddings:** {config.EMBEDDING_PROVIDER}")
    st.write(f"**Chunk size / overlap:** {config.CHUNK_SIZE} / {config.CHUNK_OVERLAP}")
    st.write(f"**Chunks retrieved per question (k):** {config.TOP_K}")


# -----------------------------------------------------------------------------
# Main area: the chat (the RETRIEVAL + GENERATION side of RAG)
# -----------------------------------------------------------------------------
def show_sources(sources: list[dict], queries: list[str] | None = None) -> None:
    """Display the search queries and retrieved chunks under an answer, in a collapsible box."""
    if not sources:
        return
    with st.expander(f"📚 Sources — the {len(sources)} chunks retrieved for this answer"):
        if queries:
            # Multi-query retrieval: show every search that was run.
            st.caption("Searches run: " + " · ".join(f"“{q}”" for q in queries))
        for i, src in enumerate(sources, start=1):
            st.markdown(f"**[{i}] {src['label']}**")
            # st.text keeps the original line breaks of the chunk.
            st.text(src["text"])


# Create the chat history the first time the app loads.
# Each message is a dict: {"role": "user" or "assistant", "content": ..., "sources": [...]}
if "messages" not in st.session_state:
    st.session_state.messages = []

# Re-draw the whole conversation so far (remember: the script re-runs every time).
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_sources(msg.get("sources", []), msg.get("queries"))

if chunk_count() == 0:
    st.info("👈 Upload a document in the sidebar (or ingest the data/ folder) to get started.")

# st.chat_input draws the message box at the bottom; it returns the text when sent.
question = st.chat_input("Ask a question about your documents...")

if question:
    # Show and remember the user's message.
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Planning searches, retrieving relevant chunks and writing an answer..."):
            try:
                result = ask(question)  # <-- the whole RAG pipeline, from rag.py
                answer = result["answer"]
                # Store plain dicts (not Document objects) so history is simple data.
                sources = [
                    {"label": describe_source(doc), "text": doc.page_content}
                    for doc in result["sources"]
                ]
                queries = result["queries"]
            except Exception as e:
                # The most common causes: Ollama isn't running, or an API key is missing/wrong.
                answer = (
                    f"⚠️ Something went wrong: `{e}`\n\n"
                    "Check that Ollama is running (if LLM_PROVIDER=ollama) "
                    "or that your API key in `.env` is correct."
                )
                sources = []
                queries = []

        st.markdown(answer)
        show_sources(sources, queries)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources, "queries": queries}
    )
