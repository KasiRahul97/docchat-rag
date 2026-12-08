"""
ingest.py — the INGESTION pipeline: turns your documents into a searchable
vector database. You run this BEFORE asking questions.

    documents ──► LOAD ──► CHUNK ──► EMBED ──► STORE in Chroma
                  (A)      (1)       (2)       (B)

Run it from the project root:
    python -m src.ingest              # ingests every PDF/TXT/MD file in data/
    python -m src.ingest --reset      # wipes the database first, then ingests

KEY LANGCHAIN IDEA — the "Document":
    LangChain represents every piece of text as a `Document` object with two parts:
        doc.page_content -> the text itself (a string)
        doc.metadata     -> a dictionary of extra info, e.g. {"source": "handbook.pdf", "page": 3}
    Every stage below takes Documents in and gives Documents out. The metadata
    travels with the text all the way through, which is how we can later show
    the user WHICH file and page an answer came from.
"""

import argparse
import hashlib
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src import config
from src.components import get_vectorstore


# =============================================================================
# STAGE A — LOAD: read files into LangChain Documents
# =============================================================================
# WHAT IS A DOCUMENT LOADER?
#   Anything that reads a source (PDF, Word file, web page, database...) and
#   returns a list of LangChain Documents. Once text is in Document form, the
#   rest of the pipeline doesn't care where it came from — swapping file types
#   just means swapping the loader.
#
# A note on versions: LangChain used to ship ready-made loaders (PyPDFLoader,
# TextLoader) in the `langchain-community` package, but that package was
# officially sunset in 2026. LangChain now recommends dedicated integration
# packages or simply writing small loaders in your own code. Loading a PDF or a
# text file takes only a few lines, so we write our own — it also shows that a
# "loader" is nothing magic: read text, wrap it in Document objects.
def load_pdf(file_path: Path) -> list[Document]:
    """Read a PDF and return ONE Document PER PAGE.

    One-per-page means each chunk later knows its page number, which is what
    lets the app cite "handbook.pdf, page 3".
    """
    reader = PdfReader(file_path)  # pypdf opens the PDF
    docs = []
    for page_number, page in enumerate(reader.pages):  # enumerate counts from 0
        # extract_text() pulls the text layer out of the page. Scanned pages
        # (photos) have no text layer and return "" — we filter those later.
        #
        # extraction_mode="layout" rebuilds lines from where words sit on the
        # page. The default mode trusts the PDF's internal word order, and some
        # PDFs (e.g. ones exported from web editors) store every word on its own
        # line — "Yubi\n \nEngineering\n \nCampus..." — which wastes half of each
        # chunk on whitespace and garbles the meaning the embedding model sees.
        raw_text = page.extract_text(extraction_mode="layout") or ""
        docs.append(Document(
            page_content=clean_text(raw_text),
            # metadata travels with the text through every later step.
            metadata={"source": file_path.name, "page": page_number},
        ))
    return docs


def clean_text(text: str) -> str:
    """Tidy extracted PDF text without destroying its paragraph structure.

    Layout mode pads lines with spaces to mimic the page (indents, right-aligned
    dates). Those spaces carry no meaning, so we squeeze them, and we collapse
    runs of blank lines into a single blank line (a paragraph break) — which is
    exactly the boundary our text splitter likes to split on.
    """
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_text(file_path: Path) -> list[Document]:
    """Read a .txt or .md file and return it as ONE Document."""
    # encoding="utf-8" avoids crashes on Windows with special characters.
    text = file_path.read_text(encoding="utf-8")
    return [Document(page_content=text, metadata={"source": file_path.name})]


def load_document(file_path: Path) -> list[Document]:
    """Pick the right loader for the file type and return a list of Documents."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(file_path)
    if suffix in {".txt", ".md"}:
        return load_text(file_path)
    raise ValueError(f"Unsupported file type: {file_path.name}")


# =============================================================================
# CORE IDEA 1 — CHUNKING: split documents into small, overlapping pieces
# =============================================================================
# WHY CHUNK AT ALL? Three reasons:
#   1. PRECISION: one vector for a whole 50-page PDF would be a blurry "average"
#      of everything in it. One vector per paragraph captures a specific idea, so
#      search can find the exact passage that answers a question.
#   2. LIMITS: embedding models only read a limited amount of text (ours ~256
#      tokens), and LLMs have a limited "context window" (max input size).
#   3. COST & FOCUS: sending the LLM 4 relevant paragraphs is cheaper and gives
#      better answers than sending it 50 pages of mostly irrelevant text.
#
# WHAT IS A TEXT SPLITTER?
#   A LangChain class that cuts Documents into smaller Documents ("chunks").
#   RecursiveCharacterTextSplitter is the recommended default. "Recursive" means it
#   tries to split on the most natural boundary first, and only falls back to
#   cruder ones if a piece is still too big:
#        paragraphs ("\n\n")  ->  lines ("\n")  ->  words (" ")  ->  characters
#   So chunks tend to end at paragraph/sentence boundaries instead of mid-word.
def split_documents(docs: list[Document]) -> list[Document]:
    """Split Documents into overlapping chunks (still Documents, with metadata kept)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,        # max characters per chunk (800)
        chunk_overlap=config.CHUNK_OVERLAP,  # characters shared between neighbours (150)
        # add_start_index=True records where each chunk starts in the original
        # text (metadata["start_index"]) — handy for debugging and unique IDs.
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)

    # Scanned PDFs (photos of pages) contain no extractable text and produce
    # empty chunks. Drop them — an empty chunk can never answer anything.
    return [c for c in chunks if c.page_content.strip()]


def make_chunk_id(chunk: Document) -> str:
    """Build a stable, unique ID for a chunk from its file, page and position.

    Why bother? If you ingest the same file twice, the same chunk gets the same ID,
    so the database UPDATES it instead of storing a duplicate copy.
    """
    key = f"{chunk.metadata.get('source')}|{chunk.metadata.get('page', 0)}|{chunk.metadata.get('start_index', 0)}"
    # hashlib turns that string into a short fixed-length fingerprint.
    return hashlib.md5(key.encode("utf-8")).hexdigest()


# =============================================================================
# CORE IDEA 2 — EMBEDDING + STAGE B — STORE
# =============================================================================
# You might expect a separate "embed" step here. With LangChain, the vector store
# was given the embedding model when we created it (see components.py), so
# `vectorstore.add_documents(chunks)` does BOTH jobs in one call:
#     for each chunk:  vector = embedding_model.embed(chunk.page_content)
#                      save (id, vector, text, metadata) into Chroma
# The text and metadata are stored alongside the vector, so search results come
# back as readable Documents, not just numbers.
def store_chunks(chunks: list[Document]) -> None:
    """Embed the chunks and save them in Chroma, replacing older versions of the same files."""
    vectorstore = get_vectorstore()

    # If a file was ingested before (maybe an older version), delete its old
    # chunks first so stale text can't show up in answers.
    for source in {c.metadata["source"] for c in chunks}:
        old = vectorstore.get(where={"source": source})  # metadata filter
        if old["ids"]:
            vectorstore.delete(ids=old["ids"])

    ids = [make_chunk_id(c) for c in chunks]
    vectorstore.add_documents(documents=chunks, ids=ids)


# =============================================================================
# The full pipeline
# =============================================================================
def ingest_files(file_paths: list[Path], verbose: bool = True) -> int:
    """Run LOAD -> CHUNK -> EMBED -> STORE on the given files. Returns the number of chunks stored.

    The Streamlit app calls this function too, so the logic lives in one place.
    """
    say = print if verbose else (lambda *args, **kwargs: None)  # print only when verbose

    # ---- LOAD ----------------------------------------------------------------
    say(f"\n[LOAD] Reading {len(file_paths)} file(s)...")
    docs: list[Document] = []
    for path in file_paths:
        file_docs = load_document(path)
        say(f"   - {path.name}: {len(file_docs)} document(s) (PDFs give one per page)")
        docs.extend(file_docs)

    # ---- CHUNK (core idea 1) -------------------------------------------------
    chunks = split_documents(docs)
    say(f"\n[CHUNK] Split into {len(chunks)} chunks "
        f"(max {config.CHUNK_SIZE} chars, {config.CHUNK_OVERLAP} chars overlap).")
    if not chunks:
        say("   No text found. Is the PDF a scanned image? Those need OCR first.")
        return 0
    say("   Example chunk (first 200 chars):")
    say(f"   >>> {chunks[0].page_content[:200]!r}")
    say(f"   >>> metadata: {chunks[0].metadata}")

    # ---- EMBED + STORE (core idea 2) -----------------------------------------
    say(f"\n[EMBED + STORE] Turning each chunk into a vector with "
        f"'{config.EMBEDDING_PROVIDER}' embeddings and saving to Chroma...")
    say("   (The first run downloads the embedding model - this can take a minute.)")
    store_chunks(chunks)

    total = get_vectorstore()._collection.count()  # ask Chroma how many chunks it holds
    say(f"   Done. The database now holds {total} chunks in '{config.CHROMA_DIR.name}/'.\n")
    return len(chunks)


def find_documents(folder: Path) -> list[Path]:
    """Return every supported file in a folder (and its sub-folders)."""
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTENSIONS
    )


def reset_database() -> None:
    """Delete every chunk from the vector store (start fresh)."""
    get_vectorstore().reset_collection()


# This block only runs when you execute the file directly (python -m src.ingest),
# not when another file imports it.
if __name__ == "__main__":
    # argparse reads command-line options like --reset.
    parser = argparse.ArgumentParser(description="Ingest documents into the Chroma vector store.")
    parser.add_argument("--reset", action="store_true", help="delete all stored chunks before ingesting")
    args = parser.parse_args()

    if args.reset:
        reset_database()
        print("[RESET] Vector store emptied.")

    files = find_documents(config.DATA_DIR)
    if not files:
        print(f"No PDF/TXT/MD files found in {config.DATA_DIR}. Add some and run again.")
    else:
        ingest_files(files)
