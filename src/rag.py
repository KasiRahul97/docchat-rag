"""
rag.py — the QUESTION-ANSWERING pipeline. Uses the database built by ingest.py.

    question ──► RETRIEVE relevant chunks ──► GENERATE answer from those chunks
                 (core idea 3)                (core idea 4)

Run it from the project root:
    python -m src.rag "How many days of annual leave do employees get?"
    python -m src.rag            # no question -> interactive mode, type 'exit' to quit

It prints the answer AND the exact chunks that were retrieved, so you can see
retrieval working with your own eyes.
"""

import sys

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src import config
from src.components import get_llm, get_vectorstore


# =============================================================================
# CORE IDEA 3 — RETRIEVAL
# =============================================================================
# WHAT IS A RETRIEVER?
#   A LangChain object with one job: given a question (a string), return the most
#   relevant Documents. It's a standard interface — `retriever.invoke(question)` —
#   so you could swap Chroma for another vector database, or for a keyword search
#   engine, without touching the rest of the code.
#
# What happens inside `retriever.invoke("How much leave do I get?")`:
#   1. The QUESTION is embedded with the SAME embedding model used for the chunks
#      (that's essential — vectors from different models aren't comparable).
#   2. Chroma compares the question vector with every stored chunk vector and
#      finds the k closest ones ("nearest neighbours" / "similarity search").
#   3. Those k chunks come back as Documents, text + metadata.
#   Notice: it matches MEANING. A chunk saying "staff receive 25 vacation days"
#   can be found by "How much leave do I get?" even with zero shared keywords.
def get_retriever():
    """Turn the Chroma vector store into a LangChain retriever that returns the TOP_K best chunks."""
    return get_vectorstore().as_retriever(
        search_type="similarity",              # plain "closest vectors" search
        search_kwargs={"k": config.TOP_K},     # how many chunks to return
    )


# -----------------------------------------------------------------------------
# Retrieval upgrade: MULTI-QUERY RETRIEVAL
# -----------------------------------------------------------------------------
# The weakness of a single search: it finds chunks similar to your WHOLE question.
# Questions that combine or compare several things ("Is anything from document A
# in document B?") need several different pieces of evidence, and one search
# usually finds only the piece whose wording is closest to the question.
#
# The fix: let the LLM rewrite the question into a few short, focused search
# queries — one per piece of information needed — then search for each one and
# merge the results (removing duplicates). This is a standard technique
# ("query decomposition" / "multi-query retrieval").
QUERY_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You help a search engine find passages in a user's documents. "
        "Rewrite the user's question into at most {n} short, specific search queries. "
        "If the question involves several documents, topics or things to compare, "
        "write one query for each of them. "
        "Documents often use different words than the user (e.g. 'problem statements' or "
        "'tasks' instead of 'projects'), so phrase queries the way the documents likely would. "
        "Output ONLY the queries, one per line, with no numbering or extra text.",
    ),
    ("human", "{question}"),
])


def generate_search_queries(question: str) -> list[str]:
    """Return the original question plus up to MAX_SEARCH_QUERIES LLM-written search queries."""
    queries = [question]  # always search the user's own wording too
    if not config.MULTI_QUERY:
        return queries

    try:
        # Another small LCEL chain: prompt -> LLM -> plain text
        text = (QUERY_PROMPT | get_llm() | StrOutputParser()).invoke(
            {"question": question, "n": config.MAX_SEARCH_QUERIES}
        )
    except Exception:
        # If the LLM call fails (no internet, rate limit...), fall back to a
        # normal single search instead of crashing.
        return queries

    for line in text.splitlines():
        # Strip bullets/numbers in case the model adds them anyway ("1. ", "- ")
        q = line.strip().lstrip("-*•0123456789.) ").strip()
        if q and q.lower() != question.lower():
            queries.append(q)
    return queries[: config.MAX_SEARCH_QUERIES + 1]


def chunk_key(doc: Document) -> tuple:
    """(file, page, position in page) uniquely identifies a chunk."""
    return (doc.metadata.get("source"), doc.metadata.get("page"), doc.metadata.get("start_index"))


# -----------------------------------------------------------------------------
# Retrieval upgrade: NEIGHBOR EXPANSION
# -----------------------------------------------------------------------------
# Chunking cuts documents at fixed sizes, so related text can land in different
# chunks — e.g. a heading in one chunk and the list under it in the next.
# Similarity search may find the heading but not the list. So for each retrieved
# chunk we also fetch the chunk(s) right before and after it on the same page,
# using the metadata (source, page, start_index) that ingestion stored.
def add_neighbors(chunks: list[Document]) -> list[Document]:
    """Return the chunks plus their immediate neighbours, without duplicates."""
    if config.NEIGHBOR_CHUNKS <= 0:
        return chunks

    vectorstore = get_vectorstore()
    page_cache: dict[tuple, list[Document]] = {}
    expanded: list[Document] = []
    seen = set()

    for doc in chunks:
        source, page = doc.metadata.get("source"), doc.metadata.get("page")
        if (source, page) not in page_cache:
            # Fetch every chunk of this file from Chroma by METADATA (no vector search),
            # keep the ones on the same page, and sort them into reading order.
            stored = vectorstore.get(where={"source": source}, include=["documents", "metadatas"])
            siblings = [Document(page_content=text, metadata=meta)
                        for text, meta in zip(stored["documents"], stored["metadatas"])
                        if meta.get("page") == page]
            siblings.sort(key=lambda d: d.metadata.get("start_index", 0))
            page_cache[(source, page)] = siblings
        siblings = page_cache[(source, page)]

        # Find this chunk's position, then take the window around it.
        positions = [chunk_key(s) for s in siblings]
        i = positions.index(chunk_key(doc)) if chunk_key(doc) in positions else None
        window = [doc] if i is None else siblings[max(0, i - config.NEIGHBOR_CHUNKS): i + config.NEIGHBOR_CHUNKS + 1]

        for d in window:
            if chunk_key(d) not in seen:
                seen.add(chunk_key(d))
                expanded.append(d)
    return expanded


def retrieve(question: str) -> tuple[list[Document], list[str]]:
    """Multi-query search + neighbour expansion. Returns (chunks, queries used)."""
    retriever = get_retriever()
    queries = generate_search_queries(question)

    # 1. One similarity search per query; merge, removing duplicates.
    hits: list[Document] = []
    seen = set()
    for q in queries:
        for doc in retriever.invoke(q):
            if chunk_key(doc) not in seen:  # several queries can find the same chunk
                seen.add(chunk_key(doc))
                hits.append(doc)

    # 2. Add each hit's neighbours, then cap the total so the prompt stays a sensible size.
    chunks = add_neighbors(hits)[: config.MAX_CONTEXT_CHUNKS]

    # 3. Put chunks back in READING ORDER (grouped by file, then page, then position),
    #    so the LLM reads each document's text in its natural sequence.
    file_order = {}
    for d in chunks:
        file_order.setdefault(d.metadata.get("source"), len(file_order))
    chunks.sort(key=lambda d: (file_order[d.metadata.get("source")],
                               d.metadata.get("page", 0), d.metadata.get("start_index", 0)))
    return chunks, queries


# =============================================================================
# CORE IDEA 4 — GENERATION
# =============================================================================
# THE PROMPT is where "answer ONLY from the documents" is enforced. We give the
# LLM strict rules, then paste in the retrieved chunks as CONTEXT, then the question.
#
# WHAT IS A PROMPT TEMPLATE?
#   A LangChain object that holds text with blanks like {context} and {question},
#   and fills them in at run time. "system" = instructions/rules for the model;
#   "human" = the user's turn of the conversation.
RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant that answers questions using ONLY the context below.\n"
        "Rules:\n"
        "1. Use only facts stated in the context. Do not use outside knowledge.\n"
        "2. If the context contains NOTHING relevant to the question, reply exactly: "
        "\"I don't know based on the provided documents.\" "
        "If it answers only part of the question, answer that part and say clearly what is missing.\n"
        "3. You may combine and compare facts from different sources. For comparison or "
        "matching questions, list the relevant items from each source, then compare them and "
        "give a direct yes/no answer. Do not refuse just because a document might contain "
        "more items than the context shows.\n"
        "4. Cite the sources you used with their numbers, like [1] or [2].\n"
        "5. Be concise and clear.\n\n"
        "Context:\n{context}",
    ),
    ("human", "{question}"),
])


def format_docs(docs: list[Document]) -> str:
    """Glue the retrieved chunks into one numbered block of text for the prompt.

    Example output:
        [1] (handbook.pdf, page 3)
        Employees receive 25 days of annual leave...

        [2] (handbook.pdf, page 4)
        ...
    The numbers let the LLM cite sources, and let us match citations to chunks.
    """
    blocks = []
    for i, doc in enumerate(docs, start=1):
        blocks.append(f"[{i}] ({describe_source(doc)})\n{doc.page_content}")
    return "\n\n".join(blocks)


def describe_source(doc: Document) -> str:
    """Human-friendly label for a chunk, e.g. 'handbook.pdf, page 3'."""
    label = doc.metadata.get("source", "unknown file")
    if "page" in doc.metadata:
        # Our PDF loader counts pages from 0; humans count from 1.
        label += f", page {doc.metadata['page'] + 1}"
    return label


# WHAT IS A CHAIN?
#   A sequence of steps where each step's output feeds the next step's input.
#   In modern LangChain you build chains with the pipe symbol "|" (this style is
#   called LCEL — LangChain Expression Language), like a production line:
#
#       RAG_PROMPT   -> fills {context} and {question} into the template
#     | get_llm()    -> sends the finished prompt to the LLM, gets back a message
#     | StrOutputParser() -> pulls just the text out of that message object
#
#   Calling generation_chain.invoke({"context": ..., "question": ...}) runs all
#   three steps in order and returns a plain string: the answer.
def build_generation_chain():
    """Build the prompt -> LLM -> text chain."""
    return RAG_PROMPT | get_llm() | StrOutputParser()


# =============================================================================
# Putting retrieval + generation together
# =============================================================================
def ask(question: str) -> dict:
    """Answer a question from the documents.

    Returns {"answer": str, "sources": [Document, ...], "queries": [str, ...]}.
    We do retrieval and generation as two visible steps (rather than one opaque
    chain) so we can return the retrieved chunks and SHOW them to the user.
    """
    # If the database is empty there is nothing to ground an answer in.
    # Don't even call the LLM — it would be tempted to answer from memory.
    if get_vectorstore()._collection.count() == 0:
        return {
            "answer": "The knowledge base is empty. Please ingest some documents first.",
            "sources": [],
            "queries": [],
        }

    # ---- Step 3: RETRIEVE (one search per generated query, merged) ------------
    source_docs, queries = retrieve(question)

    # ---- Step 4: GENERATE ----------------------------------------------------
    generation_chain = build_generation_chain()
    answer = generation_chain.invoke({
        "context": format_docs(source_docs),
        "question": question,
    })

    return {"answer": answer, "sources": source_docs, "queries": queries}


# =============================================================================
# Command-line interface
# =============================================================================
def print_result(question: str, result: dict) -> None:
    """Pretty-print the answer followed by the chunks it was based on."""
    print("\n" + "=" * 80)
    print(f"QUESTION: {question}")
    print("=" * 80)
    print(f"\nANSWER:\n{result['answer']}\n")
    print("-" * 80)
    print("SEARCH QUERIES USED (your question + LLM-written sub-queries):")
    for q in result["queries"]:
        print(f"   - {q}")
    print("-" * 80)
    print(f"RETRIEVED CHUNKS ({len(result['sources'])} chunks: up to {config.TOP_K} per query, "
          f"plus {config.NEIGHBOR_CHUNKS} neighbour(s) each side, in reading order):")
    for i, doc in enumerate(result["sources"], start=1):
        preview = doc.page_content[:300].replace("\n", " ")
        print(f"\n[{i}] {describe_source(doc)}")
        print(f"    {preview}{'...' if len(doc.page_content) > 300 else ''}")
    print()


if __name__ == "__main__":
    print(f"Using LLM provider: {config.LLM_PROVIDER} | embeddings: {config.EMBEDDING_PROVIDER}")

    if len(sys.argv) > 1:
        # A question was given on the command line: answer it once and exit.
        q = " ".join(sys.argv[1:])
        print_result(q, ask(q))
    else:
        # Interactive mode: keep asking until the user types exit.
        print("Ask a question about your documents (type 'exit' to quit).")
        while True:
            q = input("\nYou: ").strip()
            if q.lower() in {"exit", "quit", ""}:
                break
            print_result(q, ask(q))
