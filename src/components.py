"""
components.py — creates the three "building blocks" the rest of the project uses:

    1. get_embeddings()   -> the EMBEDDING MODEL (turns text into vectors)
    2. get_vectorstore()  -> the VECTOR DATABASE (Chroma; stores and searches vectors)
    3. get_llm()          -> the LLM (the language model that writes answers)

Why put them in their own file?
    Both ingestion (ingest.py) and question-answering (rag.py) need the SAME
    embedding model and the SAME database. Defining them once guarantees that.

The "swap a provider" idea:
    Each function reads a setting from .env (e.g. LLM_PROVIDER=ollama) and returns
    the matching LangChain class. Because every LangChain chat model shares the
    same interface (.invoke(...)), the rest of the code never needs to change when
    you switch from a free local model to Claude or GPT. That interchangeability is
    one of the main things LangChain gives you.
"""

from functools import lru_cache

from src import config


# -----------------------------------------------------------------------------
# 1. EMBEDDINGS
# -----------------------------------------------------------------------------
# WHAT IS AN EMBEDDING?
#   A list of numbers (a "vector") that represents the MEANING of a piece of text.
#   Texts with similar meaning get vectors that are close together, even if they
#   use different words. e.g. "annual leave" and "vacation days" end up near each
#   other. all-MiniLM-L6-v2 produces 384 numbers per text.
#
# @lru_cache(maxsize=1) means: the first call builds the model, every later call
# returns the SAME object instantly. Loading a model takes seconds, so we only
# want to do it once per program run.
@lru_cache(maxsize=1)
def get_embeddings():
    """Return a LangChain embeddings object based on EMBEDDING_PROVIDER in .env."""

    if config.EMBEDDING_PROVIDER == "huggingface":
        # FREE + LOCAL. The first run downloads the model (~90 MB) from Hugging
        # Face and caches it on your laptop; after that it works offline.
        # Imports are inside the "if" so you only need the package you actually use.
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=config.HF_EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},  # a normal laptop CPU is plenty for this
            # Normalizing makes every vector length 1. Then "distance between
            # vectors" ranks results exactly like "cosine similarity" (the angle
            # between them), the standard way to compare meanings.
            encode_kwargs={"normalize_embeddings": True},
        )

    if config.EMBEDDING_PROVIDER == "openai":
        # API-BASED. Sends your text to OpenAI's servers to be embedded.
        # Needs OPENAI_API_KEY in .env (the class reads it automatically).
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=config.OPENAI_EMBEDDING_MODEL)

    if config.EMBEDDING_PROVIDER == "gemini":
        # API-BASED (Google). Reads GOOGLE_API_KEY from the environment.
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=config.GEMINI_EMBEDDING_MODEL,
            # Gemini produces 3072 numbers per text by default. 768 keeps nearly
            # all the quality while making the database 4x smaller and faster.
            output_dimensionality=768,
        )

    raise ValueError(
        f"Unknown EMBEDDING_PROVIDER '{config.EMBEDDING_PROVIDER}'. "
        "Use 'huggingface', 'openai' or 'gemini' in your .env file."
    )


# -----------------------------------------------------------------------------
# 2. VECTOR STORE (Chroma)
# -----------------------------------------------------------------------------
# WHAT IS A VECTOR DATABASE?
#   A database built to store vectors and answer the question "which stored
#   vectors are CLOSEST to this one?" very quickly. A normal database matches
#   exact values (WHERE name = 'Bob'); a vector database matches by MEANING.
#
# Chroma runs inside our Python process and saves everything to the chroma_db/
# folder, so the data survives restarts. No server or account needed.
@lru_cache(maxsize=1)
def get_vectorstore():
    """Return the Chroma vector store (created on disk if it doesn't exist yet)."""
    from langchain_chroma import Chroma

    return Chroma(
        collection_name=config.COLLECTION_NAME,
        # The vector store needs the embedding model so it can embed new chunks
        # when we add them AND embed questions when we search.
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
    )


# -----------------------------------------------------------------------------
# 3. LLM (Large Language Model)
# -----------------------------------------------------------------------------
# WHAT IS AN LLM?
#   A model trained on huge amounts of text that predicts the next words. Given
#   good instructions + context, it writes fluent answers. In RAG it is the
#   "writer": it does NOT search anything itself; we hand it the relevant text.
#
# temperature=0 means "least random": the model picks its most likely words, so
# answers are consistent and stick closely to the provided context. Higher
# temperatures (e.g. 0.8) are better for creative writing, worse for facts.
@lru_cache(maxsize=1)
def get_llm():
    """Return a LangChain chat model based on LLM_PROVIDER in .env."""

    if config.LLM_PROVIDER == "ollama":
        # FREE + LOCAL. Ollama is a separate app that runs open models (like
        # Meta's Llama) on your laptop. Install it from https://ollama.com and run
        # `ollama pull llama3.2` once. No API key, and your data never leaves your PC.
        from langchain_ollama import ChatOllama

        return ChatOllama(model=config.OLLAMA_MODEL, temperature=0)

    if config.LLM_PROVIDER == "anthropic":
        # API-BASED (Claude). ChatAnthropic automatically reads ANTHROPIC_API_KEY
        # from the environment, which load_dotenv() filled from your .env file.
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=config.ANTHROPIC_MODEL, temperature=0)

    if config.LLM_PROVIDER == "openai":
        # API-BASED (GPT). Reads OPENAI_API_KEY from the environment.
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=config.OPENAI_MODEL, temperature=0)

    if config.LLM_PROVIDER == "gemini":
        # API-BASED (Google Gemini). Has a free tier, so it's a good choice when
        # you don't want to install Ollama or pay. Reads GOOGLE_API_KEY from the
        # environment (filled from your .env file by load_dotenv()).
        # Note: no temperature here — current Gemini models use fixed sampling
        # settings and ignore it (with a warning). Grounding comes from the prompt.
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=config.GEMINI_MODEL)

    raise ValueError(
        f"Unknown LLM_PROVIDER '{config.LLM_PROVIDER}'. "
        "Use 'ollama', 'anthropic', 'openai' or 'gemini' in your .env file."
    )
