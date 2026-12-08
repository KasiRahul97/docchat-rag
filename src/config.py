"""
config.py — ALL the project's settings live in one place.

Why a separate config file?
    If the chunk size or folder paths were scattered across many files, changing
    them would be error-prone. Here, every other file just does
    `from src import config` and reads e.g. `config.CHUNK_SIZE`.

Where do the values come from?
    - Secrets and "which provider" choices come from the .env file
      (loaded by python-dotenv into environment variables).
    - Everything else (chunk size, folder paths) is a plain constant below.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# load_dotenv() reads the .env file and copies each line (KEY=value) into the
# process's environment variables. After this, os.getenv("KEY") returns value.
# This is how we keep API keys OUT of the code: the code only knows the NAME
# of the key, never the key itself.
load_dotenv()

# -----------------------------------------------------------------------------
# Folder paths
# -----------------------------------------------------------------------------
# Path(__file__) is this file (src/config.py). .parent is src/, .parent again is
# the project root. Building paths this way means the project works no matter
# which folder you run commands from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"              # put your documents here
UPLOAD_DIR = DATA_DIR / "uploads"             # files uploaded via the Streamlit app
CHROMA_DIR = PROJECT_ROOT / "chroma_db"       # where Chroma saves the vectors on disk

# A "collection" in Chroma is like a table in a normal database.
COLLECTION_NAME = "my_documents"

# File types our loaders know how to read.
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

# -----------------------------------------------------------------------------
# Step 1 settings: CHUNKING
# -----------------------------------------------------------------------------
# CHUNK_SIZE is measured in CHARACTERS (not words). ~800 characters is roughly
# 150-200 words — about a paragraph or two.
#
# Why 800 and not, say, 3000? Our free embedding model (all-MiniLM-L6-v2) only
# reads the first ~256 tokens (~1000 characters) of any text and silently ignores
# the rest. Keeping chunks under that limit means every word gets "seen".
CHUNK_SIZE = 800

# CHUNK_OVERLAP: how many characters each chunk shares with the previous one.
# If a key sentence falls on the boundary between two chunks, the overlap makes
# sure it appears whole in at least one of them. ~15-20% of chunk size is typical.
CHUNK_OVERLAP = 150

# -----------------------------------------------------------------------------
# Step 3 settings: RETRIEVAL
# -----------------------------------------------------------------------------
# TOP_K: how many chunks to retrieve per question. Too few -> the answer might be
# missing; too many -> irrelevant text distracts the LLM and costs more tokens.
TOP_K = 4

# MULTI-QUERY RETRIEVAL: before searching, ask the LLM to split the question into
# a few focused search queries, search for each, and merge the results.
# Plain retrieval does ONE search with your exact wording, so a question like
# "Are any projects from the Yubi assignment on my resume?" mostly matches chunks
# that mention "Yubi assignment" and misses the resume's project list entirely.
# Splitting it into "problem statements in the Yubi assignment" + "projects on the
# resume" finds evidence from BOTH documents. Costs one extra (small) LLM call.
MULTI_QUERY = True
MAX_SEARCH_QUERIES = 3   # extra queries the LLM may write (your original question is always searched too)

# NEIGHBOR EXPANSION: for every retrieved chunk, also include the chunk(s) right
# before and after it in the same document. Similarity search often finds a
# section's HEADING ("The 05 Core Problem Statements") but not the LIST under it,
# because the list's wording is very different from the question. Pulling in the
# neighbours keeps headings and their content together.
NEIGHBOR_CHUNKS = 1       # how many chunks on each side to add (0 = off)
MAX_CONTEXT_CHUNKS = 20   # hard cap on chunks sent to the LLM (~16k characters)

# -----------------------------------------------------------------------------
# Provider choices (read from .env, with free/local defaults)
# -----------------------------------------------------------------------------
# .lower() makes "Ollama" and "ollama" both work.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "huggingface").lower()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
HF_EMBEDDING_MODEL = os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
