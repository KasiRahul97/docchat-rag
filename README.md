# 📄 Chat With Your Documents — a RAG app built with LangChain

Upload PDFs or text files, ask questions in plain English, and get answers generated **only from those documents**, with the exact source passages shown under every answer.

The technique is called **Retrieval-Augmented Generation (RAG)**: before the AI answers, it *retrieves* the relevant passages from your documents, and the answer is *generated* from them.

---

## Project summary (the elevator pitch)

> I built an end-to-end RAG system in Python with LangChain. Documents are loaded, split into overlapping chunks, embedded into vectors with a local sentence-transformers model, and stored in a Chroma vector database. When a user asks a question, a retriever finds the 4 most semantically similar chunks, and an LLM answers using only those chunks, citing its sources. It runs 100% free and locally (Hugging Face embeddings + Llama via Ollama), and you can switch to Gemini, Claude or OpenAI by changing one line in a `.env` file. The UI is a Streamlit chat app that shows the retrieved passages, so every answer can be checked.

---

## Architecture

```
 ┌───────────────────────── INGESTION  (src/ingest.py — run once per document) ─────────────────────────┐
 │                                                                                                       │
 │  PDF / TXT / MD ──► [A] LOAD ─────────► [1] CHUNK ─────────────► [2] EMBED ───────────► [B] STORE     │
 │   files            Document loaders     RecursiveCharacter-      HuggingFace            Chroma         │
 │                    (load_pdf,           TextSplitter             Embeddings             vector DB      │
 │                     load_text)          800 chars, 150 overlap   text ─► 384 numbers    (chroma_db/)   │
 │                                                                                             │         │
 └─────────────────────────────────────────────────────────────────────────────────────────────┼─────────┘
                                                                                               │
 ┌───────────────────────── QUERYING  (src/rag.py — every question) ────────────────────────────┼─────────┐
 │                                                                                               ▼         │
 │  "How much leave     ──► embed the question ──► [3] RETRIEVE: find the 4 closest chunk vectors          │
 │   do I get?"             (same model!)              (Retriever = similarity search in Chroma)           │
 │                                                              │                                          │
 │                                                              ▼                                          │
 │                          PROMPT TEMPLATE:  rules ("answer ONLY from the context, else say               │
 │                                            I don't know") + the 4 chunks + the question                 │
 │                                                              │                                          │
 │                                                              ▼                                          │
 │                          [4] GENERATE:  LLM (Ollama/Gemini/Claude/GPT) ─► answer with citations [1][2]  │
 │                                                              │                                          │
 └──────────────────────────────────────────────────────────────┼──────────────────────────────────────────┘
                                                                ▼
                          Streamlit UI (app.py): shows the answer + the source chunks it used
```

### The 4 core ideas, in one line each

| # | Idea | What it means | Where in the code |
|---|------|---------------|-------------------|
| 1 | **Chunking** | Split documents into small, overlapping pieces so each piece covers one idea. | `split_documents()` in `src/ingest.py` |
| 2 | **Embeddings** | Turn each chunk into a vector — a list of numbers that captures its meaning. | `get_embeddings()` in `src/components.py` |
| 3 | **Retrieval** | Embed the question, then find the chunks whose vectors are closest to it. | `get_retriever()` in `src/rag.py` |
| 4 | **Generation** | Give the LLM the question plus those chunks; it answers only from them. | `build_generation_chain()` / `ask()` in `src/rag.py` |

---

## Folder structure

```
RAG AI Chatbot/
├── app.py                  # Streamlit chat UI (upload, ask, see sources)
├── src/
│   ├── __init__.py         # makes src/ a Python package
│   ├── config.py           # all settings in one place (chunk size, paths, providers)
│   ├── components.py       # builds the embedding model, Chroma vector store and LLM
│   ├── ingest.py           # LOAD -> CHUNK -> EMBED -> STORE
│   └── rag.py              # RETRIEVE -> GENERATE, prints answer + source chunks
├── data/
│   ├── sample_employee_handbook.txt   # a sample document to test with
│   └── uploads/            # (created automatically) files uploaded in the app
├── chroma_db/              # (created automatically) the vector database on disk
├── requirements.txt        # pinned package versions
├── .env.example            # settings/secrets template -> copy to .env
├── .gitignore              # keeps .env, .venv, chroma_db out of git
├── README.md               # this file
└── INTERVIEW_SCRIPT.md     # walkthrough, interview Q&A, definitions
```

### Versions used

| Package | Version | Role |
|---|---|---|
| Python | 3.10+ (tested on 3.12, python.org build) | |
| langchain-core | 1.9.2 | Documents, prompts, retrievers, `\|` chains (LCEL) |
| langchain-text-splitters | 1.1.3 | Chunking |
| langchain-huggingface | 1.2.2 | Free local embeddings |
| langchain-chroma | 1.1.0 | Chroma integration |
| langchain-ollama / -google-genai / -anthropic / -openai | 1.1.0 / 4.5.4 / 1.7.5 / 1.6.7 | LLM providers |
| chromadb | 1.5.9 | Vector database |
| sentence-transformers | 6.1.0 | Runs the embedding model |
| streamlit | 1.65.0 | Web UI |

> Notes on current LangChain:
> - Since LangChain 1.0, the old all-in-one helpers like `RetrievalQA` live in a legacy package (`langchain-classic`). This project uses the current approach: a retriever plus a chain built with the `|` operator.
> - The `langchain-community` package (home of the old `PyPDFLoader`/`TextLoader`) was **sunset in 2026**. LangChain now recommends dedicated integration packages or writing simple loaders yourself, so this project has two small loaders (`load_pdf`, `load_text` in `src/ingest.py`) that return standard LangChain `Document` objects.

---

## Windows setup (step by step)

Run these in **PowerShell** (Start menu → type "PowerShell"). Each block is one command.

### 1. Go to the project folder

```bash
cd "D:\RAG AI Chatbot"
```

### 2. Create a virtual environment

A **virtual environment** is a private folder of Python packages just for this project, so it can't clash with other projects.

> ⚠️ **Use the standard python.org Python, not Anaconda's.** Anaconda ships an old copy of the Windows C++ runtime (`msvcp140.dll`, 2020) that silently crashes current PyTorch and Chroma builds (`WinError 1114` on `c10.dll`, or a crash with no error message when saving to Chroma). If you don't have python.org Python, install 3.12 from https://www.python.org/downloads/ (tick "Add python.exe to PATH").

The `py` launcher lets you pick the exact Python version:

```bash
py -3.12 -m venv .venv
```

### 3. Activate it

```bash
.\.venv\Scripts\Activate.ps1
```

Your prompt now starts with `(.venv)`. If PowerShell says *"running scripts is disabled on this system"*, run this once, then try again:

```bash
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

(Or use Command Prompt instead and run `.venv\Scripts\activate.bat`.)

### 4. Install the packages

This takes a few minutes the first time (it downloads PyTorch for the embedding model).

```bash
pip install -r requirements.txt
```

### 5. Create your `.env` file

```bash
Copy-Item .env.example .env
```

Open `.env` in Notepad or VS Code. **The defaults are already free and local**, so you only need to edit it if you want to use an API (see the next section).

### 6. Choose an LLM

**Option A — free and local (default): Ollama**

1. Download and install Ollama from https://ollama.com/download (Windows installer). It runs in the background afterwards.
2. Download a model (about 2 GB; one time only):

```bash
ollama pull llama3.2
```

That's it — `LLM_PROVIDER=ollama` in `.env` is already set. A laptop with 8 GB RAM can run `llama3.2`; answers take a few seconds.

**Option B — Google Gemini (free tier, API key) — easiest way to get real answers**

1. Go to https://aistudio.google.com/apikey, sign in with a Google account, and click **Create API key**. Copy it.
2. In `.env`, set:
   ```
   LLM_PROVIDER=gemini
   GOOGLE_API_KEY=...your key...
   ```

The default model is `gemini-3.5-flash-lite` (fast and cheap, Google's recommended starting model). Change `GEMINI_MODEL` in `.env` to use another one. Free-tier usage has rate limits, which are plenty for this project.

**Option C — Claude (Anthropic API key)**

1. Sign up at https://console.anthropic.com, add billing credit, and go to **API Keys → Create Key**. Copy the key (it starts with `sk-ant-`). You only see it once.
2. In `.env`, set:
   ```
   LLM_PROVIDER=anthropic
   ANTHROPIC_API_KEY=sk-ant-...your key...
   ```

**Option D — OpenAI (OpenAI API key)**

1. Create a key at https://platform.openai.com/api-keys (needs billing set up).
2. In `.env`, set:
   ```
   LLM_PROVIDER=openai
   OPENAI_API_KEY=sk-...your key...
   ```

**Keeping your key safe:** the key lives only in `.env`. The code reads it with `load_dotenv()` and never prints it. `.env` is listed in `.gitignore` so it's never committed to GitHub. Never paste the key into code, screenshots, or chat. If it leaks, delete it in the provider's console and create a new one.

### 7. (Optional) Switch to API embeddings

The free local embedding model is good. To use OpenAI's instead, set `EMBEDDING_PROVIDER=openai` (needs `OPENAI_API_KEY`). **Then delete the old vectors and re-ingest**, because vectors from different models aren't comparable:

```bash
python -m src.ingest --reset
```

---

## Running the project

### Build the vector database (ingestion)

Put your PDFs / .txt / .md files in `data/` (a sample handbook is already there), then:

```bash
python -m src.ingest
```

You'll see each step printed: files loaded, number of chunks, an example chunk, and the database count. The first run downloads the embedding model (~90 MB).

### Ask questions from the terminal

```bash
python -m src.rag "How many days of annual leave do full-time employees get?"
```

It prints the answer **and the retrieved chunks**. Run `python -m src.rag` with no question for interactive mode.

Try a question the handbook doesn't answer, e.g. *"What is the CEO's name?"* — it should reply *"I don't know based on the provided documents."* That's the anti-hallucination rule working.

### Run the chat app

```bash
streamlit run app.py
```

Your browser opens at http://localhost:8501. Upload files in the sidebar → **Add to knowledge base** → ask away. Expand **📚 Sources** under any answer to see the passages it used. Stop the app with `Ctrl + C` in the terminal.

### Evaluate it (measure quality with numbers)

`eval/eval_set.json` holds 24 hand-written test questions about the three documents (18 single-fact, 2 cross-document, 4 the documents can't answer). Each has the expected answer keywords and the evidence phrase the retrieved chunks must contain.

```bash
python -m src.evaluate
```

It reports **retrieval hit rate** (did search find the evidence?), **answer accuracy** (is the final answer right?) and **refusal accuracy** (does it say "I don't know" when it should?). Re-run it after any change (chunk size, model, prompt) to see whether it helped. Current result: 100% on all three (24/24).

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Connection refused` / `Failed to connect to Ollama` | Ollama isn't running. Open the Ollama app from the Start menu, or run `ollama serve`. |
| `model "llama3.2" not found` | Run `ollama pull llama3.2`. |
| `authentication_error` / `401` | Your API key in `.env` is wrong or missing. Restart the app after editing `.env`. |
| Error about embedding **dimension** mismatch | You changed the embedding model. Run `python -m src.ingest --reset`. |
| A PDF gives 0 chunks | It's a scanned image with no text layer — it needs OCR first. |
| `WinError 1114 ... c10.dll`, or Python exits silently while embedding/storing | The venv was built from Anaconda Python. Delete `.venv` and recreate it with `py -3.12 -m venv .venv` (see setup step 2). |
| `ModuleNotFoundError: No module named 'langchain_core'` (traceback mentions `anaconda3`) | You ran Anaconda's Streamlit, not the project's. Activate `.venv` first, or just double-click `run_app.bat`. |
| `ModuleNotFoundError: No module named 'src'` | Run commands from the project root folder, using `python -m src.ingest` (not `python src/ingest.py`). |

---

## Ideas for improving it (good to mention in interviews)

- **Hybrid search**: combine vector search with keyword search (BM25) so exact terms like product codes are found too.
- **Re-ranking**: retrieve ~20 chunks, then use a cross-encoder model to re-score them and keep the best 4.
- **Better chunking**: split by document structure (headings, sections) instead of character count.
- **Metadata filters**: let users restrict search to one file or date range.
- **Conversation memory**: rewrite follow-up questions ("what about part-time staff?") into standalone questions before retrieving.
- **Evaluation**: a test set of question/answer pairs, scored for retrieval hit rate and answer faithfulness (e.g. with the RAGAS library).
