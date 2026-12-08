# 🎤 Interview Script — "Chat With Your Documents" (RAG with LangChain)

---

## Part 1 — The 60-second spoken walkthrough

Read it aloud a few times until it sounds like you, not like a script.

> "RAG — Retrieval-Augmented Generation — is like an open-book exam for an AI. Instead of letting the model answer from memory, which is where it makes things up, I give it the book and tell it to answer only from that.
>
> My project lets someone upload PDFs or text files and ask questions about them. It has two halves.
>
> First, **ingestion**. I use LangChain document loaders to read the files, then a text splitter cuts them into chunks of about 800 characters, with 150 characters of overlap so no sentence gets cut in half at a boundary. Each chunk goes through an embedding model — a free sentence-transformers model running locally — which turns it into a vector of 384 numbers that represents its meaning. Those vectors are stored in Chroma, a vector database.
>
> Second, **querying**. When a user asks a question, I embed the question with the same model, and the retriever finds the four chunks whose vectors are closest — so it matches on meaning, not keywords. Those chunks go into a prompt with strict instructions: answer only from this context, cite your sources, and if the answer isn't there, say 'I don't know.' The LLM writes the answer, and the Streamlit UI shows it along with the exact source passages, so the user can verify it.
>
> It runs fully free and local with Llama through Ollama, and because LangChain gives every model the same interface, switching to Gemini, Claude or GPT is a one-line change in a config file."

**Tip:** if they want to go deeper, offer to explain any step: *"Happy to go deeper on any part — chunking choices, how the similarity search works, or how I'd evaluate it."*

---

## Part 2 — The 10 most likely interview questions

### 1. What is RAG, and why would you use it?

**Answer:** RAG stands for Retrieval-Augmented Generation. Before the language model answers, the system *retrieves* relevant passages from a knowledge source and puts them in the prompt, so the answer is *generated* from that evidence.

You use it because an LLM on its own has three problems: it only knows what was in its training data (nothing about your company's private documents), its knowledge has a cut-off date, and it can confidently make things up. RAG fixes all three without retraining the model: you update the knowledge just by adding documents, the answers are grounded in real text, and you can show sources so people can check them. It's also much cheaper and faster to build than fine-tuning.

### 2. What are embeddings?

**Answer:** An embedding is a list of numbers — a vector — that represents the meaning of a piece of text. An embedding model is trained so that texts with similar meanings get vectors that are close together. In my project, "annual leave" and "vacation days" land near each other even though they share no words.

That's what makes semantic search possible: I embed the chunks and the question with the *same* model, then find chunks whose vectors are closest to the question's — usually measured with cosine similarity, the angle between the vectors. I used `all-MiniLM-L6-v2`, which produces 384-dimension vectors and runs free on a CPU.

### 3. Why do you need to chunk documents?

**Answer:** Three reasons. **Precision:** one vector for a whole 50-page document is a blurry average of everything in it; a vector per paragraph captures one specific idea, so retrieval can find the exact passage. **Limits:** embedding models only read a limited amount of text — mine about 256 tokens, which is why I chose 800-character chunks — and LLMs have a limited context window. **Cost and quality:** sending the LLM four relevant paragraphs is cheaper and gives better answers than sending pages of mostly irrelevant text.

Chunk size is a trade-off: too small and a chunk loses its context; too big and it mixes several topics and dilutes the match.

### 4. What is a vector database?

**Answer:** A database designed to store vectors and quickly answer "which stored vectors are closest to this one?" A normal SQL database matches exact values, like `WHERE name = 'Bob'`. A vector database matches by similarity, which with embeddings means by *meaning*.

To stay fast with millions of vectors, they use approximate nearest-neighbour indexes such as HNSW instead of comparing against every vector. They also store the original text and metadata next to each vector, so results come back as readable passages with their source. I used Chroma because it runs locally inside Python and saves to a folder — no server or account. In production you might use pgvector, Pinecone, Weaviate or Qdrant.

### 5. How does your system avoid hallucinating?

**Answer:** Several layers:
1. **Grounding:** the model receives only the retrieved passages as context.
2. **Prompt rules:** the system prompt says to use only facts from the context, and if the answer isn't there, to reply exactly "I don't know based on the provided documents."
3. **Temperature 0:** the model picks its most likely words, which keeps it close to the source text.
4. **Citations and transparency:** it cites sources like [1], [2], and the UI shows the retrieved chunks, so a user can verify every answer.
5. **No context, no LLM call:** if retrieval returns nothing, the code doesn't call the LLM at all.

To be honest about it, RAG *reduces* hallucination but doesn't eliminate it — the model can still misread a passage, or retrieval can miss the right chunk. That's why evaluation (question 9) and showing sources matter.

### 6. What is chunk overlap, and why use it?

**Answer:** Overlap means consecutive chunks share some text — in my case the last ~150 characters of one chunk are repeated at the start of the next. Without it, an important sentence that happens to fall on a boundary gets cut in two, and neither half makes sense on its own, so neither gets retrieved. With overlap, that sentence appears whole in at least one chunk. It also keeps a bit of surrounding context with each chunk. The cost is a little duplicate storage, so a typical overlap is 10–20% of chunk size.

### 7. What does LangChain actually do for you?

**Answer:** LangChain is a framework that gives standard, swappable building blocks for LLM applications, so I don't have to write the glue myself:
- **Document loaders** read PDFs, text, web pages, etc. into a common `Document` format (text + metadata).
- **Text splitters** do the chunking, keeping the metadata like file name and page number.
- **Embedding and vector store integrations** — one line to embed and store chunks in Chroma.
- **Retrievers** — a standard `invoke(question)` interface that returns relevant documents.
- **Prompt templates and chains** — I connect prompt, model and output parser with the `|` operator.

The biggest benefit is **interchangeability**: every chat model has the same interface, so switching from local Llama to Gemini, Claude or GPT is a one-line config change, and the same goes for embedding models or vector databases. The trade-off is an extra dependency and abstraction layer — for a very simple app you could call the APIs directly — but for a RAG pipeline it saves a lot of code and makes experimenting easy.

### 8. How would you improve retrieval quality?

**Answer:** First I'd measure it (question 9), then try, roughly in order of effort:
1. **Tune chunk size, overlap and k**, and split on document structure like headings instead of character counts.
2. **Hybrid search:** combine vector search with keyword search (BM25), so exact terms — product codes, names, acronyms — are matched too.
3. **Re-ranking:** retrieve ~20 candidates, then re-score them with a cross-encoder model and keep the top 4. It's slower, but much more accurate.
4. **Better embedding model**, possibly one tuned for my domain.
5. **Query transformation:** have the LLM rewrite vague or follow-up questions into clear standalone queries, or generate several versions of the query.
6. **Metadata filtering:** restrict search to a specific document, department or date range.
7. **MMR (maximal marginal relevance):** pick chunks that are relevant *and* different from each other, to avoid four near-duplicates.

### 9. How would you evaluate it?

**Answer:** I'd evaluate the two halves separately, because when an answer is wrong you need to know whether retrieval or generation failed.
- **Build a test set:** 30–100 realistic questions with the correct answer and which chunk/page contains it — including some questions the documents *can't* answer.
- **Retrieval metrics:** *hit rate* (is the right chunk in the top k?) and *MRR* (how high up is it ranked?).
- **Generation metrics:** *faithfulness* (is every claim supported by the retrieved context?), *answer relevance* (does it actually answer the question?), *correctness* against the reference answer, and whether it correctly says "I don't know" on unanswerable questions.
- **Tools:** libraries like RAGAS or DeepEval, or "LLM-as-a-judge" with a strong model scoring the answers, plus a human spot-check.
- **In production:** track user thumbs up/down, latency and cost, and re-run the test set every time I change chunking, the model or the prompt, so I can compare versions with numbers.

### 10. When would you use RAG versus fine-tuning?

**Answer:** They solve different problems. **RAG gives the model knowledge**; **fine-tuning changes its behaviour** — style, format, tone, or a specialised task.

Use RAG when the facts are private, change often, or need citations: adding a document updates the system instantly, and you can trace each answer to a source. Fine-tuning bakes knowledge into the weights, which is expensive, goes stale, and can't cite sources. Use fine-tuning when you need consistent output format or domain-specific language that prompting can't achieve. They can be combined — for example, a fine-tuned model that's better at following "answer only from context" instructions, used inside a RAG system.

### Bonus quick answers

- **How did you pick chunk size 800?** The embedding model reads at most ~256 tokens (~1,000 characters), so 800 keeps every chunk fully "seen", and it's about one or two paragraphs — one idea. I'd tune it with the evaluation set.
- **Why embed the question with the same model?** Each model creates its own "map" of meaning. Vectors from two different models are in different coordinate systems, so comparing them is meaningless.
- **What are the limitations?** Retrieval can miss the answer if it's spread across many chunks or phrased very differently; tables and scanned PDFs extract poorly; every question costs an LLM call; and there's no conversation memory yet for follow-up questions.
- **How is this kept secure?** API keys live in a `.env` file excluded from git; with the local option, documents never leave the machine.

---

## Part 3 — Plain-English definitions

### Core concepts

| Term | Plain-English definition |
|---|---|
| **RAG (Retrieval-Augmented Generation)** | A technique where the system first *looks up* relevant passages from your documents and then has an LLM *write* an answer from those passages. An open-book exam for AI. |
| **LLM (Large Language Model)** | An AI model trained on huge amounts of text to predict the next word; it can write, summarise and answer questions. Examples: Llama, Claude, GPT. |
| **Chunk** | A small piece of a document (here up to 800 characters, roughly a paragraph) — the unit that gets embedded, stored and retrieved. |
| **Chunk overlap** | Text shared between neighbouring chunks, so sentences on a boundary aren't cut in half and lost. |
| **Embedding** | A list of numbers (a vector) that represents the *meaning* of text. Similar meanings → nearby vectors. |
| **Embedding model** | The model that turns text into embeddings (here `all-MiniLM-L6-v2`, 384 numbers per text). |
| **Vector** | Just an ordered list of numbers, like coordinates on a map — but with hundreds of dimensions instead of two. |
| **Cosine similarity** | A measure of how closely two vectors point in the same direction: 1 = same meaning, 0 = unrelated. |
| **Vector database** | A database that stores vectors and quickly finds the ones closest to a given vector — search by meaning instead of exact match. (Chroma in this project.) |
| **Retrieval** | The step that finds the most relevant chunks for a question by comparing the question's vector with the stored chunk vectors. |
| **Top-k** | How many chunks retrieval returns (here k = 4). |
| **Hallucination** | When an LLM states something false or made-up with confidence — e.g. inventing a policy that isn't in your documents. |
| **Grounding** | Making the LLM base its answer on supplied evidence (the retrieved chunks) rather than its memory. |
| **Context window** | The maximum amount of text (measured in tokens) an LLM can read in one request — instructions, retrieved chunks, question and answer all have to fit. |
| **Token** | The unit LLMs read text in — roughly ¾ of a word. "Unbelievable" might be 3 tokens. Pricing and limits are counted in tokens. |
| **Prompt** | The full text sent to the LLM: instructions, context and the question. |
| **Temperature** | A setting for randomness in the LLM's word choice. 0 = most predictable (good for facts), higher = more creative. |

### The key LangChain pieces

| LangChain piece | Plain-English definition | In this project |
|---|---|---|
| **Document** | LangChain's standard container for text: `page_content` (the text) + `metadata` (info like file name and page). | Everything flowing through the pipeline is a `Document`. |
| **Document loader** | Reads a file or source and returns a list of Documents. | `load_pdf()` (one Document per page, using pypdf) and `load_text()` in `ingest.py`. (LangChain's old `PyPDFLoader` lived in `langchain-community`, which was sunset in 2026, so I wrote these small loaders myself.) |
| **Text splitter** | Cuts Documents into smaller, overlapping chunk Documents, keeping their metadata. | `RecursiveCharacterTextSplitter` (800 chars, 150 overlap) |
| **Embeddings** | A standard wrapper around an embedding model, with methods to embed documents and queries. | `HuggingFaceEmbeddings` (free) / `OpenAIEmbeddings` (API) |
| **Vector store** | A standard wrapper around a vector database: add documents, run similarity search. | `Chroma` |
| **Retriever** | An object that takes a question and returns relevant Documents — `retriever.invoke(question)`. Usually made from a vector store with `.as_retriever()`. | `get_retriever()` returns the top 4 chunks |
| **Chat model** | A standard wrapper around an LLM; all providers share the same `.invoke()` interface, so they're swappable. | `ChatOllama`, `ChatGoogleGenerativeAI` (Gemini), `ChatAnthropic`, `ChatOpenAI` |
| **Prompt template** | A reusable prompt with blanks (`{context}`, `{question}`) filled in at run time. | `RAG_PROMPT` in `rag.py` |
| **Output parser** | Converts the model's response object into a usable format. | `StrOutputParser()` → plain string |
| **Chain** | A sequence of steps where each output feeds the next input, connected with `\|` (this syntax is called LCEL, LangChain Expression Language). | `RAG_PROMPT \| llm \| StrOutputParser()` |

---

## Part 4 — Be ready to point at the code

Interviewers love "show me where that happens":

| Question | File and function |
|---|---|
| "Where do you chunk?" | `src/ingest.py` → `split_documents()` |
| "Where are embeddings created?" | `src/components.py` → `get_embeddings()`; they're computed inside `vectorstore.add_documents()` in `store_chunks()` |
| "Where's the vector database?" | `src/components.py` → `get_vectorstore()`; data saved in `chroma_db/` |
| "Where's retrieval?" | `src/rag.py` → `get_retriever()` and `retriever.invoke()` in `ask()` |
| "Where do you stop hallucinations?" | `src/rag.py` → `RAG_PROMPT`, and the empty-results check in `ask()` |
| "How do you switch models?" | `.env` → `LLM_PROVIDER`; handled in `src/components.py` → `get_llm()` |
