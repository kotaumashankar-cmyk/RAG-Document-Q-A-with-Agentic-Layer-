# 📄 PDF RAG Q&A with an Agentic Layer

Upload a PDF, ask a question in plain English, and get a direct answer with its source — no scrolling, no guessing. Built as a hands-on project covering **Retrieval-Augmented Generation (RAG)** and **agentic AI systems**, on top of an ordinary document Q&A tool.

## What it does

- **Document Q&A (RAG):** Upload a PDF, and it's chunked, embedded, and indexed with FAISS. Ask a question and the system retrieves the most relevant passages and answers using only that context — with the source page cited alongside the answer.
- **Agentic layer:** An AI agent sits on top of the RAG pipeline and can handle follow-up tasks on its own — like running a web search for information not in the document, or doing a calculation — without the user switching tools. The agent decides which tool(s) to use per question.
- **Two ways to use it:** a Streamlit app for non-technical users, and a FastAPI HTTP API so the same system can plug into any existing workflow.

## Tech stack

LangChain · FAISS · OpenAI (GPT + embeddings) · Streamlit · FastAPI · DuckDuckGo Search

## Architecture

```
                    ┌─────────────────┐
   PDF upload  ───▶ │   ingestion.py   │  load → chunk → embed → FAISS index
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
   Question    ───▶ │      rag.py      │  retrieve top-k chunks → LLM → answer + sources
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
   Agent mode  ───▶ │     agent.py     │  tool-calling agent: pdf_qa | web_search | calculator
                    └──────────────────┘
                             ▲
                 ┌───────────┴────────────┐
          streamlit_app.py           app/api.py
          (Streamlit UI)             (FastAPI: /upload, /ask)
```

## Project structure

```
pdf-rag-agent/
├── app/
│   ├── config.py       # env-driven settings
│   ├── ingestion.py     # PDF load, chunk, embed, FAISS index (build/load)
│   ├── rag.py            # retrieval + answer with cited sources
│   ├── tools.py           # agent tools: pdf_qa, web_search, calculator
│   ├── agent.py            # tool-calling agent executor
│   └── api.py                # FastAPI app (/upload, /ask, /health)
├── streamlit_app.py    # Streamlit front-end
├── tests/
│   └── test_ingestion.py
├── requirements.txt
├── .env.example
└── LICENSE
```

## Setup

1. **Clone and install dependencies**

   ```bash
   git clone <this-repo-url>
   cd pdf-rag-agent
   python -m venv .venv && source .venv/bin/activate   # optional but recommended
   pip install -r requirements.txt
   ```

2. **Add your OpenAI API key**

   ```bash
   cp .env.example .env
   # then edit .env and set OPENAI_API_KEY=sk-...
   ```

## Running it

### Streamlit app (for non-technical users)

```bash
streamlit run streamlit_app.py
```

Open the URL Streamlit prints, upload a PDF from the sidebar, and start asking questions. Toggle **Agent mode** to let the assistant also reach for a web search or a calculator.

### FastAPI endpoint (to plug into any workflow)

```bash
uvicorn app.api:app --reload
```

Interactive docs at `http://localhost:8000/docs`. Example usage:

```bash
# 1. Upload a PDF, get back a doc_id
curl -X POST http://localhost:8000/upload -F "file=@sample_data/example.pdf"
# → {"doc_id": "a1b2c3d4e5f6a7b8", "filename": "example.pdf"}

# 2. Ask a question about it
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"doc_id": "a1b2c3d4e5f6a7b8", "question": "What is this document about?"}'

# 3. Ask with the agent layer enabled (can use web search / calculator too)
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"doc_id": "a1b2c3d4e5f6a7b8", "question": "How does the figure on page 2 compare to today'\''s market rate?", "use_agent": true}'
```

## Running tests

```bash
pytest
```

(The included tests cover the document-hashing logic and don't require an API key. Exercising the full RAG/agent pipeline needs a real `OPENAI_API_KEY`.)

## How it works, in more detail

1. **Ingestion** (`app/ingestion.py`): `PyPDFLoader` extracts text per page, `RecursiveCharacterTextSplitter` breaks it into overlapping chunks, `OpenAIEmbeddings` embeds them, and `FAISS` stores the vectors. Each PDF's content is hashed into a `doc_id`, so re-uploading the same file reuses its index instead of rebuilding it.
2. **Retrieval + answer** (`app/rag.py`): the question is embedded and matched against the FAISS index for the top-k most relevant chunks, which are passed to the LLM with a prompt that restricts it to answering from that context — and returns the page numbers the answer came from.
3. **Agent** (`app/agent.py`, `app/tools.py`): a LangChain tool-calling agent wraps the RAG pipeline as a `pdf_qa` tool alongside a `web_search` tool (DuckDuckGo, no API key needed) and a `calculator` tool, and decides per question which to use — so a follow-up that goes beyond the document is still handled in the same conversation.

## Notes

- FAISS indexes are persisted under `storage/` (gitignored) so they survive restarts within an environment; this is a single-process reference implementation, not a production vector database setup.
- The calculator tool evaluates only basic arithmetic characters in a restricted namespace — it's intentionally not a general code executor.
- Swap `CHAT_MODEL` / `EMBEDDING_MODEL` in `.env` to use different OpenAI models.

## License

MIT — see [LICENSE](LICENSE).
