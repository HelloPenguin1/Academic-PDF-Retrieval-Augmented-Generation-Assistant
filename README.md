# ResearchPro — Academic PDF RAG

ResearchPro is a local, conversational retrieval-augmented generation (RAG) application for a library of academic PDFs. Upload one or more papers, then ask questions across the loaded collection through a Streamlit interface backed by a FastAPI service.

The service keeps documents, indexes, and conversation history in memory. It is designed for a local, single-process workflow rather than persistent or multi-user deployment.

## What it does

- Accepts PDF uploads and extracts their content with Docling.
- Chunks documents with Docling's `HybridChunker`, retaining the source file, headings, and document-item metadata.
- Maintains a shared in-memory library of PDFs; uploading the same filename replaces its prior version.
- Retrieves with dense FAISS similarity search and BM25 keyword search, combined with weighted hybrid retrieval.
- Reranks retrieved chunks using a local cross-encoder before generating a response.
- Reformulates follow-up questions using per-session chat history.
- Provides source-labelled context to the answer model so responses can cite loaded filenames.

## Architecture

```text
Streamlit UI (frontend/streamlit_app.py)
              |
              | HTTP, default http://127.0.0.1:8000
              v
FastAPI (backend/app/main.py)
  |-- PDF ingestion
  |     Docling DocumentConverter -> HybridChunker -> DocumentIndex
  |
  |-- In-memory document index
  |     FAISS dense index + BM25 lexical index
  |
  `-- Question answering
        history-aware query reformulation
        -> hybrid retrieval (BM25 0.4 + FAISS 0.6)
        -> cross-encoder reranking (top 10)
        -> Groq-hosted answer model
```

## Tech stack and configured models

| Purpose | Implementation |
|---|---|
| API | FastAPI |
| UI | Streamlit |
| PDF parsing and chunking | Docling `DocumentConverter` and `HybridChunker` |
| Dense retrieval | FAISS with `BAAI/bge-small-en-v1.5` embeddings |
| Lexical retrieval | BM25 (`rank-bm25`) |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Query reformulation | `openai/gpt-oss-20b` through Groq |
| Answer generation | `openai/gpt-oss-120b` through Groq |

The Hugging Face tokenizer used for chunking is `sentence-transformers/all-MiniLM-L6-v2`. Model downloads may occur the first time the application runs.

## Project layout

```text
ResearchPro/
├── README.md
├── tests/                              # Sample PDFs and exploratory notebook
└── ResearchPro_AdvancedRAG/
    ├── requirements.txt
    ├── config/config.py                # LLMs, embeddings, tokenizer, reranker config
    ├── frontend/streamlit_app.py       # Browser UI
    └── backend/
        ├── app/main.py                 # FastAPI endpoints and application wiring
        ├── app/services/
        │   ├── processor_service.py    # Docling extraction and HybridChunker
        │   ├── index_service.py        # In-memory FAISS/BM25 document library
        │   ├── retriever_service.py    # Hybrid retriever construction
        │   ├── reranker.py             # Cross-encoder compression retriever
        │   └── rag_service.py          # Conversational RAG chain and prompts
        └── utils/session_manager.py    # In-memory LangChain chat histories
```

## Setup

Prerequisites: Python 3.10+ and a Groq API key with access to the configured models.

```powershell
git clone <repository-url>
cd ResearchPro
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r .\ResearchPro_AdvancedRAG\requirements.txt
```

Create a `.env` file inside `ResearchPro_AdvancedRAG`:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

`config/config.py` loads environment variables when the backend starts, so launch commands below from `ResearchPro_AdvancedRAG`.

## Run the application

Open two terminals, activate the same virtual environment in each, and run the backend first:

```powershell
cd ResearchPro_AdvancedRAG
uvicorn backend.app.main:app --reload
```

Then start the UI:

```powershell
cd ResearchPro_AdvancedRAG
streamlit run frontend/streamlit_app.py
```

The API is available at `http://127.0.0.1:8000`; Streamlit prints its local URL when it starts. Upload PDFs from the sidebar, select **Process Document**, and ask questions in the chat.

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Service metadata and endpoint summary |
| `POST` | `/upload_file` | Add a PDF with multipart field `file`; same-name uploads replace the existing document |
| `GET` | `/documents` | Return loaded source filenames and their chunk counts |
| `DELETE` | `/documents/{source_name}` | Remove one loaded PDF |
| `POST` | `/query` | Ask a question with JSON fields `query` and optional `session_id` |
| `DELETE` | `/delete` | Remove every document and clear all chat histories |

Example query:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/query `
  -ContentType 'application/json' `
  -Body '{"query":"What methodology does the paper use?","session_id":"demo"}'
```

## Retrieval behavior

The active retriever configuration is `vector_bm25_rerank`:

1. FAISS and BM25 each retrieve up to 25 candidates.
2. `EnsembleRetriever` merges lexical and dense results with weights 0.4 and 0.6, respectively.
3. The cross-encoder reranks the resulting candidates and supplies the top 10 chunks to the RAG chain.
4. The answer prompt instructs the model to stay grounded in those chunks and label factual claims with the source filename.

## Important limitations

- All uploaded documents, vector indexes, and chat histories live only in process memory. Restarting the API removes them.
- The loaded library is shared by all Streamlit sessions connected to the running backend.
- The UI currently processes one upload at a time, but the API supports a multi-document collection.
- The **New Chat** UI control clears only messages shown in the browser; it does not create a new backend session ID or clear the stored conversation history. Use a fresh browser session or restart/reset the API when isolation is needed.
- The configured answer and reformulation models require a valid Groq API key and network access. Parsing, embeddings, BM25, FAISS, and reranking run locally after required model assets are available.

## Evaluation material

`ResearchPro_AdvancedRAG/backend/app/evaluation/` contains exploratory evaluation scripts, sample papers, and recorded RAG result files. These assets are not wired into the application startup or a repeatable automated test command.
