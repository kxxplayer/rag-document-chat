# RAG Document Chat

A production-style **Retrieval-Augmented Generation (RAG)** system that lets users upload documents and have natural language conversations with their content — complete with source citations.

> **Learning project** — every file is heavily commented to explain the *why* behind each architectural decision.

---

## What It Does

1. **Upload** a PDF, DOCX, or TXT document
2. The system extracts text, splits it into chunks, and generates embeddings
3. **Ask questions** in natural language
4. Get precise, grounded answers with **source citations** (page numbers)
5. Click a citation → PDF scrolls to that exact location

---

## How RAG Works

```
INGESTION (once per document)
  PDF → Extract Text → Chunk (~500 tokens, 50 overlap) → Embed (OpenAI) → Store (ChromaDB)

RETRIEVAL (every question)
  Question → Embed → Cosine Similarity Search → Top 5 Chunks

GENERATION (the LLM call)
  System Prompt + Top 5 Chunks + Question → GPT-4o-mini → Streaming Answer + Sources
```

---

## Tech Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| Backend | FastAPI (Python) | Async, fast, auto API docs |
| PDF Extraction | PyMuPDF | Fastest, preserves page numbers |
| Chunking | LangChain RecursiveTextSplitter | Respects sentence/paragraph boundaries |
| Embeddings | OpenAI text-embedding-3-small | Cost-effective, high quality |
| Vector DB | ChromaDB (dev) → Pinecone (prod) | Free local dev, managed production |
| LLM | GPT-4o-mini | Best cost/quality for RAG |
| Frontend | React + Tailwind (coming) | Clean UI, fast to build |

---

## Project Structure

```
backend/
├── main.py              # FastAPI app entry point
├── requirements.txt
├── .env.example         # Copy to .env and fill in your keys
├── routers/
│   ├── upload.py        # POST /api/upload, GET /api/status/{id}
│   └── query.py         # POST /api/query, POST /api/query/stream
├── services/
│   ├── extractor.py     # Document → text with page numbers
│   ├── chunker.py       # Text → chunks (RecursiveTextSplitter)
│   ├── embedder.py      # Chunks → embeddings → ChromaDB
│   └── retriever.py     # Question → context → GPT-4o-mini
└── models/
    └── database.py      # ChromaDB singleton client
```

---

## Getting Started

### 1. Clone and set up backend

```bash
git clone https://github.com/YOUR_USERNAME/rag-document-chat.git
cd rag-document-chat/backend

pip install -r requirements.txt

# Copy env template and add your OpenAI key
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=sk-...
```

### 2. Run the backend

```bash
python -m uvicorn main:app --reload --port 8000
```

### 3. Open API docs

Visit **http://localhost:8000/docs** — Swagger UI lets you test every endpoint interactively.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/upload` | Upload a document (PDF/DOCX/TXT) |
| `GET` | `/api/status/{doc_id}` | Check processing status |
| `GET` | `/api/documents` | List all uploaded documents |
| `POST` | `/api/query` | Ask a question (full response) |
| `POST` | `/api/query/stream` | Ask a question (streaming SSE) |
| `GET` | `/health` | Health check |

---

## Build Phases

- [x] **Module 1** — RAG fundamentals & concept documentation
- [x] **Module 2** — FastAPI backend with full RAG pipeline
- [ ] **Module 3** — React frontend (PDF viewer + chat)
- [ ] **Module 4** — Auth, document library, conversation memory
- [ ] **Module 5** — Multi-document mode + deployment

---

## Key Learning Points

- **Why chunk?** Token limits + retrieval precision (500 tokens ≈ 2-3 paragraphs)
- **Why cosine similarity?** Measures semantic meaning, not keyword matches
- **Why streaming?** Users see words appear instantly instead of waiting 5 seconds
- **Why same embedding model for docs and queries?** Different models = incompatible vector spaces
- **Why ChromaDB over Pinecone?** Free local dev; migrate to Pinecone at scale
