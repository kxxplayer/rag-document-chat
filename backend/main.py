"""
main.py — FastAPI Application Entry Point

PURPOSE: The main file that creates the FastAPI app and wires everything together.

WHY FASTAPI?
  - Async by default (handles concurrent requests efficiently)
  - Auto-generates interactive API docs at /docs (Swagger UI)
  - Type hints + Pydantic = automatic request validation
  - Fast: One of the fastest Python web frameworks (benchmarks show
    it's comparable to Node.js and Go for I/O-bound tasks)

ALTERNATIVES CONSIDERED:
  - Flask: Simpler but synchronous, no built-in validation
  - Django: Full-stack framework, overkill for an API
  - FastAPI wins for ML/AI backends

CORS (Cross-Origin Resource Sharing):
  Our React frontend runs on localhost:5173
  Our FastAPI backend runs on localhost:8000
  These are DIFFERENT origins → browser blocks requests by default
  CORSMiddleware tells the browser "it's okay, I trust this origin"
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import upload, query
import os

# Create the FastAPI application
app = FastAPI(
    title="RAG Document Chat API",
    description="""
    A Retrieval-Augmented Generation (RAG) system for chatting with documents.
    
    ## How it works:
    1. **Upload** a PDF, DOCX, or TXT document
    2. The system **extracts**, **chunks**, and **embeds** the content
    3. **Ask questions** — the system retrieves relevant chunks and generates grounded answers
    4. Every answer includes **source citations** (page numbers)
    """,
    version="1.0.0",
    docs_url="/docs",      # Swagger UI at http://localhost:8000/docs
    redoc_url="/redoc"     # ReDoc UI at http://localhost:8000/redoc
)

# CORS Configuration
# In production: replace "*" with your actual frontend domain
# e.g., "https://your-app.vercel.app"
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],   # GET, POST, PUT, DELETE, etc.
    allow_headers=["*"],   # Authorization, Content-Type, etc.
)

# Register routers
# Each router handles a group of related endpoints
app.include_router(upload.router)  # /api/upload, /api/status, /api/documents
app.include_router(query.router)   # /api/query, /api/query/stream


@app.get("/")
async def root():
    """Health check endpoint. Useful for deployment monitoring."""
    return {
        "message": "RAG Document Chat API is running!",
        "docs": "/docs",
        "version": "1.0.0"
    }


@app.get("/health")
async def health_check():
    """
    Detailed health check for production monitoring.
    Load balancers and deployment platforms ping this to verify the app is alive.
    """
    return {
        "status": "healthy",
        "upload_dir_exists": os.path.exists(os.getenv("UPLOAD_DIR", "./uploads")),
        "chroma_db_path": os.getenv("CHROMA_DB_PATH", "./chroma_db")
    }


# Entry point for running directly with Python
# In production: use uvicorn directly (see README)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",  # Listen on all interfaces (not just localhost)
        port=8000,
        reload=True      # Auto-restart on code changes (development only!)
    )
