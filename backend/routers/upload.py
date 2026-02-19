"""
routers/upload.py

PURPOSE: Handle document uploads and trigger the RAG ingestion pipeline.

ENDPOINT: POST /upload
  - Accepts: multipart/form-data with a file
  - Returns: document_id, filename, status, chunk_count

PIPELINE TRIGGERED:
  Upload → Extract Text → Chunk → Embed → Store in ChromaDB

WHY ASYNC?
  FastAPI is built on asyncio. Using async def + await means
  the server can handle OTHER requests while waiting for:
  - File I/O (saving the upload)
  - OpenAI API calls (generating embeddings)
  
  Without async, one slow upload would block ALL other users.
  This is critical for production scalability.

WHY BACKGROUND TASKS?
  Embedding 500 chunks takes 5-10 seconds.
  We don't want the user to wait — we return immediately with
  a document_id and process in the background.
  User polls /status/{doc_id} to check progress.
"""

import os
import uuid
import aiofiles
from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pathlib import Path
from dotenv import load_dotenv

from services.extractor import extract_text
from services.chunker import chunk_pages, get_chunk_stats
from services.embedder import embed_and_store

load_dotenv()

router = APIRouter(prefix="/api", tags=["upload"])

UPLOAD_DIR = os.getenv("UPLOAD_DIR", "./uploads")
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "20"))
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

# Simple in-memory status tracker
# In production: use Redis or PostgreSQL
document_status: dict[str, dict] = {}


def process_document_pipeline(doc_id: str, file_path: str, filename: str):
    """
    The full RAG ingestion pipeline. Runs in the background.
    
    Steps:
    1. Extract text (with page numbers)
    2. Chunk the text
    3. Generate embeddings + store in ChromaDB
    
    Updates document_status at each step so the frontend
    can show a progress indicator.
    """
    try:
        # Step 1: Extract
        document_status[doc_id]["status"] = "extracting"
        document_status[doc_id]["step"] = "Extracting text from document..."
        pages = extract_text(file_path)
        
        if not pages:
            raise ValueError("No text could be extracted from the document")
        
        # Step 2: Chunk
        document_status[doc_id]["status"] = "chunking"
        document_status[doc_id]["step"] = "Splitting into chunks..."
        chunks = chunk_pages(pages)
        stats = get_chunk_stats(chunks)
        
        # Step 3: Embed + Store
        document_status[doc_id]["status"] = "embedding"
        document_status[doc_id]["step"] = f"Generating embeddings for {len(chunks)} chunks..."
        result = embed_and_store(doc_id, chunks)
        
        # Done!
        document_status[doc_id].update({
            "status": "ready",
            "step": "Ready to chat!",
            "chunk_count": result["chunks_stored"],
            "page_count": stats.get("pages_covered", 0),
            "collection_name": result["collection_name"]
        })
        
    except Exception as e:
        document_status[doc_id].update({
            "status": "error",
            "step": f"Error: {str(e)}"
        })


@router.post("/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """
    Upload a document and start the RAG ingestion pipeline.
    
    Returns immediately with a doc_id.
    Poll GET /api/status/{doc_id} to track progress.
    """
    # Validate file extension
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file_ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    
    # Validate file size
    # Read content to check size (UploadFile doesn't have size attribute)
    content = await file.read()
    file_size_mb = len(content) / (1024 * 1024)
    
    if file_size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({file_size_mb:.1f}MB). Max allowed: {MAX_FILE_SIZE_MB}MB"
        )
    
    # Generate unique document ID
    # UUID4 = random UUID, extremely unlikely to collide
    doc_id = str(uuid.uuid4())
    
    # Save file to disk
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    file_path = os.path.join(UPLOAD_DIR, f"{doc_id}{file_ext}")
    
    async with aiofiles.open(file_path, "wb") as f:
        await f.write(content)
    
    # Initialize status tracker
    document_status[doc_id] = {
        "doc_id": doc_id,
        "filename": file.filename,
        "status": "uploaded",
        "step": "File uploaded, starting processing...",
        "chunk_count": 0,
        "page_count": 0
    }
    
    # Start pipeline in background (non-blocking)
    # BackgroundTasks runs after the response is sent
    background_tasks.add_task(
        process_document_pipeline,
        doc_id,
        file_path,
        file.filename
    )
    
    return JSONResponse({
        "doc_id": doc_id,
        "filename": file.filename,
        "message": "Document uploaded. Processing started.",
        "status_url": f"/api/status/{doc_id}"
    })


@router.get("/status/{doc_id}")
async def get_document_status(doc_id: str):
    """
    Check the processing status of an uploaded document.
    
    Frontend polls this every 2 seconds to show progress:
    uploaded → extracting → chunking → embedding → ready
    """
    if doc_id not in document_status:
        raise HTTPException(status_code=404, detail="Document not found")
    
    return document_status[doc_id]


@router.get("/documents")
async def list_documents():
    """
    List all uploaded documents and their status.
    This is the Document Library feature.
    """
    return list(document_status.values())
