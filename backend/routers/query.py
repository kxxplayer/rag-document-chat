"""
routers/query.py

PURPOSE: Handle user questions and return RAG-generated answers.

ENDPOINTS:
  POST /api/query        → Full answer (non-streaming)
  POST /api/query/stream → Streaming answer (word-by-word)

WHY TWO ENDPOINTS?
  - /query: Simpler, good for testing with curl/Postman
  - /query/stream: Better UX, what the frontend actually uses
  
  Streaming uses Server-Sent Events (SSE) — a simple protocol
  where the server pushes data to the client as it's generated.

CONVERSATION MEMORY:
  Each request can include conversation_history (previous Q&A).
  The retriever includes this in the LLM context for follow-ups.
  "Summarize that more simply" works because the LLM sees the
  previous answer in its context.
"""

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import json

from services.retriever import (
    retrieve_relevant_chunks,
    build_context,
    generate_answer,
    query_document
)

router = APIRouter(prefix="/api", tags=["query"])


# Pydantic models define the request/response shape
# FastAPI auto-validates incoming JSON against these models
class QueryRequest(BaseModel):
    doc_id: str
    query: str
    conversation_history: list[dict] = []  # Optional, defaults to empty
    
    class Config:
        # Example for API docs (shown in /docs)
        json_schema_extra = {
            "example": {
                "doc_id": "abc123",
                "query": "What are the main risks mentioned in the document?",
                "conversation_history": []
            }
        }


class Source(BaseModel):
    page: int
    text: str
    similarity: float


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    chunks_used: int


@router.post("/query", response_model=QueryResponse)
async def query_document_endpoint(request: QueryRequest):
    """
    Ask a question about a document. Returns full answer with sources.
    
    Use this for testing. Use /query/stream for the actual frontend.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    if not request.doc_id.strip():
        raise HTTPException(status_code=400, detail="doc_id is required")
    
    try:
        result = query_document(
            doc_id=request.doc_id,
            query=request.query,
            conversation_history=request.conversation_history
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@router.post("/query/stream")
async def query_document_stream(request: QueryRequest):
    """
    Ask a question and receive a streaming response (word-by-word).
    
    Uses Server-Sent Events (SSE) format:
      data: {"type": "token", "content": "The "}
      data: {"type": "token", "content": "main "}
      ...
      data: {"type": "sources", "sources": [...]}
      data: {"type": "done"}
    
    WHY SSE INSTEAD OF WEBSOCKETS?
      SSE is simpler — one-directional (server → client).
      WebSockets are bidirectional (overkill for streaming text).
      SSE works over regular HTTP, no special protocol needed.
      
    Frontend reads this with EventSource API or fetch + ReadableStream.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    async def event_stream():
        try:
            # Step 1: Retrieve relevant chunks
            chunks = retrieve_relevant_chunks(request.doc_id, request.query)
            
            if not chunks:
                yield f"data: {json.dumps({'type': 'error', 'content': 'No relevant information found in the document.'})}\n\n"
                return
            
            # Step 2: Build context
            context = build_context(chunks)
            
            # Step 3: Stream the LLM response token by token
            for token in generate_answer(
                request.query,
                context,
                request.conversation_history
            ):
                # Each token is sent as an SSE event
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
            
            # Step 4: Send sources after the answer is complete
            sources = [
                {
                    "page": chunk["page"],
                    "text": chunk["text"][:200] + "...",
                    "similarity": chunk["similarity_score"]
                }
                for chunk in chunks
            ]
            yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"
            
            # Signal completion
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"
    
    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"  # Disable nginx buffering for streaming
        }
    )
