"""
services/retriever.py

PURPOSE: Given a user question, find the most relevant chunks and
         generate a grounded answer using GPT-4o-mini.

THIS IS THE HEART OF RAG.

RETRIEVAL STEP:
  1. Convert question to embedding (same model as documents!)
  2. Cosine similarity search in ChromaDB
  3. Return top 5 most similar chunks + their metadata

GENERATION STEP:
  1. Build a context string from the top 5 chunks
  2. Send to GPT-4o-mini with a constrained system prompt
  3. Stream the response back word-by-word (better UX)

WHY STREAM?
  Without streaming, user waits 3-5 seconds for the full response.
  With streaming, they see words appearing immediately.
  This is the difference between "feels slow" and "feels fast".

WHY GPT-4o-mini?
  - Cost: ~$0.15 per 1M input tokens (vs $5 for GPT-4o)
  - Speed: 3x faster than GPT-4o
  - Quality: Sufficient for RAG (the context does the heavy lifting)
  - Interview point: "The LLM's job is just to synthesize provided context,
    not to recall facts — so a smaller model works fine."
"""

import os
import openai
from dotenv import load_dotenv
from services.embedder import embed_query
from models.database import get_or_create_collection

load_dotenv()

client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

LLM_MODEL = "gpt-4o-mini"
TOP_K = 5  # Number of chunks to retrieve

# The system prompt is CRITICAL for preventing hallucination
# "ONLY use the context" = the key constraint
SYSTEM_PROMPT = """You are a helpful document assistant. Your job is to answer questions based ONLY on the provided document context.

Rules:
1. Answer using ONLY the information in the context below.
2. If the answer is not in the context, say: "I don't find that information in the provided document."
3. Always cite which part of the context you used (e.g., "According to the document...")
4. Be concise and direct.
5. Do NOT use your general knowledge — only the provided context."""


def retrieve_relevant_chunks(doc_id: str, query: str) -> list[dict]:
    """
    Find the top-K most semantically similar chunks for a query.
    
    Returns:
        List of dicts with "text", "page", "chunk_index", "similarity_score"
    
    HOW CHROMADB SIMILARITY SEARCH WORKS:
        1. We provide the query embedding
        2. ChromaDB computes cosine similarity between query and ALL stored chunks
        3. Returns the top N results sorted by similarity (highest first)
        
        This is called Approximate Nearest Neighbor (ANN) search.
        "Approximate" because exact search over millions of vectors is too slow.
        ChromaDB uses HNSW (Hierarchical Navigable Small World) algorithm.
    """
    collection_name = f"doc_{doc_id}"
    collection = get_or_create_collection(collection_name)
    
    # Convert question to embedding vector
    query_embedding = embed_query(query)
    
    # Search ChromaDB for similar chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(TOP_K, collection.count()),  # Don't request more than we have
        include=["documents", "metadatas", "distances"]
        # "distances" = cosine distance (0 = identical, 2 = opposite)
        # We convert to similarity: similarity = 1 - distance
    )
    
    # Format results
    chunks = []
    if results["documents"] and results["documents"][0]:
        for i, (text, metadata, distance) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        )):
            chunks.append({
                "text": text,
                "page": metadata.get("page", 0),
                "chunk_index": metadata.get("chunk_index", i),
                "similarity_score": round(1 - distance, 4)  # Convert distance to similarity
            })
    
    return chunks


def build_context(chunks: list[dict]) -> str:
    """
    Format retrieved chunks into a context string for the LLM.
    
    WHY INCLUDE PAGE NUMBERS IN CONTEXT?
        The LLM can reference them in its answer:
        "According to Page 4 of the document..."
        This makes citations more natural.
    """
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"[Context {i} - Page {chunk['page']}]\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(context_parts)


def generate_answer(query: str, context: str, conversation_history: list[dict] = None):
    """
    Generate a streaming answer using GPT-4o-mini.
    
    Args:
        query: User's question
        context: Retrieved document chunks
        conversation_history: Previous messages for multi-turn conversation
                              Format: [{"role": "user/assistant", "content": "..."}]
    
    Yields:
        String chunks of the response (for streaming)
    
    WHY GENERATOR (yield)?
        Instead of waiting for the full response, we yield each token
        as it arrives. The FastAPI endpoint can then stream this to
        the frontend using Server-Sent Events (SSE).
    """
    
    # Build message history for conversation memory
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    # Add previous conversation turns (for follow-up questions)
    if conversation_history:
        messages.extend(conversation_history[-6:])  # Last 3 turns (6 messages)
        # WHY LIMIT TO 6? Context window management.
        # Each message costs tokens. We keep recent context, drop old.
    
    # Add the current question with retrieved context
    messages.append({
        "role": "user",
        "content": f"Document Context:\n\n{context}\n\nQuestion: {query}"
    })
    
    # Stream the response
    stream = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        stream=True,
        temperature=0.1,  # Low temperature = more focused, less creative
        # WHY LOW TEMPERATURE?
        # We want factual, grounded answers — not creative writing.
        # 0.0 = deterministic, 1.0 = very creative/random
        # 0.1 is a slight nudge above deterministic for natural language
        max_tokens=1000
    )
    
    for chunk in stream:
        if chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def query_document(doc_id: str, query: str, conversation_history: list[dict] = None) -> dict:
    """
    Full RAG pipeline: retrieve + generate.
    
    Returns:
        {
            "answer": str (full answer),
            "sources": [{"page": int, "text": str, "similarity": float}],
            "chunks_used": int
        }
    
    NOTE: This returns the full answer (not streaming).
    For streaming, use the router which calls retrieve + generate separately.
    """
    # Step 1: Retrieve relevant chunks
    chunks = retrieve_relevant_chunks(doc_id, query)
    
    if not chunks:
        return {
            "answer": "I couldn't find any relevant information in the document.",
            "sources": [],
            "chunks_used": 0
        }
    
    # Step 2: Build context string
    context = build_context(chunks)
    
    # Step 3: Generate answer (collect all streamed chunks)
    answer_parts = []
    for token in generate_answer(query, context, conversation_history):
        answer_parts.append(token)
    
    full_answer = "".join(answer_parts)
    
    # Step 4: Format sources for the UI
    sources = [
        {
            "page": chunk["page"],
            "text": chunk["text"][:200] + "...",  # Preview of the chunk
            "similarity": chunk["similarity_score"]
        }
        for chunk in chunks
    ]
    
    return {
        "answer": full_answer,
        "sources": sources,
        "chunks_used": len(chunks)
    }
