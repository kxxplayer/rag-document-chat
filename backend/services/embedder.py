"""
services/embedder.py

PURPOSE: Convert text chunks into embedding vectors and store in ChromaDB.

WHAT IS AN EMBEDDING?
  A list of numbers (vector) that represents the MEANING of text.
  Similar meanings → similar vectors (close in vector space).
  
  Example:
    "The cat sat on the mat" → [0.23, -0.45, 0.67, ..., 0.12]  (1536 numbers)
    "A feline rested on the rug" → [0.21, -0.43, 0.69, ..., 0.14]  (very similar!)

WHY text-embedding-3-small?
  - Cost: $0.02 per 1M tokens (vs $0.13 for 3-large — 6.5x cheaper)
  - Quality: ~97% as accurate as 3-large for retrieval tasks
  - Speed: Faster due to smaller vector size (1536 vs 3072 dims)
  - Interview point: "We optimize for cost-quality tradeoff at scale"

WHY BATCH EMBEDDINGS?
  OpenAI allows up to 2048 inputs per API call.
  Batching reduces API calls from N to N/100 — much faster and cheaper.
"""

import os
import openai
from dotenv import load_dotenv
from models.database import get_or_create_collection

load_dotenv()

# Initialize OpenAI client
# The client automatically reads OPENAI_API_KEY from environment
client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 100  # How many chunks to embed in one API call


def embed_and_store(doc_id: str, chunks: list[dict]) -> dict:
    """
    Generate embeddings for all chunks and store in ChromaDB.
    
    Args:
        doc_id: Unique document identifier (used as collection name)
        chunks: List of {"text": str, "page": int, "chunk_index": int}
    
    Returns:
        {"chunks_stored": int, "collection_name": str}
    
    PROCESS:
        1. Extract just the text from chunks
        2. Send to OpenAI in batches of 100
        3. Store (text + embedding + metadata) in ChromaDB
    """
    
    # Get or create a ChromaDB collection for this document
    # Each document has its own collection = easy deletion later
    collection_name = f"doc_{doc_id}"
    collection = get_or_create_collection(collection_name)
    
    # Extract texts for embedding
    texts = [chunk["text"] for chunk in chunks]
    
    # Process in batches to avoid API limits
    all_embeddings = []
    
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        
        # OpenAI Embeddings API call
        # This is where the actual ML happens — text → vector
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch
        )
        
        # Extract the embedding vectors from the response
        # response.data is a list of Embedding objects
        # Each has .embedding (list of floats) and .index
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)
    
    # Prepare data for ChromaDB storage
    # ChromaDB needs: ids, documents (text), embeddings, metadatas
    ids = [f"{doc_id}_chunk_{chunk['chunk_index']}" for chunk in chunks]
    
    metadatas = [
        {
            "page": chunk["page"],
            "chunk_index": chunk["chunk_index"],
            "doc_id": doc_id
        }
        for chunk in chunks
    ]
    
    # Store everything in ChromaDB
    # ChromaDB will use these embeddings for similarity search
    collection.add(
        ids=ids,
        documents=texts,           # Original text (for returning in results)
        embeddings=all_embeddings, # Vectors (for similarity search)
        metadatas=metadatas        # Page numbers etc. (for citations)
    )
    
    return {
        "chunks_stored": len(chunks),
        "collection_name": collection_name
    }


def embed_query(query_text: str) -> list[float]:
    """
    Convert a user's question into an embedding vector.
    
    WHY SAME MODEL?
        The query embedding MUST use the same model as document embeddings.
        Different models produce incompatible vector spaces — similarity
        scores would be meaningless.
        
    This is a common interview gotcha: "What happens if you embed
    documents with model A and queries with model B?"
    Answer: The cosine similarity scores are garbage — the vectors
    live in completely different spaces.
    """
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=query_text
    )
    return response.data[0].embedding
