"""
models/database.py

WHY THIS FILE EXISTS:
  ChromaDB is our vector database. This file creates a single shared
  client instance (singleton pattern) so all services use the same
  connection — no duplicate connections, no wasted memory.

WHAT IS A SINGLETON?
  A design pattern where only ONE instance of a class/object exists.
  Like a database connection pool — you don't open a new connection
  for every query, you reuse the same one.
"""

import chromadb
import os
from dotenv import load_dotenv

load_dotenv()

# Path where ChromaDB stores its data on disk
# PersistentClient = data survives app restarts (unlike in-memory)
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db")

# Create the ChromaDB client (singleton)
# This runs ONCE when the module is first imported
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)


def get_or_create_collection(collection_name: str):
    """
    Get an existing ChromaDB collection or create it if it doesn't exist.
    
    WHY: Each document gets its own collection (namespace).
    This lets us delete a document's embeddings cleanly.
    
    Alternative: One global collection with metadata filtering.
    We chose per-document collections for simpler deletion.
    """
    return chroma_client.get_or_create_collection(
        name=collection_name,
        # Cosine similarity (vs. "l2" = Euclidean distance)
        # We use cosine because it's normalized — better for text
        metadata={"hnsw:space": "cosine"}
    )


def delete_collection(collection_name: str):
    """
    Delete all embeddings for a document.
    Called when user deletes a document from their library.
    """
    try:
        chroma_client.delete_collection(name=collection_name)
    except Exception:
        pass  # Collection didn't exist, that's fine
