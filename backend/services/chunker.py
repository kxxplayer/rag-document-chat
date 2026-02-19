"""
services/chunker.py

PURPOSE: Split extracted text into smaller chunks for embedding.

WHY CHUNK?
  1. Token limits: GPT-4 has a 128k token limit, but we only want
     to send the RELEVANT 2,000 tokens, not the whole document.
  2. Precision: Smaller chunks = more precise retrieval.
     "What are the Q4 risks?" should return the 2 paragraphs
     about risks, not the entire 50-page report.

WHY RecursiveCharacterTextSplitter?
  It tries to split at natural boundaries in this order:
  1. Double newline (paragraph break) ← preferred
  2. Single newline (line break)
  3. Period + space (sentence end)
  4. Single space (word boundary) ← last resort
  
  This preserves semantic coherence — chunks don't cut mid-sentence.

WHY 500 TOKENS / 50 OVERLAP?
  - 500 tokens ≈ 2-3 paragraphs (enough context to be self-contained)
  - 50 tokens overlap (10%) prevents boundary information loss
  - Research and practice show this is the sweet spot for RAG
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_pages(pages: list[dict]) -> list[dict]:
    """
    Take extracted pages and split into chunks with metadata.
    
    Input:
        pages: [{"page": 1, "text": "..."}, ...]
    
    Output:
        chunks: [
            {
                "text": "chunk content...",
                "page": 1,           # which page this came from
                "chunk_index": 0     # position within the document
            },
            ...
        ]
    
    WHY KEEP PAGE NUMBERS?
        So we can show "Source: Page 4" in the UI.
        Users can verify the answer by going to that page.
    """
    
    # Initialize the splitter
    # chunk_size is in CHARACTERS, not tokens
    # ~500 tokens ≈ ~2000 characters (1 token ≈ 4 chars in English)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,        # ~500 tokens
        chunk_overlap=200,      # ~50 tokens overlap
        separators=[
            "\n\n",   # Paragraph breaks (best split point)
            "\n",     # Line breaks
            ". ",     # Sentence ends
            " ",      # Word boundaries (last resort)
            ""        # Character level (absolute last resort)
        ],
        length_function=len,    # Measure by character count
    )
    
    all_chunks = []
    chunk_index = 0
    
    for page_data in pages:
        page_num = page_data["page"]
        page_text = page_data["text"]
        
        # Split this page's text into chunks
        page_chunks = splitter.split_text(page_text)
        
        for chunk_text in page_chunks:
            # Skip chunks that are too short to be meaningful
            # (e.g., page headers, single words)
            if len(chunk_text.strip()) < 50:
                continue
                
            all_chunks.append({
                "text": chunk_text.strip(),
                "page": page_num,
                "chunk_index": chunk_index
            })
            chunk_index += 1
    
    return all_chunks


def get_chunk_stats(chunks: list[dict]) -> dict:
    """
    Return statistics about the chunks for logging/debugging.
    Useful for understanding your document's structure.
    """
    if not chunks:
        return {"total": 0}
    
    lengths = [len(c["text"]) for c in chunks]
    return {
        "total_chunks": len(chunks),
        "avg_length_chars": sum(lengths) // len(lengths),
        "min_length_chars": min(lengths),
        "max_length_chars": max(lengths),
        "pages_covered": len(set(c["page"] for c in chunks))
    }
