"""
services/extractor.py

PURPOSE: Extract raw text from uploaded documents (PDF, DOCX, TXT).

WHY PyMuPDF (fitz)?
  - Fastest Python PDF library (written in C)
  - Gives us PAGE NUMBERS — critical for source citations
  - Handles complex PDFs (tables, columns, multi-language)
  - Free and open source

ALTERNATIVE: pdfplumber
  - Easier API, better for tables
  - Slower, no coordinate data
  - We'd use pdfplumber if we needed table extraction

WHAT WE RETURN:
  List of {"page": int, "text": str} dicts
  We keep page numbers so we can tell users "Source: Page 4"
"""

import fitz  # PyMuPDF — imported as 'fitz' (historical name)
from docx import Document
from pathlib import Path


def extract_text_from_pdf(file_path: str) -> list[dict]:
    """
    Extract text from PDF, page by page.
    
    Returns:
        List of dicts: [{"page": 1, "text": "..."}, {"page": 2, "text": "..."}, ...]
    
    WHY PAGE BY PAGE?
        We preserve page numbers so citations can say "Source: Page 4"
        If we extracted all text at once, we'd lose page boundaries.
    """
    pages = []
    
    # fitz.open() loads the PDF into memory
    doc = fitz.open(file_path)
    
    for page_num, page in enumerate(doc, start=1):
        # get_text() extracts all text from the page
        # "text" mode = plain text (vs "html", "dict", "blocks")
        text = page.get_text("text")
        
        # Skip empty pages (e.g., cover images, blank pages)
        if text.strip():
            pages.append({
                "page": page_num,
                "text": text.strip()
            })
    
    doc.close()
    return pages


def extract_text_from_docx(file_path: str) -> list[dict]:
    """
    Extract text from Word documents (.docx).
    
    DOCX doesn't have "pages" like PDFs — it's a continuous document.
    We treat each paragraph as a unit and group them into fake "pages"
    of ~50 paragraphs each for citation purposes.
    """
    doc = Document(file_path)
    pages = []
    
    # Group paragraphs into chunks of 50 (simulated "pages")
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    
    page_size = 50  # paragraphs per "page"
    for i in range(0, len(paragraphs), page_size):
        page_num = (i // page_size) + 1
        page_text = "\n".join(paragraphs[i:i + page_size])
        pages.append({
            "page": page_num,
            "text": page_text
        })
    
    return pages


def extract_text_from_txt(file_path: str) -> list[dict]:
    """
    Extract text from plain text files.
    Split into chunks of 100 lines per "page".
    """
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    
    pages = []
    page_size = 100  # lines per "page"
    
    for i in range(0, len(lines), page_size):
        page_num = (i // page_size) + 1
        page_text = "".join(lines[i:i + page_size]).strip()
        if page_text:
            pages.append({
                "page": page_num,
                "text": page_text
            })
    
    return pages


def extract_text(file_path: str) -> list[dict]:
    """
    Main entry point — detects file type and routes to correct extractor.
    
    WHY USE Path().suffix?
        Cross-platform way to get file extension.
        Works on Windows, Mac, Linux.
    """
    suffix = Path(file_path).suffix.lower()
    
    if suffix == ".pdf":
        return extract_text_from_pdf(file_path)
    elif suffix == ".docx":
        return extract_text_from_docx(file_path)
    elif suffix == ".txt":
        return extract_text_from_txt(file_path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}. Supported: PDF, DOCX, TXT")
