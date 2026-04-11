"""
Text Splitter — Breaks large documents into overlapping chunks.
Uses RecursiveCharacterTextSplitter (same as the video tutorial).
Overlap ensures context isn't lost at chunk boundaries.
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter


def split_documents(documents: list, chunk_size: int = 1000, chunk_overlap: int = 200) -> list:
    """
    Splits documents into smaller chunks for embedding and retrieval.
    
    Why chunk?
    - LLMs have token limits — can't process entire articles at once
    - Smaller chunks = more precise retrieval
    - Overlap = no lost context at boundaries
    
    Args:
        documents: List of LangChain Document objects
        chunk_size: Max characters per chunk (1000 is optimal for news articles)
        chunk_overlap: Characters of overlap between chunks (200 preserves context)
    
    Returns:
        List of smaller Document chunks with preserved metadata
    """
    splitter = RecursiveCharacterTextSplitter(
        # Split hierarchy: try double newline first, then single, then sentence, then word
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    
    chunks = splitter.split_documents(documents)
    
    # Add chunk index to metadata for tracking
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
    
    return chunks
