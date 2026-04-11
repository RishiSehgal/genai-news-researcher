"""
Vector Store — Creates and manages the FAISS index.

FAISS (Facebook AI Similarity Search):
- Free, open-source, runs locally
- Stores text chunks as vectors
- Enables fast semantic search (finds chunks most relevant to a question)
- In-memory for speed, can be saved to disk
"""

import os
import pickle
from langchain_community.vectorstores import FAISS


FAISS_INDEX_DIR = "faiss_store"


def create_vectorstore(chunks: list, embeddings) -> FAISS:
    """
    Creates a FAISS vector store from document chunks.
    
    Process:
    1. Takes each chunk's text
    2. Converts to a 384-dim vector using the embedding model
    3. Stores in FAISS index for fast nearest-neighbor search
    
    Args:
        chunks: List of LangChain Document chunks
        embeddings: The embedding model (HuggingFace)
    
    Returns:
        FAISS vector store object
    """
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore


def save_vectorstore(vectorstore: FAISS):
    """Saves the FAISS index to disk so it persists between sessions."""
    os.makedirs(FAISS_INDEX_DIR, exist_ok=True)
    vectorstore.save_local(FAISS_INDEX_DIR)


def load_vectorstore(embeddings) -> FAISS | None:
    """Loads a previously saved FAISS index from disk."""
    index_path = os.path.join(FAISS_INDEX_DIR, "index.faiss")
    if os.path.exists(index_path):
        return FAISS.load_local(
            FAISS_INDEX_DIR,
            embeddings,
            allow_dangerous_deserialization=True
        )
    return None
