"""
Embeddings — Converts text into numerical vectors for semantic search.

🎓 KEY POINT FOR STUDENTS: 
This uses HuggingFace's 'all-MiniLM-L6-v2' model which:
- Runs 100% LOCALLY on your laptop (no internet needed after first download)
- Is completely FREE forever
- Downloads once (~80MB), then cached
- No API key, no account, no limits
"""

from langchain_community.embeddings import HuggingFaceEmbeddings


def get_embeddings():
    """
    Returns a HuggingFace embedding model that runs locally.
    First run downloads the model (~80MB). After that, it's cached.
    
    Model: all-MiniLM-L6-v2
    - 384-dimensional vectors
    - Fast inference even on CPU
    - Great quality for semantic search
    
    Returns:
        HuggingFaceEmbeddings object compatible with LangChain
    """
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},  # Works on any laptop, no GPU needed
        encode_kwargs={"normalize_embeddings": True}  # Better cosine similarity
    )
    
    return embeddings
