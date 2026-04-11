"""
Document Loader — Fetches and extracts text from news article URLs.
Uses LangChain's UnstructuredURLLoader (free, runs locally).
Falls back to BeautifulSoup if Unstructured fails.
"""

from langchain_community.document_loaders import UnstructuredURLLoader
from bs4 import BeautifulSoup
import requests


def load_urls(urls: list[str]) -> list:
    """
    Takes a list of URLs, fetches their content, returns LangChain Document objects.
    Each Document has: page_content (the article text) and metadata (source URL).
    
    Args:
        urls: List of article URLs (up to 3)
    
    Returns:
        List of LangChain Document objects
    """
    # Filter out empty strings
    urls = [url.strip() for url in urls if url.strip()]
    
    if not urls:
        return []
    
    try:
        # Primary method: UnstructuredURLLoader (handles most news sites well)
        loader = UnstructuredURLLoader(
            urls=urls,
            ssl_verify=False,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
        )
        documents = loader.load()
        return documents
    
    except Exception as e:
        print(f"UnstructuredURLLoader failed: {e}")
        print("Falling back to BeautifulSoup...")
        return _fallback_load(urls)


def _fallback_load(urls: list[str]) -> list:
    """Fallback loader using BeautifulSoup if Unstructured fails."""
    from langchain.schema import Document
    
    documents = []
    for url in urls:
        try:
            response = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=15
            )
            soup = BeautifulSoup(response.text, "html.parser")
            
            # Remove scripts, styles, navs, footers
            for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                tag.decompose()
            
            # Extract text from article body or main content
            article = soup.find("article") or soup.find("main") or soup.find("body")
            text = article.get_text(separator="\n", strip=True) if article else ""
            
            if text:
                documents.append(Document(
                    page_content=text,
                    metadata={"source": url}
                ))
        except Exception as e:
            print(f"Failed to load {url}: {e}")
    
    return documents
