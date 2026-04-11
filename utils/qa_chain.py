"""
QA Chain — The brain of the app. Uses Google Gemini (FREE) to answer questions.

Architecture:
1. User asks a question
2. FAISS finds the 4 most relevant chunks (semantic search)
3. Chunks are stuffed into a prompt as "context"
4. Gemini reads the context + question → generates an answer with sources

This is RetrievalQAWithSourcesChain — the same pattern from the video.
"""

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQAWithSourcesChain

load_dotenv()


def get_llm():
    """
    Returns the FREE Google Gemini LLM.
    
    Gemini 1.5 Flash:
    - Completely FREE (15 req/min, 1M tokens/day)
    - Fast responses
    - Good at following instructions and citing sources
    """
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.3,  # Lower = more factual, less creative
        convert_system_message_to_human=True
    )
    return llm


def get_qa_chain(vectorstore):
    """
    Creates the full QA chain: retrieval + LLM generation.
    
    How it works:
    1. vectorstore.as_retriever() — converts FAISS to a LangChain retriever
       that returns top 4 most relevant chunks for any query
    2. RetrievalQAWithSourcesChain — LangChain chain that:
       a. Retrieves relevant chunks
       b. Formats them into a prompt
       c. Sends to Gemini
       d. Parses the response into 'answer' and 'sources'
    
    Args:
        vectorstore: The FAISS vector store with indexed chunks
    
    Returns:
        A chain object — call it with chain.invoke({"question": "..."})
    """
    llm = get_llm()
    
    chain = RetrievalQAWithSourcesChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(
            search_kwargs={"k": 4}  # Return top 4 chunks
        )
    )
    
    return chain


def ask_question(chain, question: str) -> dict:
    """
    Asks a question and returns the answer with sources.
    
    Args:
        question: The user's natural language question
    
    Returns:
        dict with keys:
        - 'answer': The generated answer text
        - 'sources': Comma-separated source URLs
    """
    try:
        result = chain.invoke({"question": question})
        return {
            "answer": result.get("answer", "I couldn't generate an answer."),
            "sources": result.get("sources", "")
        }
    except Exception as e:
        return {
            "answer": f"Error generating answer: {str(e)}",
            "sources": ""
        }
