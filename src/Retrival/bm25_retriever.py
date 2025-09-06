# In retrieval/bm25_retriever.py

import logging
import json
from langchain_community.retrievers import BM25Retriever
from langchain.schema.retriever import BaseRetriever
from pathlib import Path
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

logger = logging.getLogger(__name__)

def get_bm25_retriever() -> BaseRetriever:
    """
    Initializes a BM25 retriever from the chunks file.
    """

    chunks_path = Path(config.DATA_PROCESSED_DIR) / "chunks.json"
    if not chunks_path.exists(): 
        logger.error(f"Chunks file not found at {chunks_path}.")
        raise FileNotFoundError(f"Chunks file not found at {chunks_path}.")

    logger.info("Loading documents for BM25 retriever...")
    with open(chunks_path, 'r', encoding='utf-8') as f:
        
        chunks_data = json.load(f)
    
  
    texts = [chunk['page_content'] for chunk in chunks_data]
    metadatas = [chunk['metadata'] for chunk in chunks_data]
    
    logger.info("Initializing BM25 retriever...")
    bm25_retriever = BM25Retriever.from_texts(texts=texts, metadatas=metadatas)
  

    logger.info(f"✅ BM25 retriever initialized successfully.")
    return bm25_retriever

if __name__ == "__main__":
    retriever = get_bm25_retriever()
    print(retriever)