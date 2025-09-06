# In retrieval/semantic_retriever.py

import logging
from langchain.schema.retriever import BaseRetriever
import sys
import os
import config


from VectorStore.vector_store import get_vector_store


logger = logging.getLogger(__name__)

def get_semantic_retriever() -> BaseRetriever:
    """
    Initializes and returns a semantic retriever based on the Qdrant vector store.
    """
   
    k = config.RETRIEVAL_K

    logger.info("Initializing semantic (Qdrant) retriever...")
    vector_store = get_vector_store()
    
    if not vector_store:
        raise ValueError("Vector store could not be initialized.")

    semantic_retriever = vector_store.as_retriever(search_kwargs={"k": k})
    logger.info(f" Semantic retriever initialized successfully with k={k}.")
    return semantic_retriever

if __name__ == "__main__":
    retriever = get_semantic_retriever()
    print(retriever)
