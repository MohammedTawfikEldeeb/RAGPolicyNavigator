# In retrieval/hybrid_retriever.py

from typing import List
import logging
from langchain.retrievers import EnsembleRetriever
from langchain.schema.retriever import BaseRetriever
import sys
import os


from Retrival.semantic_retriever import get_semantic_retriever
from Retrival.bm25_retriever import get_bm25_retriever


logger = logging.getLogger(__name__)

def get_hybrid_retriever(weights: List) -> BaseRetriever:

    
     

    logger.info("Initializing Hybrid (Ensemble) retriever...")
    
    # 1. Get the individual retrievers
    bm25_retriever = get_bm25_retriever()
    semantic_retriever = get_semantic_retriever()
    
    # 2. Create the EnsembleRetriever
    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, semantic_retriever],
        weights=weights
    )
    
    logger.info(f" Hybrid retriever initialized successfully with weights={weights}.")
    return hybrid_retriever

if __name__ == '__main__':
    weights = [0.4, 0.6]  
    hybrid_retriever = get_hybrid_retriever(weights)
    print(hybrid_retriever)


    
