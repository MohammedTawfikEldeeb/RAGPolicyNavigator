import json
import logging
import sys
from pathlib import Path
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import context_precision, context_recall
from langchain_google_genai import ChatGoogleGenerativeAI
from ragas.llms import LangchainLLMWrapper

# EDIT 1: Added path setup for robust imports
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(PROJECT_ROOT))

import config
# EDIT 2: Corrected import paths and naming
from Retrival.bm25_retriever import get_bm25_retriever
from Retrival.semantic_retriever import get_semantic_retriever
from Retrival.hyprid_retriever import get_hybrid_retriever

# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def build_evaluation_dataset(retriever, test_data: list) -> Dataset:
    """Builds a dataset for Ragas evaluation from a retriever and test data."""
    results = []
    logger.info(f"Building dataset for retriever...")
    for item in test_data:
        retrieved_docs = retriever.get_relevant_documents(item['question'])
        contexts = [d.page_content for d in retrieved_docs]
        results.append({
            "question": item["question"],
            "contexts": contexts,
            "ground_truth": item["ground_truth"]
        })
    return Dataset.from_list(results)

def evaluate_all_retrievers():
    """
    Evaluates BM25, semantic, and hybrid retrievers using Ragas
    and saves the scores to a text file.
    """
    logger.info("--- Starting Retriever Evaluation ---")

    gemini_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=config.GOOGLE_API_KEY)
    ragas_llm = LangchainLLMWrapper(langchain_llm=gemini_llm)

    metrics = [context_precision, context_recall]

    with open(config.TEST_DATA_FILE, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    bm25_retriever = get_bm25_retriever()
    semantic_retriever = get_semantic_retriever()
    
    retrievers_to_evaluate = {
        "bm25": bm25_retriever,
        "semantic": semantic_retriever
    }

    all_scores = {}

    for name, retriever in retrievers_to_evaluate.items():
        logger.info(f"--- Evaluating {name.upper()} Retriever ---")
        eval_dataset = build_evaluation_dataset(retriever, test_data)
        score = evaluate(eval_dataset, metrics, llm=ragas_llm)
        logger.info(f"Score for {name}: {score}")
        all_scores[name] = score

    weights_to_test = [[0.3, 0.7], [0.4, 0.6], [0.5, 0.5]]
    for weight in weights_to_test:
        hybrid_retriever = get_hybrid_retriever(weights=weight)
        name = f"hybrid_bm25_{weight[0]}_semantic_{weight[1]}"
        logger.info(f"--- Evaluating HYBRID Retriever with weights {weight} ---")
        eval_dataset = build_evaluation_dataset(hybrid_retriever, test_data)
        score = evaluate(eval_dataset, metrics, llm=ragas_llm)
        logger.info(f"Score for {name}: {score}")
        all_scores[name] = score

    # EDIT 3: Corrected the entire saving logic
    logger.info(f"Saving all retrieval scores to {config.RETRIEVAL_SCORES_FILE}")
    with open(config.RETRIEVAL_SCORES_FILE, "w", encoding="utf-8") as f:
        f.write("--- Retriever Evaluation Scores ---\n\n")
        # Loop through all collected scores and save each one
        for name, score_obj in all_scores.items():
            f.write(f"{name}: {str(score_obj)}\n")
    
    logger.info("--- Retriever Evaluation Finished ---")

if __name__ == "__main__":
    evaluate_all_retrievers()