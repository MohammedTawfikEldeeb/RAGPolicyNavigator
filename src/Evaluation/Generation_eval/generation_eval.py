import json
import logging
import sys
from pathlib import Path
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
    answer_correctness,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_community.embeddings import HuggingFaceEmbeddings
from tqdm import tqdm # For a helpful progress bar

import config
from Generation.generation import generation_chain
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def evaluate_rag_pipeline():
    """
    Evaluates a full RAG pipeline (retrieval + generation) using Ragas
    and saves the scores to a text file.
    """
    logger.info("--- Starting RAG Generation Evaluation ---")
    
    try:
       
        gemini_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=config.GOOGLE_API_KEY)
    #     groq_llm = ChatGroq(
    #     model="llama3-70b-8192",  # افضل موديل مجاني للتقييم
    #     groq_api_key=config.GROQ_API_KEY,
    # )
        ragas_llm = LangchainLLMWrapper(langchain_llm=gemini_llm)
        
        embedding_function = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)
        ragas_embeddings = LangchainEmbeddingsWrapper(embeddings=embedding_function)

        metrics = [
            faithfulness, answer_relevancy, context_recall,
            context_precision, answer_correctness,
        ]

        logger.info(f"Loading test data from {config.TEST_DATA_FILE}")
        with open(config.TEST_DATA_FILE, "r", encoding="utf-8") as f:
            test_data = json.load(f)

        # Assuming the best retriever is a hybrid with these weights from your config
        rag_chain = generation_chain()

        # --- Dataset Building ---
        logger.info("Generating answers for the evaluation dataset...")
        evaluation_data = []
        for item in tqdm(test_data, desc="Generating RAG answers"):
            question = item["question"]
            try:
                result = rag_chain.invoke({"input": question})
                evaluation_data.append({
                    "question": question,
                    "answer": result.get("answer", ""),
                    "contexts": [doc.page_content for doc in result.get("context", [])],
                    "ground_truth": item["ground_truth"]
                })
            except Exception as e:
                logger.warning(f"Failed to process question '{question}': {e}")
        
        eval_dataset = Dataset.from_list(evaluation_data)
        logger.info("Dataset for generation evaluation has been built.")

        # --- Evaluation ---
        logger.info("Running Ragas evaluation on the generated answers...")
        score = evaluate(
            dataset=eval_dataset, metrics=metrics,
            llm=ragas_llm, embeddings=ragas_embeddings,
            raise_exceptions=False # Prevents one error from stopping the whole evaluation
        )
        
        logger.info(f"Generation Score: {score}")

        # EDIT 3: Corrected the saving logic to match the retrieval script
        logger.info(f"Saving generation scores to {config.GENERATION_SCORES_FILE}")
        with open(config.GENERATION_SCORES_FILE, "w", encoding="utf-8") as f:
            f.write("--- RAG Generation Evaluation Score ---\n\n")
            # The str(score) method provides the clean, readable output
            f.write(str(score))
            
        logger.info("--- RAG Generation Evaluation Finished ---")

    except FileNotFoundError:
        logger.error(f"FATAL: Test data file not found at {config.TEST_DATA_FILE}. Exiting.")
    except Exception as e:
        logger.error(f"An unexpected error occurred during evaluation: {e}", exc_info=True)

if __name__ == "__main__":
    evaluate_rag_pipeline()