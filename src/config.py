"""
Configuration file for the RAG system.
Contains all the constants, model names, API keys, and file paths.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
#GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
#OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

MAIN_SECTION_TITLES = [
        "Profile Management", "Transaction Management", "Interaction Management",
        "Report Management", "Bloomerang Management", "Data Quality and Maintenance Reports",
        "DEVELOPMENT GIFT PROCESSING PROCEDURE", "GIFT RECONCILIATION PROCESSING PROCEDURE",
    ]

SUBSECTION_TITLES = [
        "Entering a new profile", "Database consistency standards", 
        "Managing constituent names and salutations", "Managing constituent contact preferences",
        "Entering in a new transaction", "Funds, campaigns, and approaches", "Documenting in-kind gifts",
        "Examples of other transaction documentation", "Anonymous transaction coding", 
        "What is a “Soft Credit?”", "Adding a Soft Credit", "Entering in a “Tribute Gift”",
        "Entering tribute information for a transaction", "Send tribute notifications",
        "Sending out acknowledgement letters", "Adding a letter template", "Acknowledging Online Gifts",
        "Query vs. report in Bloomerang", "Managing reports", "Bloomerang forms and PCI",
        "Bloomerang back up and security", "Run Data Quality Reports", 
        "Requesting database information and reports", "Training and support",
        "Overview", "Purpose" 
    ]
    

# Base project directory
PROJECT_ROOT = Path(__file__).parent.parent


# Data directories
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"

EXTRACTED_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "extracted.json"
CLEANED_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "cleaned.json"

DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Evaluation directories
EVALUATION_DIR = PROJECT_ROOT / "src" / "Evaluation"
RETRIEVAL_METRICS_DIR = EVALUATION_DIR / "Retrival_eval" / "output_metrics"
GENERATION_METRICS_DIR = EVALUATION_DIR / "Generation_eval" / "output_metrics"

# Test data file
TEST_DATA_FILE = EVALUATION_DIR / "test_data.json"

# Output metrics files
RETRIEVAL_SCORES_FILE = RETRIEVAL_METRICS_DIR / "retrieval_scores.txt"
GENERATION_SCORES_FILE = GENERATION_METRICS_DIR / "generation_scores.txt"


# Model configurations
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# Qdrant settings
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
QDRANT_COLLECTION_NAME = "kms_documents"
VECTOR_SIZE = 384  # Size for all-MiniLM-L6-v2



# Retrieval settings
RETRIEVAL_K = 5  # Number of documents to retrieve
BM25_WEIGHT = 0.4  # Weight for BM25 in hybrid search
QDRANT_WEIGHT = 0.6  # Weight for Qdrant in hybrid search



# FastAPI settings
API_HOST = "0.0.0.0"
API_PORT = 8000

# Ensure directories exist
def create_directories():
    """Create all necessary directories if they don't exist."""
    directories = [
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        RETRIEVAL_METRICS_DIR,
        GENERATION_METRICS_DIR
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

# Create directories when this module is imported
create_directories()