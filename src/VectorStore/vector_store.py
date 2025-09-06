import logging
import json
from pathlib import Path
from typing import List, Optional

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Qdrant
from qdrant_client import QdrantClient


import config

# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Global variables for singleton pattern ---
_qdrant_client: Optional[QdrantClient] = None
_vector_store: Optional[Qdrant] = None
_embeddings: Optional[HuggingFaceEmbeddings] = None

def get_embeddings() -> HuggingFaceEmbeddings:
    """Gets or creates the embeddings model (singleton)."""
    global _embeddings
    if _embeddings is None:
        logger.info(f"Initializing embeddings model: {config.EMBEDDING_MODEL_NAME}")
        _embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)
    return _embeddings

def get_qdrant_client() -> QdrantClient:
    """Gets or creates the Qdrant client for Docker connection (singleton)."""
    global _qdrant_client
    if _qdrant_client is None:
        logger.info(f"Connecting to Qdrant server at {config.QDRANT_HOST}:{config.QDRANT_PORT}")
        try:
            _qdrant_client = QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT)
            _qdrant_client.get_collections()
            logger.info("✅ Qdrant server client connected successfully.")
        except Exception as e:
            logger.error(f"❌ Failed to connect to Qdrant server: {e}", exc_info=True)
            raise ConnectionError("Could not connect to Qdrant on Docker.")
    return _qdrant_client

def build_and_store_chunks():
    """
    (One-Shot Method) Loads chunks from the file, then builds the vector store on Docker.
    This is the main function to populate the database.
    """
    collection_name = config.QDRANT_COLLECTION_NAME
    logger.info(f"--- Starting: Build and Store process for collection '{collection_name}' ---")

    # --- 1. Access and Load Chunks Data ---
    chunks_path = Path(config.DATA_PROCESSED_DIR) / "chunks.json"
    if not chunks_path.exists():
        logger.error(f"FATAL: Chunks file not found at {chunks_path}.")
        raise FileNotFoundError(f"Chunks file not found at {chunks_path}.")

    logger.info(f"Loading document chunks from {chunks_path}...")
    with open(chunks_path, 'r', encoding='utf-8') as f:
        chunks_data = json.load(f)
    logger.info(f"Successfully loaded {len(chunks_data)} chunks.")
    
    # --- 2. Delete Old Collection on Docker ---
    client = get_qdrant_client()
    try:
        collections_info = client.get_collections()
        if collection_name in [c.name for c in collections_info.collections]:
            logger.warning(f"Collection '{collection_name}' already exists. Deleting it for a clean rebuild.")
            client.delete_collection(collection_name=collection_name)
    except Exception as e:
        logger.error(f"Error while trying to delete existing collection: {e}")

    # --- 3. Extract Texts and Metadatas ---
    logger.info("Extracting texts and metadatas from chunks...")
    texts = [chunk['page_content'] for chunk in chunks_data]
    metadatas = [chunk['metadata'] for chunk in chunks_data]

    # --- 4. Create Vector Store from Texts (Upload to Docker) ---
    logger.info(f"Uploading {len(texts)} texts to Qdrant on Docker...")
    Qdrant.from_texts(
        texts=texts,
        metadatas=metadatas,
        embedding=get_embeddings(),
        host=config.QDRANT_HOST,
        port=config.QDRANT_PORT,
        collection_name=collection_name,
        force_recreate=True,
    )
    
    logger.info(f"✅ --- SUCCESS: Collection '{collection_name}' is built and ready on Docker. ---")


def get_vector_store() -> Qdrant:
    """
    Connects to an EXISTING vector store on Docker for querying.
    Assumes the database has been built by `build_and_store_chunks`.
    """
    global _vector_store
    if _vector_store is not None:
        return _vector_store

    logger.info("Connecting to existing vector store on Docker for querying...")
    _vector_store = Qdrant(
        client=get_qdrant_client(),
        collection_name=config.QDRANT_COLLECTION_NAME,
        embeddings=get_embeddings()
    )
    return _vector_store


# --- Main execution block ---
if __name__ == '__main__':
    """
    This block runs only when the script is executed directly.
    It triggers the database build process.
    """
    logger.info("Script executed directly. Starting the database build process...")
    try:
        build_and_store_chunks()
    except FileNotFoundError as e:
        logger.error(f"Build process failed. Could not find necessary file: {e}")
    except ConnectionError as e:
        logger.error(f"Build process failed. Could not connect to Qdrant Docker container: {e}")
    except Exception as e:
        logger.error(f"An unexpected error occurred during the build process: {e}", exc_info=True)