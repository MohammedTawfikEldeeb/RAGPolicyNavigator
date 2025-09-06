import re
import json
from typing import Union, List
from pathlib import Path
import logging
import config # Assuming you have your config.py file

# --- Setup basic logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    """
    Cleans the text by removing special characters, numbers, and extra spaces.
    """
    # These regex patterns seem specific to your document, which is great.
    text = re.sub(r'Courtesy of Robin Cabral.*?Database."\s*', '', text, flags=re.DOTALL)
    text = re.sub(r'Table of Contents.*?(?=Purpose of the Data Policies and Procedures Manual)', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'________________________________________________________________', '', text)
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def clean_extracted_documents(input_path: Union[str, Path], output_path: Union[str, Path]):
    """
    Reads a JSON file containing extracted documents, cleans the page_content of each,
    and saves the result to a new JSON file.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    
    # Make sure the output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        logger.info(f"Attempting to read extracted documents from: {input_path}")
        with open(input_path, 'r', encoding='utf-8') as f:
            # Load the entire list of documents from the JSON file
            documents = json.load(f)
        
        logger.info(f"Successfully loaded {len(documents)} documents.")
        
        cleaned_documents = []
        for doc in documents:
            # Get the text content, default to empty string if not found
            original_text = doc.get("page_content", "")
            
            # Apply the cleaning function
            cleaned_content = clean_text(original_text)
            
            # Create a new dictionary with the cleaned content but keep original metadata
            cleaned_doc = {
                "page_content": cleaned_content,
                "metadata": doc.get("metadata", {})
            }
            cleaned_documents.append(cleaned_doc)
            
        logger.info("Cleaning complete. Saving cleaned documents...")
        
        # Save the new list of cleaned documents to the output file
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(cleaned_documents, f, indent=4, ensure_ascii=False)
            
        logger.info(f"Successfully saved cleaned documents to: {output_path}")

    except FileNotFoundError:
        logger.error(f"Error: The input file was not found at {input_path}")
    except json.JSONDecodeError:
        logger.error(f"Error: Could not decode JSON from the file {input_path}. It might be empty or malformed.")
    except Exception as e:
        logger.error(f"An unexpected error occurred: {e}")


if __name__ == "__main__":
    # Define the input and output file paths using your config file
    input_json_path = config.DATA_PROCESSED_DIR / "extracted.json"
    output_json_path = config.DATA_PROCESSED_DIR / "cleaned.json"
    
    # Run the cleaning process
    clean_extracted_documents(input_path=input_json_path, output_path=output_json_path)