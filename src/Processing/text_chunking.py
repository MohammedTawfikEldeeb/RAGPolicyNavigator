import re
import json
from pathlib import Path
from typing import List, Union
from langchain.schema import Document
import logging
import config  # Your config.py is used for titles

# --- Setup basic logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_chunks(input_path: Union[str, Path], output_path: Union[str, Path]):
    """
    Reads a JSON file containing cleaned documents, splits them into semantic chunks
    based on titles, and saves the result to a new JSON file.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    main_section_titles = config.MAIN_SECTION_TITLES
    subsection_titles = config.SUBSECTION_TITLES
    all_titles = main_section_titles + subsection_titles

   
    split_pattern = r'(\n\s*(?:' + '|'.join(re.escape(title) for title in sorted(all_titles, key=len, reverse=True)) + r')\s*\n)'
    
    try:
        logger.info(f"Attempting to read documents from: {input_path}")
        with open(input_path, 'r', encoding='utf-8') as f:
            documents_data = json.load(f)
        logger.info(f"Successfully loaded {len(documents_data)} document(s).")

        all_chunks = []
        for doc_data in documents_data:
            text_content = doc_data.get("page_content", "")
            original_metadata = doc_data.get("metadata", {})

            if not text_content:
                continue

            parts = re.split(split_pattern, text_content, flags=re.IGNORECASE)
            
            current_main_section = "Introduction"  
            
            intro_content = parts[0].strip()
            if intro_content:
                all_chunks.append(Document(
                    page_content=intro_content,
                    metadata={
                        "main_section": current_main_section, 
                        "subsection": "Introduction",
                        "source": original_metadata.get("source") 
                    }
                ))
            
            for i in range(1, len(parts), 2):
                title = parts[i].strip()
                content = parts[i+1].strip()
                
                normalized_title = title.title()
                if normalized_title in main_section_titles or title.upper() in main_section_titles:
                    current_main_section = title
                
                full_content = f"{title}\n\n{content}"
                
                all_chunks.append(Document(
                    page_content=full_content,
                    metadata={
                        "main_section": current_main_section, 
                        "subsection": title,
                        "source": original_metadata.get("source")
                    }
                ))

        logger.info(f"Generated a total of {len(all_chunks)} chunks.")

        serializable_chunks = [
            {"page_content": doc.page_content, "metadata": doc.metadata}
            for doc in all_chunks
        ]

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_chunks, f, indent=4, ensure_ascii=False)
        
        logger.info(f"Successfully saved chunks to: {output_path}")

    except FileNotFoundError:
        logger.error(f"Error: The input file was not found at {input_path}")
    except Exception as e:
        logger.error(f"An unexpected error occurred: {e}")


if __name__ == "__main__":

    input_json_path = config.DATA_PROCESSED_DIR / "cleaned.json"
    output_json_path = config.DATA_PROCESSED_DIR / "chunks.json"
    
    create_chunks(input_path=input_json_path, output_path=output_json_path)