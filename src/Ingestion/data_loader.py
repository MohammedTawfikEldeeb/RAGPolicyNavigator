from pathlib import Path
import config  # Your own config.py is used
from langchain_community.document_loaders import PyMuPDFLoader
from typing import Union, List
from langchain.schema import Document
import json
import logging

# Setup basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_Documents_From_Directory(directory_path: Union[str, Path], 
                                  file_path: Union[str, Path, None] = None) -> List[Document]:
    """
    Loads all PDF documents from a directory, combines the content of each PDF 
    into a single Document object, and saves the result to one JSON file.
    """
    directory_path = Path(directory_path)

    if file_path is None:
        file_path = config.DATA_PROCESSED_DIR / "extracted.json"
    
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    documents = [] # This will hold the Document objects
    if not directory_path.exists():
        logger.warning(f"Directory {directory_path} does not exist.")
        return documents
    
    pdf_files = list(directory_path.glob("*.pdf"))
    logger.info(f"Found {len(pdf_files)} PDF files in '{directory_path}'.")

    for pdf_file in pdf_files:
        loader = PyMuPDFLoader(str(pdf_file))
        docs_per_page = loader.load()
        full_raw_text = "\n".join([doc.page_content for doc in docs_per_page])

        documents.append(
            Document(
                page_content=full_raw_text,
                metadata={"source": pdf_file.name}
            )
        )
        logger.info(f"Processed PDF: {pdf_file.name}")


    serializable_docs = [
        {"page_content": doc.page_content, "metadata": doc.metadata} 
        for doc in documents
    ]


    if serializable_docs:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_docs, f, indent=4, ensure_ascii=False)
        logger.info(f"Successfully saved content from {len(documents)} documents to {file_path}")
    
    return documents

if __name__ == "__main__":

    load_Documents_From_Directory(config.DATA_RAW_DIR)