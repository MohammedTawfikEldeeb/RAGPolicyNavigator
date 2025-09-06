from langchain.embeddings import HuggingFaceEmbeddings

def load_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> HuggingFaceEmbeddings:
    """Loads a HuggingFace embedding model."""
    return HuggingFaceEmbeddings(model_name=model_name)