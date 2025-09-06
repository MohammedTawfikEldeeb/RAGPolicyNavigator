<<<<<<< HEAD
# Knowledge Management System (KMS)

A cutting-edge Retrieval-Augmented Generation (RAG) system designed to transform company documentation into an intelligent knowledge base for answering internal questions with precision and context.

## Project Overview

The Knowledge Management System (KMS) is an advanced RAG-powered solution that converts unstructured company documents into a searchable knowledge base. By combining state-of-the-art embedding models with hybrid retrieval techniques, KMS enables employees to quickly find accurate answers to their questions without manually sifting through extensive documentation.

Built with modularity and scalability in mind, this system leverages the latest advancements in natural language processing to deliver relevant, context-aware responses while maintaining strict adherence to the source material.

## Steps & Workflow

### Data Processing Pipeline
1. **Document Ingestion**: Raw documents (PDF, TXT) are ingested from the `data/raw/` directory using PyMuPDF
2. **Text Cleaning & Preprocessing**: Extracted text undergoes comprehensive cleaning to remove noise and standardize formatting
3. **Intelligent Chunking**: Content is segmented into semantically meaningful chunks based on document structure
4. **Vector Embedding Generation**: Each chunk is encoded using sentence-transformers for dense vector representations
5. **Index Building**: Embedded vectors are stored in Qdrant vector database for efficient similarity search

### Retriever Architecture
- **Hybrid Search Implementation**: Combines lexical (BM25) and semantic (vector) search for superior retrieval accuracy
- **Weighted Fusion**: Configurable weighting between BM25 (40%) and Qdrant semantic search (60%) for optimal results
- **Multiple Evaluation Metrics**: Context precision, context recall, faithfulness, and answer correctness metrics were systematically tested
- **Best Configuration Selection**: Semantic retriever achieved the highest scores in evaluation

### Generation Enhancement
- **Prompt Engineering**: System prompt optimized to ensure answers are derived exclusively from provided context
- **Response Quality Refinement**: Iterative prompt improvements to increase accuracy and reduce hallucinations
- **Model Selection**: Google Gemini 1.5 Pro configured for optimal balance of performance and cost

## How to Run the Project

This project uses `uv` for fast and reliable dependency management:

```bash
# 1. Create and sync environment
uv sync

# 2. Activate environment
source .venv/bin/activate   # Linux/Mac
.venv\Scripts\activate      # Windows

# 3. Start Qdrant vector database
docker run -p 6333:6333 qdrant/qdrant

# 4. Set API keys (choose one)
export GOOGLE_API_KEY="your-google-api-key"
# OR
export GROQ_API_KEY="your-groq-api-key"

# 5. Add your documents
# Place PDF or TXT files in the data/raw/ directory

# 6. Process documents and build the knowledge index
python src/Ingestion/data_loader.py    # Extract text from PDFs
python src/Processing/text_cleaner.py  # Clean extracted text
python src/Processing/text_chunking.py # Create semantic chunks
python src/VectorStore/vector_store.py # Build and store vector index

# 7. Start the API server
uvicorn src.app:app --host 0.0.0.0 --port 8000

# 8. Ask questions via API
curl -X POST "http://localhost:8000/query" \
     -H "Content-Type: application/json" \
     -d '{"query": "What are the key procedures for gift processing?"}'
```

## Evaluation Results

The system was rigorously tested using Ragas evaluation framework:

### Retrieval Performance
```
BM25 Retriever:
- Context Precision: 0.7250
- Context Recall: 0.8500

Semantic Retriever:
- Context Precision: 0.9600
- Context Recall: 0.9750

Hybrid Retrievers:
- BM25 0.3 + Semantic 0.7: Context Precision: 0.8821, Context Recall: 1.0000
- BM25 0.4 + Semantic 0.6: Context Precision: 0.8821, Context Recall: 1.0000
- BM25 0.5 + Semantic 0.5: Context Precision: 0.8598, Context Recall: 1.0000
```

### 🌟 Generation Quality - IMPROVED! 🌟
```
Full RAG Pipeline - BEFORE:
- Faithfulness: 0.9500
- Answer Relevancy: 0.6392
- Context Recall: 0.9750
- Context Precision: 0.8433
- Answer Correctness: 0.7618

Full RAG Pipeline - AFTER (Latest Results):
- Faithfulness: 1.0000 ✅
- Answer Relevancy: 0.9071 📈 (+42.3%)
- Context Recall: 1.0000 ✅
- Context Precision: 0.8821 📈 (+4.6%)
- Answer Correctness: 0.8032 📈 (+5.4%)
```

### 💡 Key Improvements & Solutions

We've significantly enhanced our system's performance through targeted improvements:

#### 🔍 Increased Answer Correctness (↑ 5.4%)
- Enhanced the prompt to focus on extracting key terms and facts from context
- Added explicit instructions to avoid assumptions or hallucinations
- Improved context utilization by structuring responses more effectively

#### 🛡️ Ensured Perfect Faithfulness (1.0000)
- Strengthened prompt constraints to only use provided context
- Added explicit warnings against adding external information
- Implemented clearer guidelines for handling incomplete context

#### 🎯 Improved Answer Relevancy (↑ 42.3%!)
- Refined system prompt to focus on structured, complete answers
- Added guidelines for presenting multiple points as bullet points or numbered steps
- Optimized response format to directly address the question without irrelevant information

The semantic retriever achieved the highest individual scores, demonstrating excellent precision and recall for document retrieval.

## Key Features

- **Multi-Model Support**: Compatible with Google Gemini and Groq LLMs
- **Modular Architecture**: Clean separation of concerns for easy maintenance
- **Comprehensive Evaluation**: Built-in metrics for continuous improvement
- **Production Ready**: FastAPI interface with proper error handling
- **Student-Friendly Code**: Well-documented and readable implementation

## Project Structure

```
KMS/
├── data/
│   ├── raw/               # Source documents (PDF, TXT)
│   └── processed/         # Intermediate processing files
├── src/
│   ├── Ingestion/         # Document loading and parsing
│   ├── Processing/        # Text cleaning and chunking
│   ├── VectorStore/       # Embedding generation and storage
│   ├── Retrival/          # BM25, semantic, and hybrid retrievers
│   ├── Generation/        # RAG chain and prompt engineering
│   ├── Evaluation/        # Retrieval and generation metrics
│   ├── app.py             # FastAPI application
│   ├── config.py          # Configuration settings
│   └── schema.py          # API request/response schemas
└── requirements.txt       # Python dependencies
```

## Technologies Used

- **Core**: Python 3.12+, FastAPI, LangChain
- **Embeddings**: Sentence Transformers (all-MiniLM-L6-v2)
- **Vector Store**: Qdrant
- **Retrieval**: BM25 + Hybrid Search
- **LLMs**: Google Gemini / Groq
- **Evaluation**: Ragas framework
- **Document Processing**: PyMuPDF, Unstructured

## Development

### Testing Components

```bash
# Run retrieval evaluation
python src/Evaluation/Retrival_eval/retrival_eval.py

# Run generation evaluation
python src/Evaluation/Generation_eval/generation_eval.py
```

### Extending Functionality

1. Add new retrieval methods in `src/Retrival/`
2. Modify prompts in `src/Generation/generation.py`
3. Adjust chunking strategy in `src/Processing/text_chunking.py`
4. Update configuration in `src/config.py`

## License

This project is for educational and demonstration purposes.
