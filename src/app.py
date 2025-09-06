from schema import QueryRequest  , QueryResponse
from Generation.generation import generation_chain
from fastapi import FastAPI
from langchain.embeddings import HuggingFaceEmbeddings

app = FastAPI(title="RAG API")

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

@app.post("/query")
def query(request: QueryRequest) -> QueryResponse:
    """\n"""
    query = request.query
    chain = generation_chain()
    response = chain.invoke({"input": query})
    return QueryResponse(answer=response["answer"])