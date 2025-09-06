from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq.chat_models import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
import config
from Retrival.hyprid_retriever import get_hybrid_retriever
import logging

logger = logging.getLogger(__name__)


def generation_chain():
    """Create a retrieval chain for question-answering."""
    try:
        # llm = ChatGroq(
        #     api_key= config.GROQ_API_KEY,
        #     model = "qwen/qwen3-32b"
        #     )
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=config.GOOGLE_API_KEY)
    except Exception as e:
        logger.error(f"Error loading Groq model: {e}")
        return None
           

    hybrid_retriever = get_hybrid_retriever(weights=[0.4, 0.6])

    system_prompt = """
    You are an expert assistant for the Data Policies and Procedures Manual.
    Your task is to answer questions accurately and completely based ONLY on the provided context.

    Guidelines:
    - **Always provide a clear, structured, and complete answer.**
    - **Cover every relevant detail from the context that answers the question.**
    - If multiple points are relevant, present them as bullet points or numbered steps.
    - **Do not add or assume information** that is not present in the context.
    - If the context partially answers the question, explicitly indicate which parts are missing or unavailable.
    - If the context does not contain the answer at all, explicitly respond with:
    "The information is not available in the provided context."
    - Keep the answer concise and focused. Avoid repeating irrelevant context.
    - Ensure key terms and facts from the context are included in the answer to maximize correctness.

    Use the following context to answer the question:
    {context}
    """



    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )
    question_answer_chain = create_stuff_documents_chain(
        llm=llm,
        prompt=prompt,
    )

    chain = create_retrieval_chain(
        hybrid_retriever,
        question_answer_chain
    )

    return chain

if __name__ == "__main__":
    chain = generation_chain()
    question = "What is the difference between a soft credit and a hard credit?"
    result = chain.invoke({"input": question })
    print(result["answer"])