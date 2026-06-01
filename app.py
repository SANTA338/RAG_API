from fastapi import FastAPI
from pydantic import BaseModel

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from google import genai

# Gemini Client
client = genai.Client(
    api_key="AQ.Ab8RN6JMcecLCcPr4m7t7qC5fGCaody5-RDAP9Mzh3Vr8fSKUQ"
)

# FastAPI App
app = FastAPI()

# Embedding Model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load ChromaDB
db = Chroma(
    persist_directory="db",
    embedding_function=embeddings
)

# Request Model
class QueryRequest(BaseModel):
    question: str

# Home Route
@app.get("/")
def home():
    return {"message": "RAG + Gemini API Running"}

# Ask Route
@app.post("/ask")
def ask_question(request: QueryRequest):

    # Retrieve relevant chunks
    docs = db.similarity_search(
        request.question,
        k=3
    )

    # Build context
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    # Prompt
    prompt = f"""
You are a helpful medical assistant.

Answer the user's question using only the context below.

Context:
{context}

Question:
{request.question}
"""

    # Gemini Response
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    # Return Result
    return {
        "question": request.question,
        "answer": response.text,
        "sources": [
            {
                "page": doc.metadata.get("page"),
                "source": doc.metadata.get("source")
            }
            for doc in docs
        ]
    }