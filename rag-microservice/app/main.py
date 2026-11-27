from fastapi import FastAPI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from app.api.endpoints import router

# THIS is the variable Uvicorn is looking for!
app = FastAPI(
    title="RAG Microservice API",
    description="A production-ready RAG backend for document Q&A.",
    version="1.0.0"
)

# Include the routes
app.include_router(router)

@app.get("/")
def read_root():
    return {"message": "Welcome to the RAG API. Go to /docs to test the endpoints."}