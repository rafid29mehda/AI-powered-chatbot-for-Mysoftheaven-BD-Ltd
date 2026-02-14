import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
KNOWLEDGE_BASE_PATH = DATA_DIR / "mysoftheaven_knowledge_base.md"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

TOP_K = 4                          
SIMILARITY_THRESHOLD = 0.3         

CHUNK_SIZE = 2000                  
CHUNK_OVERLAP = 200                

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "llama-3.3-70b-versatile")
LLM_TEMPERATURE = 0.1             
LLM_MAX_TOKENS = 1024             

MAX_CONVERSATION_HISTORY = 10      
SESSION_TIMEOUT_MINUTES = 30       

HOST = "0.0.0.0"
PORT = 8000
CORS_ORIGINS = ["*"]              

FALLBACK_RESPONSE = (
    "I'm sorry, I don't have enough information in our company documents to answer "
    "that question accurately. I can only answer questions about Mysoft Heaven (BD) Ltd., "
    "including our services, projects, clients, technology stack, and company information. "
    "For further assistance, please contact us at info@mysoftheaven.com or call +880-2-55058040."
)
