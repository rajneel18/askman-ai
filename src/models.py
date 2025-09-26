import os
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

# Import the prompt template from the llm module
from llm import PROMPT_TEMPLATE

# --- Model Configuration ---
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "gemini-2.5-flash-lite"

# Using lru_cache is a simple and effective way to ensure the model is loaded only once.
@lru_cache(maxsize=None)
def get_embedding_model():
    """Loads and returns the SentenceTransformer model (cached)."""
    print("Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    model.max_seq_length = 512
    return model

@lru_cache(maxsize=None)
def get_conversational_chain():
    """Loads and returns the LangChain conversational chain (cached)."""
    print("Loading LLM chain...")
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        raise ValueError("GOOGLE_API_KEY is not set in your environment.")

    model = ChatGoogleGenerativeAI(
        model=LLM_MODEL_NAME,
        temperature=0.3,
        google_api_key=google_api_key,
    )

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=PROMPT_TEMPLATE,
    )

    return prompt | model