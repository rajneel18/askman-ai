import os
import logging
from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

logging.getLogger("grpc").setLevel(logging.ERROR)

PROMPT_TEMPLATE = """
You are an assistant that refers to man pages and answers questions by referring to man pages.
Answer the question as accurately as possible based on the provided context.
If the answer is not available in the context, say: "The answer is not available in the provided documents but from what I know: ".
Then, refer to the documents and answer based on that data and your own knowledge.
Keep the answer short and on-point unless asked for more detail.

Context:
{context}

Question:
{question}

Answer:
"""


def get_conversational_chain():
    """Return a Runnable sequence with Gemini 2.5 Flash Lite."""
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        raise ValueError("GOOGLE_API_KEY is not set in your environment.")

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        temperature=0.3,
        google_api_key=google_api_key,
    )

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=PROMPT_TEMPLATE,
    )

    return prompt | model
