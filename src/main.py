import argparse
import os
from dotenv import load_dotenv
from database import create_vector_store, load_vector_store, embed_query_local
from llm import get_conversational_chain

import logging
logging.getLogger('grpc').setLevel(logging.ERROR)

load_dotenv()

DEFAULT_DB_PATH = "data/faiss_index"
DEFAULT_DOCS_PATH = "data/man-txt"


def handle_create_db(args):
    print("Creating vector store...")
    create_vector_store(args.docs_path, args.db_path)
    print("Vector store created at:", args.db_path)


def handle_question(question, db_path):
    vector_store = load_vector_store(db_path)
    if not vector_store:
        print("Error: Could not load vector store. Run `create-db` first.")
        return

    q_emb = embed_query_local(question)
    docs = vector_store.similarity_search(q_emb, top_k=3)

    if not docs:
        print("No relevant documents found.")
        return

    context = "\n\n".join([f"{doc['source']}:\n{doc['text']}" for doc in docs])

    try:
        chain = get_conversational_chain()
        response = chain.invoke({"context": context, "question": question})
        print("\n--- Answer ---\n")
        print(response.content)
    except Exception as e:
        print("Error running LLM:", e)


def main():
    parser = argparse.ArgumentParser(
        description="Ask questions to your local man page database with LangChain + Gemini."
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "question",
        nargs="?",
        help="The question to ask. Omit if using --create-db."
    )
    group.add_argument(
        "--create-db",
        action="store_true",
        help="Create the vector store from man pages."
    )

    parser.add_argument(
        "--docs-path",
        default=DEFAULT_DOCS_PATH,
        help="Path to man page text files."
    )
    parser.add_argument(
        "--db-path",
        default=DEFAULT_DB_PATH,
        help="Path to the vector store."
    )

    args = parser.parse_args()

    if args.create_db:
        handle_create_db(args)
    elif args.question:
        handle_question(args.question, args.db_path)
    else:
        parser.print_help()


if __name__ == "__main__":
    if not os.getenv("GOOGLE_API_KEY"):
        print("Error: GOOGLE_API_KEY environment variable not set in .env")
    else:
        main()
