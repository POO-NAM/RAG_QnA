"""
Local (non-Colab) version of ingest.py. Run from a terminal:

    python ingest_local.py /path/to/your/file.pdf

Reads GOOGLE_API_KEY from the environment if set, otherwise prompts for
it securely (input is hidden, nothing is written to disk).
"""

import getpass
import os
import sys

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

CHROMA_DB_DIR = "./chroma_db"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "gemini-2.5-flash"

PROMPT = PromptTemplate.from_template(
    "Based on the following context, answer the question. "
    "If the answer is not present in the context, say you cannot "
    "answer based on the provided document. You may rephrase or "
    "summarize in your own words while staying factually accurate.\n\n"
    "Context:\n{context}\n\nQuestion: {input}\nAnswer:"
)


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


def build_rag_chain(retriever, llm):
    """LCEL chain: returns {'answer': str, 'context': list[Document]}."""
    return RunnableParallel(
        {"context": retriever, "input": RunnablePassthrough()}
    ).assign(
        answer=(
            {
                "context": lambda x: format_docs(x["context"]),
                "input": lambda x: x["input"],
            }
            | PROMPT
            | llm
            | StrOutputParser()
        )
    )


def get_api_key():
    key = os.environ.get("GOOGLE_API_KEY")
    if not key:
        key = getpass.getpass("Paste your Gemini API key: ")
    os.environ["GOOGLE_API_KEY"] = key
    return key


def load_and_chunk(pdf_path):
    print(f"Loading document from: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages.")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks.")
    return chunks


def build_or_load_vectorstore(chunks, embeddings):
    os.makedirs(CHROMA_DB_DIR, exist_ok=True)
    if os.path.exists(CHROMA_DB_DIR) and os.listdir(CHROMA_DB_DIR):
        print("Existing Chroma DB found — loading and updating it.")
        store = Chroma(persist_directory=CHROMA_DB_DIR, embedding_function=embeddings)
        if chunks:
            store.add_documents(chunks)
    else:
        print("No existing DB found — creating a new one.")
        store = Chroma.from_documents(
            documents=chunks, embedding=embeddings, persist_directory=CHROMA_DB_DIR
        )
    return store


def main():
    if len(sys.argv) < 2:
        print("Usage: python ingest_local.py /path/to/file.pdf")
        return
    pdf_path = sys.argv[1]

    get_api_key()

    try:
        chunks = load_and_chunk(pdf_path)
    except FileNotFoundError:
        print(f"File not found at {pdf_path}.")
        return
    except Exception as e:
        print(f"Could not load/split the PDF: {e}")
        return

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    vectorstore = build_or_load_vectorstore(chunks, embeddings)
    print("Vector store ready.")

    llm = ChatGoogleGenerativeAI(model=LLM_MODEL_NAME, temperature=0.5)
    rag_chain = build_rag_chain(vectorstore.as_retriever(), llm)

    print("\nReady. Type a question, or 'exit' to quit.")
    while True:
        query = input("\nYour question: ").strip()
        if query.lower() == "exit":
            break
        if not query:
            continue
        try:
            result = rag_chain.invoke(query)
        except Exception as e:
            print(f"Error generating answer: {e}")
            continue
        print(f"\nAnswer: {result['answer']}")
        print("\nSources:")
        for i, doc in enumerate(result.get("context", [])):
            page = doc.metadata.get("page", "N/A") if doc.metadata else "N/A"
            print(f"  [{i + 1}] page {page}: {doc.page_content[:200]}...")


if __name__ == "__main__":
    main()
