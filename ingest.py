"""
Run this in Google Colab to build (or update) a persistent Chroma vector
store from a PDF and chat with it from the command line.

SETUP (do this once per Colab session)
---------------------------------------
1. Install dependencies:
     !pip install -q -r requirements.txt

2. Get a Gemini API key from https://aistudio.google.com/apikey
   As of mid-2026, new keys look like "AQ.Ab..." (an "auth key") rather
   than the older "AIzaSy..." format — that's expected, not an error.

3. In Colab, click the key icon (Secrets) in the left sidebar, add a
   secret named GOOGLE_API_KEY with your key as the value, and toggle
   "Notebook access" on.
"""

import os

from google.colab import drive, userdata

# --- 1. Load the API key securely (never hardcode it) ---
os.environ["GOOGLE_API_KEY"] = userdata.get("GOOGLE_API_KEY")

# --- 2. Mount Google Drive ---
drive.mount("/content/drive")

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

PDF_PATH = "/content/drive/MyDrive/rag_documents/rag_file.pdf"
CHROMA_DB_DIR = "/content/drive/MyDrive/rag_documents/chroma_db"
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
            documents=chunks,
            embedding=embeddings,
            persist_directory=CHROMA_DB_DIR,
        )
    return store


def main():
    try:
        chunks = load_and_chunk(PDF_PATH)
    except FileNotFoundError:
        print(f"File not found at {PDF_PATH}. Check the path and capitalization.")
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
            print(
                "If this is an authentication error, see the README's "
                "'API key issues' section for the auth-key migration and "
                "Vertex AI fallback."
            )
            continue

        print(f"\nAnswer: {result['answer']}")
        print("\nSources:")
        for i, doc in enumerate(result.get("context", [])):
            page = doc.metadata.get("page", "N/A") if doc.metadata else "N/A"
            print(f"  [{i + 1}] page {page}: {doc.page_content[:200]}...")


if __name__ == "__main__":
    main()
