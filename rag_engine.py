"""
Core RAG logic: vector store management, document ingestion, conversational
retrieval + generation, and lightweight feedback logging. Kept separate
from app.py so the Streamlit UI code stays focused on presentation.
"""

import csv
import os
import tempfile
from datetime import datetime

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI


def _default_data_dir():
    """Where chroma_db/uploaded_docs/feedback_log.csv live.

    Defaults to the OS temp directory rather than a path relative to the
    project folder. On Streamlit Community Cloud, the app runs from a
    git-synced mount (/mount/src/<repo>) that doesn't support the file
    locking SQLite needs — writing a Chroma DB there fails with
    "attempt to write a readonly database" (SQLite error 1032,
    SQLITE_READONLY_DBMOVED) even though plain file writes succeed there.
    /tmp (or its OS equivalent) is guaranteed to be a normal local disk
    everywhere this runs: Streamlit Cloud, Colab, and local machines.

    Set RAG_DATA_DIR to override this — e.g. to a fixed local folder for
    persistence across runs on your own machine, or a Google Drive path
    in Colab.
    """
    return os.environ.get("RAG_DATA_DIR") or os.path.join(tempfile.gettempdir(), "ragwise_data")


DATA_DIR = _default_data_dir()
CHROMA_DB_DIR = os.path.join(DATA_DIR, "chroma_db")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploaded_docs")
FEEDBACK_LOG = os.path.join(DATA_DIR, "feedback_log.csv")

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "gemini-2.5-flash"
LLM_TEMPERATURE = 0.5

DEFAULT_RETRIEVAL_K = 6
DEFAULT_RELEVANCE_THRESHOLD = 0.5  # 0..1, higher = stricter

ANSWER_PROMPT = (
    "You are a helpful assistant answering questions using only the "
    "provided document excerpts. If the excerpts don't contain the "
    "answer, say you cannot answer based on the provided documents — "
    "don't guess. You may rephrase or summarize in your own words while "
    "staying factually accurate. Use the conversation so far for context "
    "on follow-up questions.\n\n"
    "Conversation so far:\n{history}\n\n"
    "Document excerpts:\n{context}\n\n"
    "Question: {question}\nAnswer:"
)

CONDENSE_PROMPT = (
    "Given the conversation history and a follow-up question, rewrite "
    "the follow-up question as a standalone question that includes any "
    "necessary context from the history. If it's already standalone, "
    "return it unchanged. Reply with only the rewritten question, "
    "nothing else.\n\nHistory:\n{history}\n\nFollow-up question: "
    "{question}\n\nStandalone question:"
)


# --------------------------------------------------------------------------
# Model / store setup
# --------------------------------------------------------------------------

def get_llm():
    return ChatGoogleGenerativeAI(model=LLM_MODEL_NAME, temperature=LLM_TEMPERATURE)


def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def load_existing_vectorstore(embeddings):
    if os.path.exists(CHROMA_DB_DIR) and os.listdir(CHROMA_DB_DIR):
        return Chroma(persist_directory=CHROMA_DB_DIR, embedding_function=embeddings)
    return None


# --------------------------------------------------------------------------
# Document ingestion
# --------------------------------------------------------------------------

def process_uploaded_files(uploaded_files, embeddings, existing_store=None):
    """Persists uploads to UPLOAD_DIR, chunks them, and adds them to (or
    creates) the vector store. Files are kept on disk afterward so the
    Documents panel can preview/download them later.

    Returns (vectorstore, messages) where messages is a list of
    (level, text) tuples for the UI to display.
    """
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    messages = []
    all_documents = []

    for uploaded_file in uploaded_files:
        ext = os.path.splitext(uploaded_file.name)[1].lower()
        dest_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
        with open(dest_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        if ext == ".pdf":
            loader = PyPDFLoader(dest_path)
        elif ext == ".txt":
            loader = TextLoader(dest_path)
        else:
            messages.append(("warning", f"Skipped unsupported file type: {ext}"))
            continue

        try:
            docs = loader.load()
            if docs:
                # Tag chunks with the human-readable filename (not the local
                # disk path) so the dashboard/document list can group by it.
                for d in docs:
                    d.metadata["source"] = uploaded_file.name
                all_documents.extend(docs)
                messages.append(
                    ("success", f"Loaded {len(docs)} page(s) from {uploaded_file.name}")
                )
            else:
                messages.append(("warning", f"No readable text in {uploaded_file.name}"))
        except Exception as e:
            messages.append(("error", f"Error processing {uploaded_file.name}: {e}"))

    if not all_documents:
        return existing_store, messages

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(all_documents)
    if not chunks:
        messages.append(("error", "No chunks could be generated from these documents."))
        return existing_store, messages

    os.makedirs(CHROMA_DB_DIR, exist_ok=True)
    if existing_store is not None:
        existing_store.add_documents(chunks)
        messages.append(("success", f"Added {len(chunks)} chunks to the knowledge base."))
        return existing_store, messages

    store = Chroma.from_documents(
        documents=chunks, embedding=embeddings, persist_directory=CHROMA_DB_DIR
    )
    messages.append(("success", f"Created knowledge base with {len(chunks)} chunks."))
    return store, messages


def get_kb_stats(vectorstore):
    """Returns {total_chunks, total_documents, by_document: {name: count}}."""
    if vectorstore is None:
        return {"total_chunks": 0, "total_documents": 0, "by_document": {}}
    try:
        data = vectorstore.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []
    except Exception:
        metadatas = []

    by_document = {}
    for m in metadatas:
        src = (m or {}).get("source", "unknown")
        by_document[src] = by_document.get(src, 0) + 1

    return {
        "total_chunks": len(metadatas),
        "total_documents": len(by_document),
        "by_document": by_document,
    }


def list_documents(vectorstore):
    """Returns [{"name", "chunks", "path"}] for each ingested document,
    sorted alphabetically. 'path' is None if the original file is no
    longer on disk (e.g. moved between machines)."""
    stats = get_kb_stats(vectorstore)
    docs = []
    for name, count in stats["by_document"].items():
        path = os.path.join(UPLOAD_DIR, name)
        docs.append({"name": name, "chunks": count, "path": path if os.path.exists(path) else None})
    return sorted(docs, key=lambda d: d["name"].lower())


def remove_document(vectorstore, filename):
    """Deletes every chunk belonging to one document, plus its file on disk.

    Uses vectorstore._collection (the underlying chromadb Collection)
    directly, since langchain_chroma.Chroma doesn't expose a public
    delete-by-metadata-filter method. This is a private attribute, so a
    future langchain_chroma release could rename/remove it.
    """
    try:
        vectorstore._collection.delete(where={"source": filename})
        path = os.path.join(UPLOAD_DIR, filename)
        if os.path.exists(path):
            os.remove(path)
        return True, None
    except Exception as e:
        return False, str(e)


# --------------------------------------------------------------------------
# Conversational retrieval + generation
# --------------------------------------------------------------------------

def _format_history(history, max_turns=4):
    if not history:
        return "(no previous turns)"
    recent = history[-max_turns:]
    lines = [f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content']}" for t in recent]
    return "\n".join(lines)


def condense_question(llm, history, question):
    """Rewrites a follow-up question into a standalone one using chat
    history, so retrieval works correctly for things like 'what about
    page 3?' that only make sense with prior context."""
    if not history:
        return question
    prompt = CONDENSE_PROMPT.format(history=_format_history(history), question=question)
    try:
        response = llm.invoke(prompt)
        condensed = (response.content or "").strip()
        return condensed if condensed else question
    except Exception:
        return question


def retrieve_relevant(vectorstore, query, k=DEFAULT_RETRIEVAL_K, threshold=DEFAULT_RELEVANCE_THRESHOLD):
    """Returns [(Document, relevance_score 0..1)], filtered to those at or
    above `threshold`. Falls back to the single best match if nothing
    clears the bar, so a slightly-too-strict threshold doesn't produce a
    silently empty answer.

    Note: this uses similarity_search_with_score (raw distance) and
    converts it with 1/(1+distance) rather than Chroma's built-in
    similarity_search_with_relevance_scores, because that helper can raise
    if the collection's distance metric doesn't match what it expects.
    This conversion is a reasonable heuristic, not a calibrated
    probability — treat the resulting label (High/Medium/Low) as a rough
    guide, not a precise number.
    """
    results = vectorstore.similarity_search_with_score(query, k=k)
    scored = [(doc, 1.0 / (1.0 + max(distance, 0.0))) for doc, distance in results]
    relevant = [(doc, score) for doc, score in scored if score >= threshold]
    if not relevant and scored:
        relevant = [scored[0]]
    return relevant


def confidence_label(score):
    if score >= 0.75:
        return "High", "high"
    if score >= 0.5:
        return "Medium", "medium"
    return "Low", "low"


def answer_question(llm, vectorstore, history, question, k=DEFAULT_RETRIEVAL_K, threshold=DEFAULT_RELEVANCE_THRESHOLD):
    """Runs one full conversational RAG turn.

    Returns: {answer, sources: [(Document, score)], confidence_score,
    confidence_label, confidence_class}
    """
    standalone_question = condense_question(llm, history, question)
    relevant = retrieve_relevant(vectorstore, standalone_question, k=k, threshold=threshold)

    if not relevant:
        return {
            "answer": "I couldn't find anything relevant to that in the knowledge base.",
            "sources": [],
            "confidence_score": 0.0,
            "confidence_label": "Low",
            "confidence_class": "low",
        }

    context = "\n\n".join(doc.page_content for doc, _ in relevant)
    prompt = ANSWER_PROMPT.format(
        history=_format_history(history), context=context, question=question
    )
    response = llm.invoke(prompt)
    answer = response.content

    top_score = max(score for _, score in relevant)
    label, css_class = confidence_label(top_score)

    return {
        "answer": answer,
        "sources": relevant,
        "confidence_score": top_score,
        "confidence_label": label,
        "confidence_class": css_class,
    }


# --------------------------------------------------------------------------
# Feedback logging
# --------------------------------------------------------------------------

def log_feedback(question, answer, rating):
    """Appends a thumbs-up/down record to a local CSV. Best-effort: a
    logging failure shouldn't break the chat experience."""
    try:
        file_exists = os.path.exists(FEEDBACK_LOG)
        with open(FEEDBACK_LOG, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "question", "answer_snippet", "rating"])
            writer.writerow(
                [datetime.now().isoformat(timespec="seconds"), question, answer[:200], rating]
            )
        return True
    except Exception:
        return False


def get_feedback_stats():
    if not os.path.exists(FEEDBACK_LOG):
        return {"total": 0, "positive": 0, "positive_pct": None}
    total = 0
    positive = 0
    try:
        with open(FEEDBACK_LOG, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                total += 1
                if row.get("rating") == "up":
                    positive += 1
    except Exception:
        return {"total": 0, "positive": 0, "positive_pct": None}
    pct = round(100 * positive / total) if total else None
    return {"total": total, "positive": positive, "positive_pct": pct}
