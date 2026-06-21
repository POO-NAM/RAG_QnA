import os
import time

import streamlit as st

import rag_engine as rag

# --------------------------------------------------------------------------
# Page setup + design system
# --------------------------------------------------------------------------

st.set_page_config(page_title="RAGWise", page_icon="📚", layout="wide")

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@600;700&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }
h1, h2, h3 { font-family: 'Source Serif 4', serif; font-weight: 700; }

:root {
    --accent: #146B5C;
    --accent-soft: #E4F0EC;
    --ink: #1C1C1E;
    --surface: #FFFFFF;
    --bg-subtle: #F6F4EF;
    --border: #E4E1D9;
    --high: #1E8E5A;
    --medium: #C98A1F;
    --low: #C24444;
}

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(4px); }
    to { opacity: 1; transform: translateY(0); }
}

.metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    animation: fadeIn 0.35s ease-out;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.metric-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(20, 107, 92, 0.10);
}
.metric-card .label {
    font-size: 0.78rem;
    color: #6B6B6B;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.metric-card .value {
    font-size: 1.9rem;
    font-weight: 700;
    color: var(--ink);
    font-family: 'Source Serif 4', serif;
}

.badge {
    display: inline-block;
    padding: 0.15rem 0.6rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    animation: fadeIn 0.3s ease-out;
}
.badge-high   { background: #E3F4EA; color: var(--high); }
.badge-medium { background: #FBF0DC; color: var(--medium); }
.badge-low    { background: #FAE6E6; color: var(--low); }

.relevance-track {
    background: var(--border);
    border-radius: 999px;
    height: 6px;
    width: 100%;
    overflow: hidden;
    margin: 0.25rem 0 0.5rem 0;
}
.relevance-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.6s ease-out;
}
.fill-high   { background: var(--high); }
.fill-medium { background: var(--medium); }
.fill-low    { background: var(--low); }

.kb-empty {
    border: 1px dashed var(--border);
    border-radius: 10px;
    padding: 2.2rem;
    text-align: center;
    color: #6B6B6B;
    background: var(--bg-subtle);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# API key — read only, no input box. Set it via environment variable or
# .streamlit/secrets.toml before running.
# --------------------------------------------------------------------------

def resolve_api_key():
    try:
        key = st.secrets.get("GOOGLE_API_KEY")
    except Exception:
        key = None
    return key or os.environ.get("GOOGLE_API_KEY")


api_key = resolve_api_key()
if not api_key:
    st.error(
        "No Gemini API key found. Set it before launching the app — either:\n\n"
        "- an environment variable: `export GOOGLE_API_KEY=\"your-key\"` "
        "(macOS/Linux) or `$env:GOOGLE_API_KEY=\"your-key\"` (PowerShell), or\n"
        "- a local `.streamlit/secrets.toml` file containing "
        '`GOOGLE_API_KEY = "your-key"`, or\n'
        "- on Streamlit Community Cloud / Hugging Face Spaces: the host's "
        "Secrets panel.\n\n"
        "Then restart `streamlit run app.py`."
    )
    st.stop()
os.environ["GOOGLE_API_KEY"] = api_key


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"role", "content", "sources", "confidence_label", "confidence_class", "feedback"}
if "embeddings" not in st.session_state:
    st.session_state.embeddings = rag.get_embeddings()
if "llm" not in st.session_state:
    st.session_state.llm = rag.get_llm()
if "current_vectorstore" not in st.session_state:
    st.session_state.current_vectorstore = rag.load_existing_vectorstore(st.session_state.embeddings)
if "relevance_threshold" not in st.session_state:
    st.session_state.relevance_threshold = rag.DEFAULT_RELEVANCE_THRESHOLD


def has_kb():
    return st.session_state.current_vectorstore is not None


def stream_text(placeholder, text, delay=0.012):
    """Cheap 'typing' reveal: the full answer is already generated, this
    just displays it progressively for a more conversational feel."""
    words = text.split(" ")
    shown = ""
    for i, w in enumerate(words):
        shown += (" " if i else "") + w
        placeholder.markdown(shown)
        time.sleep(delay)
    placeholder.markdown(text)


def relevance_meter_html(score, css_class):
    pct = max(0, min(100, round(score * 100)))
    return (
        f'<div class="relevance-track">'
        f'<div class="relevance-fill fill-{css_class}" style="width:{pct}%"></div>'
        f"</div>"
    )


# --------------------------------------------------------------------------
# Sidebar — navigation + controls
# --------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## 📚 RAGWise")
    st.caption("Connected — Gemini key loaded from environment/secrets.")

    with st.expander("❓ How to use this app"):
        st.markdown(
            "1. **Add documents** — go to **📁 Documents**, upload a PDF "
            "or TXT file, and click *Process Uploaded Documents*.\n"
            "2. **Ask questions** — switch to **💬 Chat** and type a "
            "question about what you uploaded.\n"
            "3. **Ask follow-ups naturally** — the app remembers the "
            "conversation, so things like *'what about the second one?'* "
            "work without repeating context.\n"
            "4. **Check the sources** — each answer shows a relevance "
            "badge and an expandable *Sources* panel with the exact "
            "passages used. Nothing below the relevance threshold is "
            "shown or used.\n"
            "5. **Tune relevance** — if answers say *'cannot answer'* "
            "too often, lower the **Relevance threshold** slider below; "
            "raise it if sources look off-topic.\n"
            "6. **Rate answers** — 👍/👎 under each response helps track "
            "quality over time (see the **📊 Dashboard**).\n"
            "7. **Start over** — use *Clear Chat History* to reset the "
            "conversation, or *Clear Knowledge Base* to remove all "
            "documents and start fresh."
        )

    view = st.radio(
        "Navigate",
        ["💬 Chat", "📊 Dashboard", "📁 Documents"],
        key="nav",
        label_visibility="collapsed",
    )

    st.divider()
    st.session_state.relevance_threshold = st.slider(
        "Relevance threshold",
        min_value=0.0,
        max_value=1.0,
        value=st.session_state.relevance_threshold,
        step=0.05,
        help="Sources below this match score are hidden from the answer "
        "and from the Sources panel. Lower it if answers say 'cannot "
        "answer' too often; raise it if irrelevant sources show up.",
    )

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()
    if st.button("⚠️ Clear Knowledge Base", use_container_width=True):
        if has_kb():
            import shutil

            shutil.rmtree(rag.CHROMA_DB_DIR, ignore_errors=True)
            shutil.rmtree(rag.UPLOAD_DIR, ignore_errors=True)
        st.session_state.current_vectorstore = None
        st.session_state.chat_history = []
        st.rerun()


# --------------------------------------------------------------------------
# Chat view
# --------------------------------------------------------------------------

def render_chat_view():
    st.title("Chat")

    if not has_kb():
        st.markdown(
            '<div class="kb-empty">'
            "<b>No knowledge base yet — here's how to get started:</b><br><br>"
            "1. Open <b>📁 Documents</b> in the sidebar<br>"
            "2. Upload a PDF or TXT file and click <i>Process Uploaded Documents</i><br>"
            "3. Come back here and ask a question about it"
            "</div>",
            unsafe_allow_html=True,
        )
        return

    st.caption(
        "Tip: answers show a relevance badge and an expandable Sources "
        "panel. Adjust the threshold or get a refresher anytime via "
        "**❓ How to use this app** in the sidebar."
    )

    for i, turn in enumerate(st.session_state.chat_history):
        if turn["role"] == "user":
            with st.chat_message("user"):
                st.markdown(turn["content"])
        else:
            with st.chat_message("assistant"):
                st.markdown(turn["content"])

                if turn.get("confidence_label"):
                    st.markdown(
                        f'<span class="badge badge-{turn["confidence_class"]}">'
                        f'{turn["confidence_label"]} relevance</span>',
                        unsafe_allow_html=True,
                    )

                sources = turn.get("sources") or []
                if sources:
                    with st.expander(f"📎 Sources ({len(sources)})"):
                        for j, (doc, score) in enumerate(sources):
                            page = doc.metadata.get("page", "N/A") if doc.metadata else "N/A"
                            name = doc.metadata.get("source", "unknown") if doc.metadata else "unknown"
                            st.markdown(f"**{name}** — page {page}")
                            st.markdown(
                                relevance_meter_html(score, rag.confidence_label(score)[1]),
                                unsafe_allow_html=True,
                            )
                            st.caption(doc.page_content[:400] + "...")
                            if j < len(sources) - 1:
                                st.markdown("---")

                col1, col2, _ = st.columns([1, 1, 8])
                with col1:
                    if st.button("👍", key=f"up_{i}"):
                        rag.log_feedback(
                            st.session_state.chat_history[i - 1]["content"] if i > 0 else "",
                            turn["content"],
                            "up",
                        )
                        turn["feedback"] = "up"
                        st.toast("Thanks for the feedback!")
                with col2:
                    if st.button("👎", key=f"down_{i}"):
                        rag.log_feedback(
                            st.session_state.chat_history[i - 1]["content"] if i > 0 else "",
                            turn["content"],
                            "down",
                        )
                        turn["feedback"] = "down"
                        st.toast("Thanks — noted.")
                if turn.get("feedback"):
                    st.caption(f"You rated this: {'👍' if turn['feedback'] == 'up' else '👎'}")

    question = st.chat_input("Ask a question about your documents...")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = rag.answer_question(
                    st.session_state.llm,
                    st.session_state.current_vectorstore,
                    st.session_state.chat_history[:-1],
                    question,
                    threshold=st.session_state.relevance_threshold,
                )
            placeholder = st.empty()
            stream_text(placeholder, result["answer"])

            st.markdown(
                f'<span class="badge badge-{result["confidence_class"]}">'
                f'{result["confidence_label"]} relevance</span>',
                unsafe_allow_html=True,
            )

        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
                "confidence_label": result["confidence_label"],
                "confidence_class": result["confidence_class"],
                "feedback": None,
            }
        )
        st.rerun()


# --------------------------------------------------------------------------
# Dashboard view
# --------------------------------------------------------------------------

def render_dashboard_view():
    st.title("Knowledge Base Dashboard")

    stats = rag.get_kb_stats(st.session_state.current_vectorstore)
    feedback = rag.get_feedback_stats()
    questions_asked = sum(1 for t in st.session_state.chat_history if t["role"] == "user")

    cols = st.columns(4)
    metrics = [
        ("Documents", stats["total_documents"]),
        ("Chunks", stats["total_chunks"]),
        ("Questions Asked", questions_asked),
        (
            "Positive Feedback",
            f'{feedback["positive_pct"]}%' if feedback["positive_pct"] is not None else "—",
        ),
    ]
    for col, (label, value) in zip(cols, metrics):
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="label">{label}</div>'
                f'<div class="value">{value}</div></div>',
                unsafe_allow_html=True,
            )

    st.write("")
    if stats["by_document"]:
        st.subheader("Chunks per document")
        st.bar_chart(stats["by_document"])
    else:
        st.markdown(
            '<div class="kb-empty">No documents yet — add some in the '
            "📁 Documents tab.</div>",
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------
# Documents view
# --------------------------------------------------------------------------

def render_documents_view():
    st.title("Documents")

    with st.expander("➕ Add documents", expanded=not has_kb()):
        uploaded_files = st.file_uploader(
            "Select PDF or TXT files",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            key="file_uploader",
        )
        if st.button("Process Uploaded Documents", disabled=not uploaded_files):
            progress = st.progress(0, text="Starting...")
            store, messages = rag.process_uploaded_files(
                uploaded_files, st.session_state.embeddings, st.session_state.current_vectorstore
            )
            progress.progress(100, text="Done")
            st.session_state.current_vectorstore = store
            for level, text in messages:
                getattr(st, level)(text)
            if store is not None:
                st.balloons()
            st.rerun()

    st.subheader("Knowledge base contents")
    docs = rag.list_documents(st.session_state.current_vectorstore)
    if not docs:
        st.markdown(
            '<div class="kb-empty">No documents in the knowledge base yet.</div>',
            unsafe_allow_html=True,
        )
        return

    for doc in docs:
        with st.container(border=True):
            col1, col2 = st.columns([5, 1])
            with col1:
                st.markdown(f"**{doc['name']}** &nbsp;·&nbsp; {doc['chunks']} chunk(s)")
            with col2:
                if st.button("Remove", key=f"remove_{doc['name']}"):
                    ok, err = rag.remove_document(st.session_state.current_vectorstore, doc["name"])
                    if ok:
                        st.toast(f"Removed {doc['name']}")
                    else:
                        st.error(f"Couldn't remove {doc['name']}: {err}")
                    st.rerun()

            with st.expander("Preview"):
                if doc["path"] is None:
                    st.caption("Original file no longer available on disk for preview.")
                else:
                    ext = os.path.splitext(doc["name"])[1].lower()
                    with open(doc["path"], "rb") as f:
                        file_bytes = f.read()
                    st.download_button(
                        "⬇️ Download original",
                        data=file_bytes,
                        file_name=doc["name"],
                        key=f"dl_{doc['name']}",
                    )
                    if ext == ".txt":
                        st.text_area(
                            "Content",
                            file_bytes.decode("utf-8", errors="replace")[:3000],
                            height=200,
                            key=f"txt_{doc['name']}",
                        )
                    elif ext == ".pdf":
                        show_embed = st.checkbox(
                            "Show embedded preview (may not render in all browsers)",
                            key=f"embed_{doc['name']}",
                        )
                        if show_embed:
                            try:
                                import base64

                                b64 = base64.b64encode(file_bytes).decode()
                                st.markdown(
                                    f'<iframe src="data:application/pdf;base64,{b64}" '
                                    f'width="100%" height="450"></iframe>',
                                    unsafe_allow_html=True,
                                )
                            except Exception as e:
                                st.caption(f"Couldn't render preview: {e}")


# --------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------

if view == "💬 Chat":
    render_chat_view()
elif view == "📊 Dashboard":
    render_dashboard_view()
else:
    render_documents_view()
