# Personal RAG Assistant — Full Setup, Run & Deploy Guide

Four files:

- `ingest.py` — Colab-only ingestion script (uses Google Drive + Colab Secrets).
- `ingest_local.py` — same thing, runs anywhere (PyCharm, terminal, etc).
- `app.py` — the Streamlit web app, portable to Colab, PyCharm, or a host.
- `requirements.txt` — current, loosely-pinned dependencies.

## 0. Before anything else: rotate your keys

Earlier versions of this code had a Gemini API key and an ngrok token
hardcoded in plaintext. Revoke and regenerate both now:

- Gemini keys: https://aistudio.google.com/apikey
- ngrok tokens: https://dashboard.ngrok.com/tunnels/authtokens

None of the scripts here contain a key. You'll supply it via a secrets
manager, an environment variable, or a password-masked prompt.

## About the "AQ." key (read this if your key isn't `AIzaSy...`)

This is expected, not a mistake. Per Google's own documentation, the
Gemini API now issues two key types: "Standard" keys (the old
`AIzaSy...` format, tied to a project) and "Auth" keys (the new
`AQ...` format, bound to a service account for tighter security). As of
this rollout, AI Studio issues only auth keys for newly created keys,
unrestricted standard keys stopped working June 19, 2026, and **all**
standard keys stop working in September 2026. So `AQ.Ab...` is the
current, correct key format — keep using it.

The rough edge: this migration has live bugs. Plenty of recent reports
(this week's Google AI Developer Forum threads) describe `AQ.` keys
throwing errors like "Multiple authentication credentials received",
`401`, or `ACCESS_TOKEN_TYPE_UNSUPPORTED" — sometimes even via raw
`curl`, no library involved. If you hit one of these:

1. **Make sure you're on current dependencies.** The `requirements.txt`
   here was updated to pull current `langchain-google-genai` (4.x),
   which talks to Gemini through Google's newer consolidated SDK. An
   older pinned version (anything from 2024/early 2025) likely predates
   auth keys entirely and is a common cause of exactly this failure.
2. **If it still fails after upgrading**, the most reliable workaround
   right now is switching to Vertex AI authentication via a Google Cloud
   service account, which uses OAuth/Application Default Credentials
   instead of an AI-Studio API key and sidesteps this rollout issue
   entirely:
   - Enable the Vertex AI API in your Google Cloud project.
   - Create a service account with the **Vertex AI User** role, and
     download its JSON key.
   - `export GOOGLE_APPLICATION_CREDENTIALS=/path/to/key.json`
   - In `app.py`/`ingest_local.py`, change the LLM line to:
     ```python
     llm = ChatGoogleGenerativeAI(
         model=LLM_MODEL_NAME,
         vertexai=True,
         project="your-gcp-project-id",
         location="us-central1",
     )
     ```
     (no `api_key` needed — it uses your service account automatically)
3. Keep an eye on the Google AI Developer Forum; Google has acknowledged
   the issue is being worked on.

**Note:** I updated this code's dependencies and chain-building logic
based on current documentation, but I can't run a live `pip install` and
end-to-end test from where I generated this (no network access in that
environment). Run `pip install -r requirements.txt` and try it — if you
hit an import error or traceback, paste it back and I'll fix the exact
issue rather than guessing further.

---

## Path A — Run it in Google Colab

### A1. Ingest a document and chat from the command line (`ingest.py`)

1. Go to https://colab.research.google.com and create a new notebook.
2. In the left sidebar, click the **Files** icon and drag `ingest.py`
   into the file browser (or use the upload button). This only persists
   for the current session — re-upload if the runtime resets.
3. In the left sidebar, click the **key icon (Secrets)**. Add a secret
   named `GOOGLE_API_KEY`, paste your key as the value, and toggle
   **Notebook access** on.
4. In a new cell, install dependencies. Either upload `requirements.txt`
   too and run:
   ```
   !pip install -q -r requirements.txt
   ```
   or paste the individual installs:
   ```
   !pip install -q "langchain-core>=1.2.0,<2.0.0" "langchain-text-splitters>=1.0.0" \
       "langchain-community>=4.0.0" "langchain-chroma>=1.0.0" "langchain-huggingface>=1.0.0" \
       "langchain-google-genai>=4.0.0" chromadb pypdf
   ```
5. Upload your PDF to Google Drive at `MyDrive/rag_documents/rag_file.pdf`
   (or edit `PDF_PATH` near the top of `ingest.py` to match your file).
6. In a new cell, run:
   ```
   %run ingest.py
   ```
   `%run` (not `!python`) is important — it executes inside the notebook's
   kernel, which is what lets the `input()` question loop work
   interactively in Colab's output cell.
7. It will mount your Drive (approve the popup), build the Chroma DB at
   `MyDrive/rag_documents/chroma_db`, then prompt `Your question:`. Type
   `exit` to stop.

### A2. Run the Streamlit web app from Colab, with a shareable ngrok link

1. New Colab notebook (or reuse the one above). Upload `app.py`.
2. Add a second Colab secret named `NGROK_AUTH_TOKEN` with your ngrok
   token (same Secrets panel as before).
3. Install dependencies (same list as A1, plus `streamlit pyngrok`):
   ```
   !pip install -q -r requirements.txt streamlit pyngrok
   ```
4. Set the API key as an environment variable, then launch Streamlit in
   the background:
   ```python
   import os
   from google.colab import userdata

   os.environ["GOOGLE_API_KEY"] = userdata.get("GOOGLE_API_KEY")
   !streamlit run app.py &>/content/logs.txt &
   ```
5. Wait a few seconds for the server to start, then open the tunnel:
   ```python
   import time
   time.sleep(5)

   from pyngrok import ngrok
   ngrok.set_auth_token(userdata.get("NGROK_AUTH_TOKEN"))
   public_url = ngrok.connect(8501)
   print(public_url.public_url)
   ```
6. Open the printed URL. This link is temporary — it dies when the Colab
   runtime disconnects or you close the tab, and the free ngrok tier
   shows a click-through warning page first. Good for a quick live demo,
   not for something you hand out long-term (see Path C below for that).

---

## Path B — Run it locally in PyCharm

`ingest.py` won't run here as-is (it imports `google.colab`, which only
exists inside Colab). Use `ingest_local.py` instead — same logic, no
Colab dependency.

1. Install Python 3.10 or later if you don't have it.
2. In PyCharm: **File → New Project**, point it at the folder containing
   these four files, and let PyCharm create a virtual environment (or do
   it manually — see step 3).
3. Open the PyCharm terminal (bottom toolbar) and create/activate a venv
   if PyCharm didn't already:
   ```
   python -m venv venv
   # macOS/Linux:
   source venv/bin/activate
   # Windows:
   venv\Scripts\activate
   ```
4. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
5. Set your API key for the session so you're not prompted every run:
   ```
   # macOS/Linux
   export GOOGLE_API_KEY="your-key-here"
   # Windows (PowerShell)
   $env:GOOGLE_API_KEY="your-key-here"
   ```
   Or skip this — `ingest_local.py` will prompt for it (hidden input) and
   `app.py` will show a password field in its sidebar if it's not set.
6. Build a knowledge base from the terminal:
   ```
   python ingest_local.py /path/to/your/file.pdf
   ```
7. Run the web app:
   ```
   streamlit run app.py
   ```
   PyCharm will show the local URL (usually `http://localhost:8501`) in
   the terminal and it should open in your browser automatically.

---

## Path C — Deploy it so you can share a real link

A Colab + ngrok link (Path A2) works for a same-day demo but isn't
durable. For something you can actually share, two free options:

### Option 1 — Streamlit Community Cloud (simplest, recommended)

1. Push this project to a public (or private) GitHub repo, including
   `app.py` and `requirements.txt` at the repo root. **Do not** commit any
   API key.
2. Go to https://share.streamlit.io, sign in with GitHub, and click
   **New app**.
3. Pick the repo, branch, and set the main file path to `app.py`.
4. Before deploying, open **Advanced settings → Secrets** and add:
   ```
   GOOGLE_API_KEY = "your-key-here"
   ```
   `app.py` already checks `st.secrets` first, so it'll pick this up
   automatically — no sidebar prompt needed for your viewers.
5. Click **Deploy**. You'll get a permanent `https://<something>.streamlit.app`
   link you can share for the live demo.
6. Note: the free tier has limited memory (~1GB) and an ephemeral
   filesystem — any `chroma_db` built there resets on redeploy/sleep, and
   downloading the embedding model adds to startup time. Fine for a live
   walkthrough where you upload docs in the session; not a place to store
   a permanent knowledge base.

### Option 2 — Hugging Face Spaces (more headroom for the embedding model)

1. Go to https://huggingface.co/new-space, choose the **Streamlit** SDK.
2. Upload `app.py` and `requirements.txt` (or push via git — HF Spaces
   are just git repos).
3. In the Space's **Settings → Repository secrets**, add `GOOGLE_API_KEY`.
4. The Space builds and gives you a public URL automatically
   (`https://huggingface.co/spaces/<you>/<space-name>`). The free CPU tier
   has more RAM than Streamlit Cloud's free tier, which helps with the
   embedding model and Chroma.

Either option gives you a stable link for screen-sharing or sending to
someone to try live, without keeping your own laptop or a Colab tab open.

---

## Troubleshooting

- **`ModuleNotFoundError`** — you're likely missing a package or your
  venv isn't activated. Re-run `pip install -r requirements.txt` inside
  the active environment.
- **Auth errors with an `AQ.` key** (`Multiple authentication
  credentials received`, `401`, `ACCESS_TOKEN_TYPE_UNSUPPORTED`) — see
  "About the AQ. key" above.
- **`404 model not found` / invalid model error** — confirm
  `LLM_MODEL_NAME` is a model your key has access to; `gemini-2.5-flash`
  is current as of this writing, but Google does retire older model names
  over time.
- **App loads but answers "cannot answer based on the provided
  document"** — check the Sources panel; if no chunks were retrieved, the
  PDF may be scanned images without OCR'd text, or chunk size/overlap
  needs tuning for very short documents.
- **Port already in use locally** — another Streamlit instance is
  running; stop it (`Ctrl+C` in its terminal) or run
  `streamlit run app.py --server.port 8502`.
