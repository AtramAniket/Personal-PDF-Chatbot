# Personal PDF Chatbot Backend

A local retrieval-augmented generation (RAG) backend for answering questions
from PDF documents with Chroma, Ollama, and LangChain.

## What it does

- Extracts text page by page from a PDF with PyMuPDF.
- Splits pages into overlapping chunks and stores embeddings in a local Chroma
  collection.
- Retrieves a small, deduplicated evidence set for each question.
- Uses a local Ollama model to answer from that evidence and includes PDF page
  references for financial comparisons.
- Applies guardrails for the included UBS quarterly report: it keeps quarterly
  and year-to-date figures separate, preserves currencies, and avoids mixing
  Group and regional results.

## Local setup

Prerequisites: Python 3.12+ and [Ollama](https://ollama.com/) installed and
running locally.

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama pull qwen2.5:3b
ollama pull qwen3-embedding:0.6b
mkdir -p data/chroma app/data/documents
```

Create a `backend/.env` file (do not commit it):

```env
OLLAMA_BASE_URL=http://localhost:11434
EMBEDDING_MODEL=qwen3-embedding:0.6b
LLM_MODEL=qwen2.5:3b
CHROMA_PATH=data/chroma
COLLECTION_NAME=personal_knowledge_v3
SECRET_KEY=replace-with-a-long-random-value
```

Place the PDF to index in `app/data/documents/`, then update the path in
`app/services/ingestion.py` if you use a filename other than the included UBS
report.

## Index and test

From `backend/`, run:

```bash
python -m app.test_chroma
python -m app.test_retrieval
```

`test_chroma` extracts, chunks, and stores the PDF. `test_retrieval` prints
the retrieved chunks and sends the supplied test question to the local model.
The RAG service retrieves from the actual user question; the financial query
expansion is a small aid for conversational questions such as “was it
profitable?”

## Limitations

- The local Qwen model can still misunderstand complex tables or ambiguous
  questions. Treat answers as assisted search, not authoritative analysis.
- The financial prompt rules and query expansion are tailored to the included
  UBS quarterly report. General PDF collections may need their own retrieval
  terms and prompts.
- Only extractable PDF text is indexed. Scanned pages, charts, and visually
  complex tables need OCR or a layout-aware ingestion pipeline.
- Re-running `test_chroma` adds documents to the existing collection. Clear or
  recreate `data/chroma` before a clean re-index to avoid duplicate chunks.

