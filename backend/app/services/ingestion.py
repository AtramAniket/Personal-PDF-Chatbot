from pathlib import Path

import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


PDF_PATH = "app/data/documents/UBS-Group-Third-quarter-2026-report-full.pdf"


def load_pdf(file_path: str) -> list[Document]:
    """Extract non-empty pages and retain source and zero-based page metadata."""
    documents = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf):
            text = page.get_text("text")
            if not text.strip():
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(Path(file_path).resolve()),
                        "page": page_number,
                    },
                )
            )

    return documents


splitter = RecursiveCharacterTextSplitter(
    chunk_size=1800,
    chunk_overlap=250,
    add_start_index=True,
    separators=["\n\n", "\n", " ", ""],
)

documents = load_pdf(PDF_PATH)
chunks = splitter.split_documents(documents)
