import pymupdf
from pathlib import Path
from app.db.chroma import vector_store
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_pdf(file_path: str) -> list[Document]:
    pdf = pymupdf.open(file_path)

    documents = []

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
                }
            )
        )

    pdf.close()
    return documents


documents = load_pdf("app/data/documents/UBS-Group-Third-quarter-2026-report-full.pdf")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1800,
    chunk_overlap=250,
    add_start_index=True,
    separators=["\n\n", "\n", " ", ""]
)

chunks = splitter.split_documents(documents)

print("PDF pages:", len(documents))
print("New chunks:", len(chunks))
print("Old collection records:", vector_store._collection.count())
