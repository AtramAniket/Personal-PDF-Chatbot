from app.services.ingestion import chunks
from app.db.chroma import vector_store

vector_store.add_documents(chunks)

print("Documents successfully stored!")

collection = vector_store._collection

print("Total chunks:", collection.count())

results = vector_store.similarity_search_with_score(
    "What were UBS Group's financial results?",
    k=3
)

for document, score in results:
    print("Content:", document.page_content[:300])
    print("Metadata:", document.metadata)
    print("Distance:", score)
    print("-" * 50)