from app.db.chroma import vector_store
from app.services.ingestion import chunks



def main() -> None:
    """Add the prepared PDF chunks to Chroma and print a retrieval sample."""
    vector_store.add_documents(chunks)
    print("Documents successfully stored!")
    print("Total chunks:", vector_store._collection.count())

    results = vector_store.similarity_search_with_score(
        "What were UBS Group's financial results?",
        k=3,
    )

    for document, score in results:
        print("Content:", document.page_content[:300])
        print("Metadata:", document.metadata)
        print("Distance:", score)
        print("-" * 50)


if __name__ == "__main__":
    main()
