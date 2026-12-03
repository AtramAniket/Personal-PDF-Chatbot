from app.services.rag import format_context, generate_answer, retrieve_context


QUESTION = (
    "Compared to 2025, was 2026 profitable? What was 2025 profit compared "
    "to 2026 and which area generated more revenue compared to last year?"
)


def main() -> None:
    """Run a manual retrieval and generation smoke test."""
    results = retrieve_context(QUESTION)

    for document, score in results:
        print(f"\nPage: {document.metadata['page'] + 1}")
        print(f"Distance: {score:.3f}")
        print(document.page_content)
        print("=" * 80)

    answer = generate_answer(QUESTION, format_context(results))
    print(answer)


if __name__ == "__main__":
    main()
