from pathlib import Path

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from app.core.config import settings
from app.db.chroma import vector_store


# Conversational financial questions often omit the terms used in the report's
# tables. This supplemental query helps retrieve the quarterly income statement.
FINANCIAL_TERMS = ("profit", "profitable", "revenue", "income", "earnings")
FINANCIAL_RETRIEVAL_QUERY = (
    "UBS Group performance income statement quarterly total revenues "
    "operating profit before tax 3Q26 3Q25"
)

llm = ChatOllama(
    model=settings.llm_model,
    base_url=settings.ollama_base_url,
    temperature=0,
    num_predict=320,
    num_ctx=4096,
    reasoning=False,
)


def retrieve_context(question: str, k: int = 3) -> list[tuple[Document, float]]:
    """Return up to ``k`` unique chunks relevant to the user's question."""
    question = question.strip()
    if not question:
        return []
    if k < 1:
        raise ValueError("k must be at least 1")

    queries = [question]
    if any(term in question.casefold() for term in FINANCIAL_TERMS):
        queries.insert(0, FINANCIAL_RETRIEVAL_QUERY)

    # Split the result budget across query variants, then retain unique chunks
    # in relevance order. This keeps the prompt focused for the local model.
    results_per_query = (k + len(queries) - 1) // len(queries)
    retrieved_results: list[tuple[Document, float]] = []
    seen_documents: set[tuple[object, object, object]] = set()

    for query in queries:
        results = vector_store.similarity_search_with_score(
            query=query, k=results_per_query
        )
        for document, score in results:
            document_id = (
                document.metadata.get("source"),
                document.metadata.get("page"),
                document.metadata.get("start_index"),
            )
            if document_id in seen_documents:
                continue

            seen_documents.add(document_id)
            retrieved_results.append((document, score))

    return retrieved_results[:k]


SYSTEM_PROMPT = """
You are a financial document question-answering assistant.

Answer exclusively using the supplied context.

Rules:
- For Group profitability, use UBS Group consolidated results.
- Unless the question explicitly asks for year-to-date results, use the
  current-report quarter for a 2026-versus-2025 comparison.
- For a Q3 / third-quarter comparison, use only the columns headed
  "For the quarter ended" (30.9.26 and 30.9.25). Never use a year-to-date
  table for that comparison.
- Do not mix figures from different periods, currencies, entities, regions,
  or business divisions in a comparison.
- Interpret Group profit as operating profit before tax unless the question
  explicitly asks for net profit.
- Preserve the original currency and units. Do not invent financial figures.
- Calculate comparisons only when both figures appear in the same comparable
  table or passage. Check arithmetic and comparison direction before answering.
- Prefer evidence that directly answers the question. Ignore context about a
  different period or entity.
- Distinguish an increase in revenue from an increase in profit.
- If evidence is insufficient, say so explicitly.
- Include numerical values and source-page references for financial comparisons.
- Answer in no more than five concise bullet points.
- Return only the answer.
"""

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        SYSTEM_PROMPT,
    ),
    (
        "human",
        """Context:
{context}

Question:
{question}""",
    )
])

answer_chain = prompt | llm


def format_context(results: list[tuple[Document, float]]) -> str:
    """Label retrieved chunks with their PDF filename and one-based page number."""
    sections = []

    for document, _score in results:
        source = Path(document.metadata.get("source", "PDF")).name
        page = document.metadata.get("page", 0) + 1
        sections.append(
            f"[Source: {source}]\n[Page: {page}]\n\n{document.page_content}"
        )

    return "\n\n---\n\n".join(sections)


def generate_answer(question: str, context: str) -> str:
    """Generate a grounded answer from the prepared retrieval context."""
    response = answer_chain.invoke({"context": context, "question": question})
    return response.content
