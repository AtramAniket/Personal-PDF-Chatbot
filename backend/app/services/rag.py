import time
from app.core.config import settings
from app.db.chroma import vector_store

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

llm = ChatOllama(
    model=settings.llm_model,
    base_url=settings.ollama_base_url,
    temperature=0,
    num_predict=192,
    reasoning=False,
)


def retrieve_context(question: str):

	results = vector_store.similarity_search_with_score(
		k=5,
		query=question,
	)

	return results


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a document question-answering assistant.

        Answer exclusively from the supplied context.

        Rules:
        - Do not invent or infer financial figures.
        - Preserve the original units.
        - Do not confuse quarterly and year-to-date figures.
        - Do not confuse USD and CHF.
        - If the context is insufficient, say so.
        - Cite the source page for each important figure.
        - Limit the answer to 5 bullet points.
        - Return only the answer.
        """
    ),
    (
        "human",
        """
        Context:
        {context}

        Question:
        {question}
        """
    )
])


def format_context(results):

    context = []

    for document, score in results:

        page = document.metadata.get("page", 0) + 1

        context.append(
            f"""
            [Source: UBS Group Q3 2026 Report]
            [Page: {page}]

            {document.page_content}
            """
        )

    return "\n\n---\n\n".join(context)


def generate_answer(question: str, context: str):

    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": question
    })

    print("Response type:", type(response))
    print("Response metadata:", response.response_metadata)
    print("Raw content:", repr(response.content))
    print("Answer:", repr(response.content))
    print("Metadata:", response.response_metadata)

    return response.content


print("Total documents:", vector_store._collection.count())