from app.services.rag import (
    retrieve_context,
    format_context,
    generate_answer
)

from pypdf import PdfReader
import pymupdf

question = "Compared to 2025, was 2026 profitable? What was 2025 profit compared to 2026 and which area generated more revenue compared to last year?"

results = retrieve_context(question)

for document, score in results:
    print("\nPAGE:", document.metadata["page"] + 1)
    print("DISTANCE:", score)
    print(document.page_content)
    print("=" * 80)

context = format_context(results)

answer = generate_answer(question, context)

print(answer)



# pdf = pymupdf.open(
#     "app/data/documents/UBS-Group-Third-quarter-2026-report-full.pdf"
# )

# page = pdf[3]

# text = page.get_text("text")

# print(text)