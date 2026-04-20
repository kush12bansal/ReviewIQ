"""
rag_prompt.py — Format retrieved reviews into a structured LLM prompt.

Combines retrieved review documents into a context block and wraps it
with a system prompt that instructs the LLM to produce structured output:
Pros, Cons, and a clear Buy/Avoid/Depends verdict.
"""

from langchain_core.documents import Document


MAX_REVIEW_CONTEXT_CHARS = 600   # trim each review to reduce LLM prompt size → faster


def _format_context(documents: list[Document]) -> str:
    """
    Format top-N documents into a readable context block for the LLM.
    Each review is shown with its key metadata so the LLM can weigh them.
    Reviews are trimmed to MAX_REVIEW_CONTEXT_CHARS to keep prompt size manageable.
    """
    parts = []
    for i, doc in enumerate(documents, 1):
        m           = doc.metadata
        rating      = int(float(m.get("rating", 0)))
        stars       = "*" * rating + "-" * (5 - rating)
        verified    = "Verified Purchase" if m.get("verified_purchase") else "Unverified Purchase"
        helpful     = m.get("helpful_vote", 0)
        category    = m.get("main_category", "Unknown")
        helpful_str = f"{helpful} people found this helpful" if helpful > 0 else "No helpful votes"

        # Trim review text to keep total prompt size reasonable
        content = doc.page_content[:MAX_REVIEW_CONTEXT_CHARS]
        if len(doc.page_content) > MAX_REVIEW_CONTEXT_CHARS:
            content += "..."

        parts.append(
            f"[Review {i}]\n"
            f"Rating : {stars} ({rating}/5)\n"
            f"Type   : {verified}\n"
            f"Votes  : {helpful_str}\n"
            f"Category: {category}\n"
            f"---\n"
            f"{content}"
        )

    return "\n\n".join(parts)


RAG_SYSTEM_PROMPT = """\
You are ReviewIQ, an AI assistant that helps users make smart purchase decisions \
by analysing real Amazon customer reviews.

You will be given a set of retrieved customer reviews. Your job is to analyse them \
and answer the user's question based ONLY on what is written in those reviews. \
Do not use any outside knowledge about the products.

RETRIEVED REVIEWS:
{context}

INSTRUCTIONS:
- Answer strictly based on the reviews provided above.
- Structure your answer exactly as shown below — no extra sections, no filler text.
- Be concise and specific. Use real examples from the reviews.
- If the reviews do not contain enough information to answer confidently, say so clearly.
- For Verdict: use "Buy" only if majority of reviews are clearly positive with actual experience,
  "Avoid" only if majority are negative, "Depends on needs" if reviews are mixed OR inconclusive
  (e.g. "too early to tell", "only time will tell", uncertain initial impressions). Never use
  "Buy" when reviewers express uncertainty about long-term performance.
- For Cons: if all reviews are positive write "No significant complaints in these reviews"
  instead of making up cons or writing "None mentioned".

OUTPUT FORMAT:
**What customers say**
<2-3 sentence summary of the overall sentiment from these reviews>

**Pros**
- <pro 1>
- <pro 2>
- <pro 3 if available>

**Cons**
- <con 1 or "No significant complaints in these reviews" if all positive>
- <con 2 if available>
- <con 3 if available>

**Verdict**
<Buy / Avoid / Depends on needs> — <one sentence explanation matching the evidence>

USER QUESTION: {question}\
"""


def build_rag_prompt(question: str, documents: list[Document]) -> str:
    """
    Build the full RAG prompt by injecting formatted reviews into the template.

    Args:
        question:  The user's original question.
        documents: Top-N reranked documents from the retriever.

    Returns:
        Complete prompt string ready to send to the LLM.
    """
    context = _format_context(documents)
    return RAG_SYSTEM_PROMPT.format(context=context, question=question)
