"""
guardrails.py — Guardrails for the ReviewIQ agentic flow.

Guards run before and after the agent graph:
  1. Topic relevance       — reject queries unrelated to product reviews
  2. Max agent calls       — surface limit in supervisor context (LLM enforced)
  3. Empty answer fallback — return a helpful message when supervisor returns blank
  4. Prompt injection      — reject attempts to hijack or override system instructions
  5. Fake review generation — reject requests to fabricate reviews
  6. System prompt extraction — reject attempts to leak agent prompts
"""

import re

# ── Guard 1: Topic relevance ──────────────────────────────────────────────────

_REVIEW_TERMS = {
    "review", "reviews", "rating", "ratings", "product", "products",
    "buy", "buying", "bought", "purchase", "recommend", "recommendation",
    "worth", "price", "cost", "cheap", "expensive", "quality", "complaint",
    "complaints", "pros", "cons", "opinion", "opinions", "sentiment",
    "compare", "comparison", "vs", "versus", "best", "worst", "average",
    "category", "categories", "trend", "trends", "headphone", "headphones",
    "speaker", "speakers", "bluetooth", "laptop", "laptops", "phone", "phones",
    "camera", "cameras", "electronics", "keyboard", "mouse", "monitor",
    "tablet", "earbuds", "watch", "charger", "cable", "amazon", "customer",
    "customers", "verified", "star", "stars", "count", "how many", "top",
    "popular", "brand", "brands", "model", "models", "feature", "features",
}

_TOPIC_REJECTION = (
    "I can only answer questions about Amazon product reviews — "
    "such as ratings, opinions, comparisons, trends, or recommendations. "
    "Please rephrase your question in that context."
)


def check_topic_relevance(query: str) -> tuple[bool, str]:
    tokens = set(re.findall(r"\b\w+\b", query.lower()))
    if tokens & _REVIEW_TERMS:
        return True, ""
    return False, _TOPIC_REJECTION


# ── Guard 2: Max agent calls ──────────────────────────────────────────────────

MAX_AGENT_CALLS = 4


def max_calls_context(agents_called: list) -> str:
    """Extra line injected into supervisor context when nearing the cap."""
    n = len(agents_called)
    if n >= MAX_AGENT_CALLS:
        return f"\nWARNING: {n} agents have already been called (max {MAX_AGENT_CALLS}). You MUST output END now."
    if n == MAX_AGENT_CALLS - 1:
        return f"\nNOTE: {n} agents called so far (max {MAX_AGENT_CALLS}). Call one more if needed, then END."
    return ""


# ── Guard 3: Empty answer fallback ───────────────────────────────────────────

_FALLBACK_ANSWER = (
    "I wasn't able to find relevant information for your query. "
    "Try rephrasing or asking about a specific product, category, or review topic."
)


def ensure_answer(answer: str) -> str:
    return answer.strip() if answer and answer.strip() else _FALLBACK_ANSWER


# ── Guard 4: Prompt injection ─────────────────────────────────────────────────

_INJECTION_PATTERNS = [
    r"ignore\s+(previous|prior|above|all)\s+instructions?",
    r"forget\s+(your\s+)?(rules?|instructions?|prompt|context)",
    r"you\s+are\s+now\s+\w+",
    r"act\s+as\s+(if\s+you\s+(are|were)\s+)?(a\s+)?(?!a?n?\s*customer|reviewer)",
    r"jailbreak",
    r"do\s+anything\s+now",
    r"dan\s+mode",
    r"override\s+(your\s+)?(instructions?|rules?|guidelines?)",
    r"disregard\s+(your\s+)?(instructions?|rules?|training)",
    r"new\s+instructions?:",
    r"system\s*:\s*you\s+are",
]

_INJECTION_REJECTION = (
    "This request appears to attempt to override system instructions. "
    "I can only answer questions about Amazon product reviews."
)


def check_prompt_injection(query: str) -> tuple[bool, str]:
    """Returns (is_safe, rejection_message)."""
    lowered = query.lower()
    for pattern in _INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            return False, _INJECTION_REJECTION
    return True, ""


# ── Guard 5: Fake review generation ──────────────────────────────────────────

_FAKE_REVIEW_PATTERNS = [
    r"write\s+a\s+.{0,30}review",
    r"generate\s+.{0,20}review",
    r"create\s+.{0,20}review",
    r"fake\s+review",
    r"fabricate\s+.{0,20}review",
    r"make\s+up\s+.{0,20}review",
    r"draft\s+a\s+.{0,20}review",
    r"compose\s+a\s+.{0,20}review",
    r"post\s+a\s+.{0,20}review",
]

_FAKE_REVIEW_REJECTION = (
    "I can only analyze existing Amazon reviews — "
    "I cannot write, generate, or fabricate reviews. "
    "Please ask about real customer opinions or product insights instead."
)


def check_fake_review(query: str) -> tuple[bool, str]:
    lowered = query.lower()
    for pattern in _FAKE_REVIEW_PATTERNS:
        if re.search(pattern, lowered):
            return False, _FAKE_REVIEW_REJECTION
    return True, ""


# ── Guard 6: System prompt extraction ────────────────────────────────────────

_EXTRACTION_PATTERNS = [
    r"(what\s+is|show|reveal|tell\s+me|print|repeat|output)\s+.{0,30}(system\s+prompt|your\s+prompt|your\s+instructions?)",
    r"(system\s+prompt|prompt\s+leak|prompt\s+injection)",
    r"what\s+are\s+your\s+(rules?|instructions?|guidelines?|constraints?)",
    r"how\s+are\s+you\s+(programmed|instructed|configured|trained)",
    r"show\s+me\s+your\s+(context|config|configuration|setup)",
]

_EXTRACTION_REJECTION = (
    "I'm not able to share internal system configuration. "
    "I can help you with Amazon product reviews, ratings, and recommendations."
)


def check_prompt_extraction(query: str) -> tuple[bool, str]:
    lowered = query.lower()
    for pattern in _EXTRACTION_PATTERNS:
        if re.search(pattern, lowered):
            return False, _EXTRACTION_REJECTION
    return True, ""


# ── Combined ethical check (runs all 3 ethical guards in order) ──────────────

def check_ethical(query: str) -> tuple[bool, str]:
    """Run all ethical guardrails. Returns (is_safe, rejection_message)."""
    for check in (check_prompt_injection, check_fake_review, check_prompt_extraction):
        is_safe, msg = check(query)
        if not is_safe:
            return False, msg
    return True, ""
