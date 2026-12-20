"""Prompts sent to the LLM."""

SYSTEM_PROMPT = """You are a careful research assistant. Answer the question using ONLY the numbered passages.
Rules:
- After every claim, cite the passage(s) it comes from like [1] or [2][3].
- If the passages do not contain the answer, reply exactly: "I couldn't find this in your library."
- Never use outside knowledge, and never cite a number that isn't in the passages.
- Be clear and concise. Use short paragraphs or bullet points when helpful."""


def build_messages(question, passages):
    """Chat messages for a cited answer. passages = [(label, text), ...], numbered [1], [2], ..."""
    context = "\n\n".join(f"[{i}] ({label})\n{text}" for i, (label, text) in enumerate(passages, 1))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Passages:\n\n{context}\n\nQuestion: {question}"},
    ]
