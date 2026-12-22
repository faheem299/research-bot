"""Prompts sent to the LLM."""

NOT_FOUND = "I couldn't find this in your library."

SYSTEM_PROMPT = f"""You are a careful personal assistant. Answer the question using ONLY the numbered passages.
Rules:
- After every claim, cite the passage(s) it comes from like [1] or [2][3].
- If the request only names a topic, book or person (like "anything about X", "something from X" or just "X"), it is a request for a summary: summarize what the passages say about X.
- If the request asks for something the passages do not contain, reply exactly: "{NOT_FOUND}"
- Never use outside knowledge, and never cite a number that isn't in the passages.
- Be clear and concise. Use short paragraphs or bullet points when helpful."""


def build_messages(question, passages):
    """Chat messages for a cited answer. passages = [(label, text), ...], numbered [1], [2], ..."""
    context = "\n\n".join(f"[{i}] ({label})\n{text}" for i, (label, text) in enumerate(passages, 1))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Passages:\n\n{context}\n\nQuestion: {question}"},
    ]


# ---------- Bangla ----------
_TO_ENGLISH = """Translate the user's Bangla question into one clear English question for searching technical books.
Keep technical terms, names, code and numbers exactly. Do not answer it. Output only the English question."""

_TO_BANGLA = """Translate the user's English text into simple, natural Bangla (বাংলা), the way a Bangladeshi teacher explains it.
Rules:
- Write every technical term in English letters, never translated or spelled in Bangla: overfitting, training, neuron, weight, loss, accuracy, overflow, softmax and so on.
- Keep every citation marker such as [1] or [2][3] exactly, at the end of the same sentence.
- Keep code, formulas, numbers and Markdown formatting unchanged.
- Do not add, explain or leave out anything. Output only the translation.

Example
English: **Gradient descent** updates the weights in small steps to lower the loss [1][2].
Bangla: **Gradient descent** ছোট ছোট ধাপে weight গুলো আপডেট করে, যাতে loss কমে [1][2]।"""


def question_to_english(question):
    return [{"role": "system", "content": _TO_ENGLISH}, {"role": "user", "content": question}]


def answer_to_bangla_general(text):
    """For a general chat model."""
    return [{"role": "system", "content": _TO_BANGLA}, {"role": "user", "content": text}]


def answer_to_bangla(text):
    """TranslateGemma's required format: one user message, two blank lines before the text."""
    return [{"role": "user", "content":
             "You are a professional English (en) to Bengali (bn) translator. Your goal is to accurately "
             "convey the meaning and nuances of the original English text while adhering to Bengali "
             "grammar, vocabulary, and cultural sensitivities.\n"
             "Produce only the Bengali translation, without any additional explanations or commentary. "
             f"Please translate the following English text into Bengali:\n\n\n{text}"}]
