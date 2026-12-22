"""Bangla in, Bangla out: the search and the answer themselves always run in English."""
import re
import unicodedata

from . import config, llm, prompts

_BANGLA = re.compile(r"[\u0980-\u09FF]")


def is_bangla(text):
    """True if any Bangla letter is present, so mixed questions ("dropout কী?") count too."""
    return bool(_BANGLA.search(text))


def to_english(question):
    """Bangla question -> English search question, by the answer model (it is already loaded)."""
    # keyboards type য় as one character or two; the model misreads the one-character form
    question = unicodedata.normalize("NFC", question)
    return llm.generate(prompts.question_to_english(question)) or question


def to_bangla(answer, on_text=None):
    """(Bangla text, warning or None). Uses the answer model until TRANSLATE_MODEL is pulled."""
    try:
        return llm.generate(prompts.answer_to_bangla(answer), config.TRANSLATE_MAX_TOKENS,
                            on_text, model=config.TRANSLATE_MODEL), None
    except llm.ModelMissing:
        text = llm.generate(prompts.answer_to_bangla_general(answer), config.TRANSLATE_MAX_TOKENS,
                            on_text)
        return text, f"For better Bangla, run: ollama pull {config.TRANSLATE_MODEL}"
