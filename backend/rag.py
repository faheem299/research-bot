"""Answer a question from the library: retrieve -> rerank -> generate -> collect citations."""
import re

from . import config, embeddings, llm, prompts, rerank, store, translate

SCOPES = {
    "books": [config.BOOKS_COLLECTION],
    "papers": [config.PAPERS_COLLECTION],
    "both": [config.BOOKS_COLLECTION, config.PAPERS_COLLECTION],
}
_EMPTY = {
    "books": "Your books have nothing to search yet. Add some first.",
    "papers": "Your saved papers have nothing to search yet. Add some first.",
    "both": "Your library is empty. Add books or save papers first.",
}
_EMPTY_BN = {
    "books": "আপনার বইগুলোতে খোঁজার মতো কিছু নেই। আগে বই যোগ করুন।",
    "papers": "আপনার সংরক্ষিত পেপারগুলোতে খোঁজার মতো কিছু নেই। আগে পেপার যোগ করুন।",
    "both": "আপনার লাইব্রেরি খালি। আগে বই যোগ করুন বা পেপার সংরক্ষণ করুন।",
}
_NOT_FOUND_BN = "আপনার লাইব্রেরিতে এর উত্তর পাওয়া যায়নি।"


def _scope(scope):
    return scope if scope in SCOPES else "books"


def retrieve(question, scope="books", doc_id=None, top_k=6, notes=None):
    """Best top_k chunk payloads for the question.

    Vector search pulls a wide pool, then the reranker re-orders it. If the
    reranker fails (e.g. out of memory) it is turned off, a warning is added
    to notes, and vector order is used instead.
    """
    qv = embeddings.embed_query(question)
    pool = max(top_k * 4, 20)
    hits = []
    for c in SCOPES[_scope(scope)]:
        hits += store.search(c, qv, pool, doc_id=doc_id)
    if not hits:
        return []
    try:
        scores = rerank.score(question, [p["text"] for _, p in hits])
    except Exception as e:
        if notes is not None:
            notes.append(f"Reranker unavailable, using vector order ({type(e).__name__}).")
        rerank.disable()
        scores = None
    if scores is not None:
        hits = [(s, p) for s, (_, p) in zip(scores, hits)]
    hits.sort(key=lambda h: h[0], reverse=True)
    return [p for _, p in hits[:top_k]]


def label(p):
    """Citation label, e.g. "Deep Learning, p. 12-13 | Chapter 2 › Optimisation"."""
    pages = (f"p. {p['page_start']}" if p["page_start"] == p["page_end"]
             else f"p. {p['page_start']}-{p['page_end']}")
    title = p["title"] + (f" ({p['year']})" if p.get("kind") == "paper" and p.get("year") else "")
    return f"{title}, {pages}" + (f" | {p['section']}" if p.get("section") else "")


def cited_numbers(answer, n_passages):
    """Passage numbers cited in the answer ([1], [2][3], [1, 4], [2-3]...), valid ones only."""
    return sorted({int(n) for grp in re.findall(r"\[([\d,\s\-–]+)\]", answer)
                   for n in re.findall(r"\d+", grp) if 1 <= int(n) <= n_passages})


def _in_bangla(answer, n_passages, notes, on_text):
    """The answer in Bangla, or the English one with a note if the translation can't be trusted."""
    if answer.strip(' "') == prompts.NOT_FOUND:
        return _NOT_FOUND_BN
    if on_text:
        on_text("_বাংলায় অনুবাদ করা হচ্ছে…_")
    try:
        text, warning = translate.to_bangla(answer, on_text)
    except Exception as e:                  # the English answer is already done: don't lose it
        notes.append(f"Couldn't translate to Bangla, showing English ({e}).")
        return answer
    if not text or cited_numbers(text, n_passages) != cited_numbers(answer, n_passages):
        notes.append("The Bangla translation lost some citations, showing English.")
        text = answer
    if warning:
        notes.append(warning)
    return text


def ask(question, scope="books", doc_id=None, top_k=6, notes=None, on_text=None):
    """Returns {"answer", "refs": [{"n", "label", "text", "kind"}], "notes"}.

    notes is a list of pending warnings; they are included in the result and cleared.
    on_text gets the answer so far while it is being written.
    A Bangla question is searched and answered in English, then the answer is translated.
    """
    scope = _scope(scope)
    notes = notes if notes is not None else []
    bangla = translate.is_bangla(question)
    if bangla:
        question = translate.to_english(question)
    hits = retrieve(question, scope, doc_id, top_k, notes)
    if not hits:
        return {"answer": (_EMPTY_BN if bangla else _EMPTY)[scope], "refs": []}

    answer = llm.generate(prompts.build_messages(question, [(label(p), p["text"]) for p in hits]),
                          on_text=None if bangla else on_text)      # don't show the English draft
    if bangla and answer:
        answer = _in_bangla(answer, len(hits), notes, on_text)

    shown = cited_numbers(answer, len(hits)) or list(range(1, len(hits) + 1))
    refs = [{"n": n, "label": label(hits[n - 1]), "text": hits[n - 1]["text"],
             "kind": hits[n - 1].get("kind", "book")} for n in shown]
    out_notes = list(notes)
    notes.clear()
    return {"answer": answer or "(The model returned an empty answer.)", "refs": refs,
            "notes": out_notes}
