"""Cut page texts into overlapping ~400-token chunks that never cross a section."""
import tiktoken

from . import config

_enc = tiktoken.get_encoding("cl100k_base")


def make_chunks(pages, sections):
    """Group consecutive pages by section, then cut each group into token windows.

    Returns [{"text", "page_start", "page_end", "section"}, ...].
    """
    groups = []
    for (page_no, text), sec in zip(pages, sections):
        if not text:
            continue
        if groups and groups[-1]["section"] == sec:
            groups[-1]["pages"].append((page_no, text))
        else:
            groups.append({"section": sec, "pages": [(page_no, text)]})

    step = config.CHUNK_TOKENS - config.OVERLAP_TOKENS
    chunks = []
    for g in groups:
        toks, owner = [], []                   # owner[i] = page number of token i
        for page_no, text in g["pages"]:
            t = _enc.encode(text + "\n")
            toks += t
            owner += [page_no] * len(t)
        for start in range(0, len(toks), step):
            window = toks[start:start + config.CHUNK_TOKENS]
            if len(window) < config.MIN_CHUNK_TOKENS and start > 0:
                break
            chunks.append({
                "text": _enc.decode(window).strip(),
                "page_start": owner[start],
                "page_end": owner[start + len(window) - 1],
                "section": g["section"],
            })
            if start + config.CHUNK_TOKENS >= len(toks):
                break
    # a title page holds only its section's name: it matches searches but answers nothing
    return [c for c in chunks if c["text"] not in c["section"]]
