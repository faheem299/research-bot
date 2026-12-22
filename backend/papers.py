"""Paper search: parse each API's results into one paper shape, merge the same
paper found by several sources, and rank by similarity to the query.

All HTTP calls go through apis.py; this file never touches the network itself.
"""
import re
import unicodedata
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import apis, config, embeddings
from .apis import SOURCES, ApiError      # re-exported: the UI imports SOURCES from here


def new_paper(**kw):
    """The one paper shape every source is converted to."""
    p = {"title": "", "authors": [], "year": None, "abstract": "", "doi": None,
         "arxiv_id": None, "pdf_url": None, "page_url": None, "citations": None,
         "upvotes": None, "sources": []}
    p.update({k: v for k, v in kw.items() if v is not None})
    p["title"] = " ".join((p["title"] or "").split())
    p["abstract"] = " ".join((p["abstract"] or "").split())
    if p["doi"]:
        p["doi"] = re.sub(r"(?i)^https?://(dx\.)?doi\.org/", "", p["doi"]).lower()
    if p["arxiv_id"]:
        p["arxiv_id"] = re.sub(r"v\d+$", "", p["arxiv_id"])
        p["pdf_url"] = p["pdf_url"] or apis.arxiv_pdf_url(p["arxiv_id"])
        p["page_url"] = p["page_url"] or apis.arxiv_abs_url(p["arxiv_id"])
    return p


# =====================================================================
#  Parsers: raw API response -> list of paper dicts
# =====================================================================
_ATOM = {"a": "http://www.w3.org/2005/Atom"}


def parse_arxiv(xml_text):
    out = []
    for e in ET.fromstring(xml_text).findall("a:entry", _ATOM):
        aid = (e.findtext("a:id", "", _ATOM) or "").rsplit("/abs/", 1)[-1]
        pdf = next((l.get("href") for l in e.findall("a:link", _ATOM) if l.get("title") == "pdf"), None)
        out.append(new_paper(
            title=e.findtext("a:title", "", _ATOM),
            authors=[a.findtext("a:name", "", _ATOM) for a in e.findall("a:author", _ATOM)],
            year=int((e.findtext("a:published", "", _ATOM) or "0000")[:4]) or None,
            abstract=e.findtext("a:summary", "", _ATOM),
            doi=e.findtext("{http://arxiv.org/schemas/atom}doi"),
            arxiv_id=aid, pdf_url=pdf, sources=["arxiv"]))
    return out


def parse_semantic_scholar(items):
    out = []
    for p in items:
        ids = p.get("externalIds") or {}
        out.append(new_paper(
            title=p.get("title"), authors=[a.get("name", "") for a in p.get("authors") or []],
            year=p.get("year"), abstract=p.get("abstract"), doi=ids.get("DOI"),
            arxiv_id=ids.get("ArXiv"), pdf_url=((p.get("openAccessPdf") or {}).get("url") or None),
            page_url=p.get("url"), citations=p.get("citationCount"), sources=["semantic_scholar"]))
    return out


def _openalex_abstract(inv):
    """OpenAlex stores abstracts as {word: [positions]}; rebuild the text."""
    if not inv:
        return ""
    words = {}
    for w, positions in inv.items():
        for i in positions:
            words[i] = w
    return " ".join(words[i] for i in sorted(words))


def parse_openalex(items):
    out = []
    for w in items:
        loc = w.get("best_oa_location") or {}
        ids = w.get("ids") or {}
        arxiv = None
        for u in filter(None, [loc.get("landing_page_url"), ids.get("arxiv")]):
            m = re.search(r"arxiv\.org/(?:abs|pdf)/([\w.\-/]+?)(?:\.pdf)?$", u)
            if m:
                arxiv = m.group(1)
        out.append(new_paper(
            title=w.get("display_name") or w.get("title"),
            authors=[(a.get("author") or {}).get("display_name", "") for a in w.get("authorships") or []],
            year=w.get("publication_year"), abstract=_openalex_abstract(w.get("abstract_inverted_index")),
            doi=w.get("doi"), arxiv_id=arxiv,
            pdf_url=loc.get("pdf_url") or (w.get("open_access") or {}).get("oa_url"),
            page_url=loc.get("landing_page_url") or w.get("doi") or w.get("id"),
            citations=w.get("cited_by_count"), sources=["openalex"]))
    return out


def _parse_hf_item(item):
    p = item.get("paper") or item
    aid = p.get("id")
    return new_paper(
        title=p.get("title") or item.get("title"),
        authors=[a.get("name", "") for a in p.get("authors") or [] if not a.get("hidden")],
        year=int(str(p.get("publishedAt") or "0")[:4]) or None,
        abstract=p.get("summary") or item.get("summary"),
        arxiv_id=aid, page_url=apis.hf_paper_url(aid) if aid else None,
        upvotes=p.get("upvotes"), sources=["huggingface"])


def parse_huggingface(items):
    return [_parse_hf_item(i) for i in items]


# source key -> (API call, parser)
_SEARCHERS = {
    "arxiv": (apis.fetch_arxiv, parse_arxiv),
    "semantic_scholar": (apis.fetch_semantic_scholar, parse_semantic_scholar),
    "openalex": (apis.fetch_openalex, parse_openalex),
    "huggingface": (apis.fetch_huggingface, parse_huggingface),
}


def search_source(source, query, limit, author=""):
    """Search one source. Raises ApiError if the source fails."""
    fetch, parse = _SEARCHERS[source]
    return parse(fetch(query, limit, author))


def trending(limit=30):
    """Today's Hugging Face papers, most upvoted first."""
    items = parse_huggingface(apis.fetch_hf_daily(limit))
    return sorted(items, key=lambda p: p["upvotes"] or 0, reverse=True)


# =====================================================================
#  Merge duplicates + rank
# =====================================================================
def _norm_title(t):
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())


def keys(p):
    """Identity keys for a paper. Two results sharing any key are the same paper."""
    k = []
    if p.get("arxiv_id"):
        k.append("arxiv:" + p["arxiv_id"].lower())
    if p.get("doi"):
        k.append("doi:" + p["doi"].lower())
    nt = _norm_title(p.get("title"))
    if len(nt) > 12:
        k.append("title:" + nt)
    return k


def merge(papers):
    merged, index = [], {}
    for p in papers:
        target = next((index[k] for k in keys(p) if k in index), None)
        if target is None:
            merged.append(p)
            target = p
        else:
            for src in p["sources"]:
                if src not in target["sources"]:
                    target["sources"].append(src)
            if len(p["abstract"]) > len(target["abstract"]):
                target["abstract"] = p["abstract"]
            for f in ("doi", "arxiv_id", "year", "page_url"):
                target[f] = target[f] or p[f]
            if p["arxiv_id"] and not apis.is_arxiv_url(target["pdf_url"]):
                target["pdf_url"] = apis.arxiv_pdf_url(p["arxiv_id"])
            target["pdf_url"] = target["pdf_url"] or p["pdf_url"]
            if len(p["authors"]) > len(target["authors"]):
                target["authors"] = p["authors"]
            for f in ("citations", "upvotes"):
                vals = [v for v in (target[f], p[f]) if v is not None]
                target[f] = max(vals) if vals else None
        for k in keys(target):
            index[k] = target
    for p in merged:
        p["key"] = keys(p)[0] if keys(p) else "title:" + _norm_title(p["title"])
        p["all_keys"] = keys(p)
    return merged


_STOP = {"a", "an", "the", "of", "for", "and", "or", "in", "on", "to", "with", "by",
         "is", "are", "via", "using", "from", "at", "as"}


def _words(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def rank_keywords(query, papers):
    """Score 0-100 without a model: share of query words in the title (50%) and
    abstract (30%), plus 20 if the whole query appears as a phrase. Ties go to the
    more cited / upvoted paper."""
    # shortcut: exact words only ("augmented" won't match "augmentation"); embeddings fix this once models are on
    q = set(_words(query)) - _STOP or set(_words(query))
    phrase = " ".join(_words(query))
    for p in papers:
        t, a = _words(p["title"]), _words(p["abstract"])
        s = 0.5 * len(q & set(t)) / len(q) + 0.3 * len(q & set(a)) / len(q) if q else 0
        if phrase and (phrase in " ".join(t) or phrase in " ".join(a)):
            s += 0.2
        p["score"] = round(s * 100)
    return sorted(papers, key=lambda p: (p["score"], p["citations"] or p["upvotes"] or 0),
                  reverse=True)


def rank(query, papers):
    """Score each paper by cosine similarity of query vs title+abstract (0-100)."""
    if not papers:
        return papers
    if config.MODELS_ON_HOLD:
        return rank_keywords(query, papers)
    q = embeddings.embed_query(query)
    docs = embeddings.embed_docs([f"{p['title']}. {p['abstract'][:1500]}" for p in papers])
    sims = np.asarray(docs) @ np.asarray(q)
    for p, s in zip(papers, sims):
        p["score"] = round(float(max(s, 0)) * 100)
    return sorted(papers, key=lambda p: p["score"], reverse=True)


def _name_words(name):
    folded = unicodedata.normalize("NFKD", name).lower()             # é -> e + accent, dropped here
    return re.findall(r"\w+", "".join(c for c in folded if not unicodedata.combining(c)))


def match_author(wanted, authors):
    """The first of authors that is the wanted person, or None. Every wanted word must be in
    the name; first names may be initials on either side ("Yann LeCun" = "Y. LeCun")."""
    want = _name_words(wanted)
    for name in authors:
        have = _name_words(name)
        if (any(len(w) > 1 and w in have for w in want)
                and all(any(w == h or (1 in (len(w), len(h)) and w[0] == h[0]) for h in have)
                        for w in want)):
            return name
    return None


def _merged_ranked(query, results, author=""):
    # merge() edits papers in place; copies keep the raw results reusable for the next call
    papers = merge([{**p, "sources": list(p["sources"])} for p in results])
    papers = [p for p in papers if p["title"]]
    if author:
        for p in papers:
            p["matched_author"] = match_author(author, p["authors"])
        papers = [p for p in papers if p["matched_author"]]
    if not query:                        # author only: no topic to score against
        return sorted(papers, key=lambda p: p["citations"] or 0, reverse=True)
    return rank(query, papers)


def search(query, sources=None, limit=10, on_partial=None, author=""):
    """Search several sources in parallel by topic, author, or both. Returns (ranked papers, {source: error message}).
    on_partial, if given, gets the same pair after each source but the last one answers."""
    sources = [s for s in (sources or list(_SEARCHERS)) if s in _SEARCHERS]
    results, errors = [], {}
    with ThreadPoolExecutor(max_workers=len(sources) or 1) as ex:
        futs = {ex.submit(search_source, s, query, limit, author): s for s in sources}
        for n, f in enumerate(as_completed(futs), 1):
            s = futs[f]
            try:
                results += f.result()
            except ApiError as e:
                errors[s] = str(e)
            except Exception as e:                       # unexpected response shape
                errors[s] = f"bad response ({type(e).__name__}: {e})"
            if on_partial and n < len(sources):
                on_partial((_merged_ranked(query, results, author), dict(errors)))
    return _merged_ranked(query, results, author), errors


# =====================================================================
#  Save a paper's PDF to disk
# =====================================================================
def has_pdf(paper):
    """True if pdf_bytes has somewhere to look: a PDF link, or a DOI to ask Unpaywall about."""
    return bool(paper.get("pdf_url") or (paper.get("doi") and apis.UNPAYWALL_EMAIL))


def unpaywall_pdfs(doi):
    """PDF links of free, legal copies Unpaywall knows for a DOI, best first.
    Empty if Unpaywall isn't set up (UNPAYWALL_EMAIL), doesn't know the DOI, or fails."""
    if not (doi and apis.UNPAYWALL_EMAIL):
        return []
    try:
        rec = apis.fetch_unpaywall(doi)
    except ApiError:
        return []
    locations = [rec.get("best_oa_location") or {}] + (rec.get("oa_locations") or [])
    return [loc["url_for_pdf"] for loc in locations if loc.get("url_for_pdf")]


def _pdf_urls(paper):
    """Where to look for the PDF, best first. A generator, so Unpaywall is only asked
    when the paper's own links have failed."""
    if paper.get("arxiv_id"):
        yield apis.arxiv_pdf_url(paper["arxiv_id"])
    if paper.get("pdf_url"):
        yield paper["pdf_url"]
    yield from unpaywall_pdfs(paper.get("doi"))


def pdf_bytes(paper):
    """Fetch a paper's PDF: arXiv first when there is an arXiv id, then the paper's own
    link, then any free legal copy Unpaywall knows of."""
    tried, last = set(), None
    for url in _pdf_urls(paper):
        if url in tried:
            continue
        tried.add(url)
        try:
            return apis.fetch_pdf(url)
        except ApiError as e:
            last = f"{url}: {e}"
    if not tried:
        hint = "" if apis.UNPAYWALL_EMAIL else " (set UNPAYWALL_EMAIL to also ask Unpaywall)"
        raise RuntimeError(f"No free PDF of this paper was found{hint}.")
    raise RuntimeError(f"Could not download the PDF ({last}). Try opening it in your browser.")


def download_pdf(paper, folder):
    """Download a paper's PDF into folder."""
    data = pdf_bytes(paper)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^\w\- ]+", "", paper["title"])[:90].strip() or "paper"
    dest = folder / f"{name}.pdf"
    dest.write_bytes(data)
    return dest


if __name__ == "__main__":
    # Smoke test: python -m backend.papers "your query"
    import sys
    a = new_paper(title="Retrieval-Augmented Generation for NLP", abstract="", sources=["x"])
    b = new_paper(title="Image Generation", abstract="retrieval of images", sources=["x"])
    assert rank_keywords("retrieval augmented generation", [b, a])[0] is a, "ranking broken"

    query = " ".join(sys.argv[1:]) or "retrieval augmented generation"
    papers, errors = search(query, limit=5)          # one request per source, like the app
    for src, name in SOURCES.items():
        hits = [p for p in papers if src in p["sources"]]
        print(f"{name:17} " + (f"FAIL {errors[src]}" if src in errors else
              f"OK   {len(hits)} papers, {sum(bool(p['pdf_url']) for p in hits)} with a PDF link"))
    print(f"\nMerged + ranked: {len(papers)} papers")
    for p in papers[:8]:
        print(f"  {p['score']:3}%  {p['title'][:70]}  [{', '.join(p['sources'])}]")
    print("trending:", len(trending(5)), "papers")
    assert "sentence_transformers" not in sys.modules or not config.MODELS_ON_HOLD, "a model was loaded"
