"""Every external web API the app connects to, in one file.

This is the only module that makes HTTP requests or knows a URL. Each fetch_*
function makes exactly one request and returns the response as the service
sends it (decoded JSON, or text for arXiv's XML). Turning those responses into
paper dicts happens in papers.py.

    Service           Endpoint                                        Used for
    ----------------  ----------------------------------------------  ------------------
    arXiv             export.arxiv.org/api/query                      search
    Semantic Scholar  api.semanticscholar.org/graph/v1/paper/search   search
    OpenAlex          api.openalex.org/works                          search
    Hugging Face      huggingface.co/api/papers/search                search
    Hugging Face      huggingface.co/api/daily_papers                 trending list
    Unpaywall         api.unpaywall.org/v2/{doi}                      free legal PDF copies
    (any)             PDF links found in the results above            download

Every failure is raised as ApiError with a short message the UI can show.
"""
import os
import re
import threading
import time
from urllib.parse import quote

import requests

# =====================================================================
#  Connection settings
# =====================================================================
HEADERS = {"User-Agent": "BookAgent/0.1 (personal research tool)"}
TIMEOUT = 25            # seconds, for search / listing calls
PDF_TIMEOUT = 90        # seconds, for PDF downloads

# Optional. Semantic Scholar works without a key but rate-limits hard;
# a free key (set as an environment variable) raises the limit.
SEMANTIC_SCHOLAR_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "").strip()
# Optional. Without a key OpenAlex shares one small free daily budget per IP address;
# a free key from openalex.org/settings/api gives you your own.
OPENALEX_API_KEY = os.environ.get("OPENALEX_API_KEY", "").strip()
# Unpaywall requires an email address on every request; without one it isn't used.
UNPAYWALL_EMAIL = os.environ.get("UNPAYWALL_EMAIL", "").strip()
RETRIES_ON_429 = 2      # rate-limited requests are retried after a short wait
ARXIV_GAP = 3.0         # seconds between arXiv calls
_arxiv_lock, _arxiv_last = threading.Lock(), 0.0

# =====================================================================
#  Endpoints
# =====================================================================
ARXIV_SEARCH = "https://export.arxiv.org/api/query"
SEMANTIC_SCHOLAR_SEARCH = "https://api.semanticscholar.org/graph/v1/paper/search"
OPENALEX_WORKS = "https://api.openalex.org/works"
HF_PAPERS_SEARCH = "https://huggingface.co/api/papers/search"
HF_DAILY_PAPERS = "https://huggingface.co/api/daily_papers"
UNPAYWALL = "https://api.unpaywall.org/v2"

ARXIV_SITE = "https://arxiv.org"
HF_PAPERS_SITE = "https://huggingface.co/papers"

SEMANTIC_SCHOLAR_FIELDS = "title,authors,year,abstract,openAccessPdf,externalIds,citationCount,url"

# Searchable sources: key used across the app -> name shown in the UI
SOURCES = {
    "arxiv": "arXiv",
    "semantic_scholar": "Semantic Scholar",
    "openalex": "OpenAlex",
    "huggingface": "Hugging Face",
}


class ApiError(Exception):
    """A request failed. The message is short enough to show in the UI."""


# =====================================================================
#  The one place requests are made
# =====================================================================
def _get(url, params=None, headers=None, timeout=TIMEOUT, key_hint=None):
    """GET with retries on 429. key_hint names the env var that would raise the rate limit."""
    for attempt in range(RETRIES_ON_429 + 1):
        try:
            r = requests.get(url, params=params, headers={**HEADERS, **(headers or {})},
                             timeout=timeout, allow_redirects=True)
        except requests.Timeout:
            raise ApiError("timed out")
        except requests.RequestException as e:
            raise ApiError(f"unreachable ({type(e).__name__})")
        if r.status_code != 429 or attempt == RETRIES_ON_429:
            break
        wait = r.headers.get("Retry-After", "")
        time.sleep(min(float(wait), 5) if wait.isdigit() else 1.5 * (attempt + 1))
    if r.status_code == 429:
        raise ApiError("rate-limited, try again in a minute"
                       + (f" (or set {key_hint} for a higher limit)" if key_hint else ""))
    if r.status_code >= 400:
        raise ApiError(f"HTTP {r.status_code}")
    return r


# =====================================================================
#  Search APIs (one function per endpoint)
# =====================================================================
def fetch_arxiv(query, limit):
    """arXiv search. Returns the Atom XML feed as text."""
    # "all:a b c" only applies all: to the first word; require every word instead.
    words = re.findall(r"\w+", query)
    q = " AND ".join(f"all:{w}" for w in words) or f"all:{query}"
    global _arxiv_last
    with _arxiv_lock:                    # arXiv's terms: at most one request every 3 seconds
        time.sleep(max(0.0, _arxiv_last + ARXIV_GAP - time.monotonic()))
        try:
            return _get(ARXIV_SEARCH, {"search_query": q, "start": 0,
                                       "max_results": limit, "sortBy": "relevance"}).text
        finally:
            _arxiv_last = time.monotonic()


def fetch_semantic_scholar(query, limit):
    """Semantic Scholar search. Returns a list of paper objects."""
    headers = {"x-api-key": SEMANTIC_SCHOLAR_API_KEY} if SEMANTIC_SCHOLAR_API_KEY else None
    r = _get(SEMANTIC_SCHOLAR_SEARCH,
             {"query": query, "limit": limit, "fields": SEMANTIC_SCHOLAR_FIELDS}, headers,
             key_hint=None if SEMANTIC_SCHOLAR_API_KEY else "SEMANTIC_SCHOLAR_API_KEY")
    return r.json().get("data") or []


def fetch_openalex(query, limit):
    """OpenAlex search. Returns a list of work objects."""
    params = {"search": query, "per_page": limit}
    if OPENALEX_API_KEY:
        params["api_key"] = OPENALEX_API_KEY
    r = _get(OPENALEX_WORKS, params, key_hint=None if OPENALEX_API_KEY else "OPENALEX_API_KEY")
    return r.json().get("results") or []


def fetch_huggingface(query, limit):
    """Hugging Face paper search. Returns a list of items, each with a "paper" object."""
    return (_get(HF_PAPERS_SEARCH, {"q": query, "limit": limit}).json() or [])[:limit]


def fetch_hf_daily(limit=30):
    """Today's trending papers on Hugging Face. Same item shape as fetch_huggingface."""
    return _get(HF_DAILY_PAPERS, {"limit": limit}).json() or []


def fetch_unpaywall(doi):
    """Unpaywall's record for one DOI: where free, legal copies of the paper are."""
    return _get(f"{UNPAYWALL}/{quote(doi, safe='/')}", {"email": UNPAYWALL_EMAIL}).json()


# =====================================================================
#  Downloads
# =====================================================================
def fetch_pdf(url):
    """Download one PDF. Returns its bytes; raises ApiError if the link isn't a PDF."""
    r = _get(url, timeout=PDF_TIMEOUT)
    if r.content[:5] != b"%PDF-":
        raise ApiError("is a web page, not a PDF")
    return r.content


# =====================================================================
#  Links (built here so every URL the app uses is in this file)
# =====================================================================
def arxiv_pdf_url(arxiv_id):
    return f"{ARXIV_SITE}/pdf/{arxiv_id}"


def arxiv_abs_url(arxiv_id):
    return f"{ARXIV_SITE}/abs/{arxiv_id}"


def hf_paper_url(arxiv_id):
    return f"{HF_PAPERS_SITE}/{arxiv_id}"


def is_arxiv_url(url):
    return (url or "").startswith(ARXIV_SITE)
