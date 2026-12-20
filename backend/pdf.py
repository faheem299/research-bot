"""Read a PDF into clean page texts, with the table-of-contents section of each page."""
import re

import pymupdf

TOC_DEPTH = 2          # chapters and their sub-sections; deeper levels make tiny chunks


def clean_text(text):
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)        # re-join hyphenated words
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def good_title(t):
    """The PDF's metadata title if it looks real, else "" (e.g. "Microsoft Word - doc1")."""
    t = (t or "").strip()
    return t if len(t) > 3 and not re.match(r"(?i)(microsoft word|untitled|document\d*)", t) else ""


def read_pdf(path):
    """Returns (meta, pages, sections).

    pages     = [(page_no, text), ...], page numbers start at 1
    sections  = section title for each page ("Chapter › Sub-section"), "" if none
    """
    with pymupdf.open(path) as doc:
        meta = doc.metadata or {}
        toc = [(lvl, title.strip(), page) for lvl, title, page in doc.get_toc(simple=True)
               if lvl <= TOC_DEPTH and title.strip() and page > 0]
        pages = [(i, clean_text(p.get_text("text"))) for i, p in enumerate(doc, start=1)]
    return meta, pages, page_sections(toc, [n for n, _ in pages])


def page_sections(toc, page_numbers):
    """Map each page number to the TOC section it falls in."""
    toc = sorted(toc, key=lambda e: e[2])
    sections, current, chapter, j = [], "", "", 0
    for page_no in page_numbers:
        while j < len(toc) and toc[j][2] <= page_no:
            lvl, title, _p = toc[j]
            if lvl == 1:
                chapter, current = title, title
            else:
                current = f"{chapter} › {title}" if chapter else title
            j += 1
        sections.append(current)
    return sections
