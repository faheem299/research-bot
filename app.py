import sys, html, threading
from collections import Counter
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSettings, QTimer, QUrl
import pymupdf
from PyQt6.QtGui import QFont, QDesktopServices, QImage, QPixmap, QIcon
try:                                    # optional; must be imported before the QApplication exists
    from PyQt6.QtWebEngineWidgets import QWebEngineView
except ImportError:                     # without it, "Open page" uses the system browser
    QWebEngineView = None
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFrame, QLabel, QLineEdit, QCheckBox,
    QPlainTextEdit, QTextBrowser, QListWidget, QListWidgetItem, QComboBox,
    QSpinBox, QProgressBar, QScrollArea, QStackedWidget, QSplitter, QFileDialog,
    QMessageBox, QVBoxLayout, QHBoxLayout, QFormLayout, QButtonGroup,
)

# Every button in the app is an ink button (see theme.py).
from theme import (STYLE, FONT_BODY, PALETTE, ASSETS, load_fonts, fade_in, InkShadow,
                   SmoothScroll, PaintedPanel)
from theme import InkButton as QPushButton

from backend import Backend
from backend.papers import SOURCES, _STOP, _words, has_pdf


# =====================================================================
#  Worker thread (keeps the UI responsive)
# =====================================================================
class Worker(QThread):
    done = pyqtSignal(object)
    failed = pyqtSignal(str)
    progress = pyqtSignal(str, int)
    partial = pyqtSignal(object)            # results so far, before the final done

    def __init__(self, fn, args=(), kwargs=None, with_progress=False, with_partial=False):
        super().__init__()
        self.fn, self.args = fn, args
        self.kwargs = dict(kwargs or {})
        if with_progress:
            self.kwargs["progress"] = self.progress.emit
        if with_partial:
            self.kwargs["on_partial"] = self.partial.emit

    def run(self):
        try:
            self.done.emit(self.fn(*self.args, **self.kwargs))
        except Exception as e:
            self.failed.emit(str(e) or type(e).__name__)


# =====================================================================
#  Chat widgets
# =====================================================================
class Message(QFrame):
    """One chat turn as plain text: a small speaker label, then the text.
    Your question reads as a bold line; the answer is normal reading text."""

    def __init__(self, text, role):
        super().__init__()
        user = role == "user"
        self.setObjectName("userMsg" if user else "aiMsg")
        self.setMaximumWidth(820)
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(8)
        speaker = QLabel("You" if user else "Ujir")
        speaker.setObjectName("speaker")
        self.lay.addWidget(speaker)
        self.label = QLabel()
        self.label.setObjectName("msgText")
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.TextFormat.MarkdownText)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.label.setText(text)
        self.lay.addWidget(self.label)

    def set_text(self, text):
        self.label.setText(text)

    def add_refs(self, refs, on_click):
        if not refs:
            return
        self.lay.addSpacing(4)
        cap = QLabel("Sources")
        cap.setObjectName("muted")
        self.lay.addWidget(cap)
        for r in refs:
            b = QPushButton(f"[{r['n']}]   {r['label']}")
            b.setObjectName("refChip")
            b.clicked.connect(lambda _=False, r=r: on_click(r))
            self.lay.addWidget(b)


class ChatView(QScrollArea):
    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        self.v = QVBoxLayout(body)
        self.v.setContentsMargins(32, 24, 32, 24)
        self.v.setSpacing(28)                   # space between turns
        self.v.addStretch(1)
        self.setWidget(body)
        # keep a growing answer in view, unless the user has scrolled up to read
        self.follow = True
        bar = self.verticalScrollBar()
        bar.valueChanged.connect(self._on_scrolled)
        bar.rangeChanged.connect(self._on_grown)

    def _on_scrolled(self, value):
        self.follow = value >= self.verticalScrollBar().maximum() - 40

    def _on_grown(self, _low, high):
        if self.follow:
            self.verticalScrollBar().setValue(high)

    def add_message(self, text, role):
        msg = Message(text, role)
        row = QHBoxLayout()
        row.addWidget(msg, 3)                   # up to its max width; the rest stays empty
        row.addStretch(1)
        self.v.insertLayout(self.v.count() - 1, row)
        fade_in(msg)
        QTimer.singleShot(80, self.scroll_bottom)
        return msg

    def scroll_bottom(self):
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())


class PromptEdit(QPlainTextEdit):
    submitted = pyqtSignal()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (
            e.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ):
            self.submitted.emit()
            return
        super().keyPressEvent(e)


class SourcePanel(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        head = QLabel("Source passage")
        head.setObjectName("h2")
        self.view = QTextBrowser()
        self.view.setObjectName("sourceView")
        self.view.setHtml(f"<span style='color:{PALETTE['text2']}'>Click a source under an answer "
                          "to read the exact passage here</span>")
        lay.addWidget(head)
        lay.addWidget(self.view)

    def show_ref(self, r):
        self.view.setHtml(
            f"<p style='color:{PALETTE['text']}; font-weight:600'>"
            f"<span style='color:{PALETTE['accent']}'>[{r['n']}]</span> {html.escape(r['label'])}</p>"
            f"<p style='line-height:150%; color:{PALETTE['text2']}'>"
            f"{html.escape(r['text']).replace(chr(10), '<br>')}</p>"
        )


# =====================================================================
#  Ask page
# =====================================================================
class AskPage(QWidget):
    ask_requested = pyqtSignal(str, str, object)      # question, scope, doc_id

    def __init__(self):
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        bar = QFrame()
        bar.setObjectName("topbar")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(24, 14, 24, 14)
        title = QLabel("Ask your library")
        title.setObjectName("h1")
        self.scope = QComboBox()
        self.scope.setMinimumWidth(300)
        bl.addWidget(title)
        bl.addStretch(1)
        bl.addWidget(QLabel("Search in:"))
        bl.addWidget(self.scope)
        root.addWidget(bar)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)
        self.chat = ChatView()
        ll.addWidget(self.chat, 1)

        inbar = QFrame()
        inbar.setObjectName("inputbar")
        il = QHBoxLayout(inbar)
        il.setContentsMargins(20, 12, 20, 16)
        il.setSpacing(10)
        self.prompt = PromptEdit()
        self.prompt.setPlaceholderText("Ask a question about your books or papers…  (Enter to send, Shift+Enter for a new line)")
        self.prompt.setFixedHeight(64)
        self.send = QPushButton("Send")
        self.send.setObjectName("primary")
        self.send.setFixedSize(92, 44)
        il.addWidget(self.prompt, 1)
        il.addWidget(self.send, 0, Qt.AlignmentFlag.AlignBottom)
        ll.addWidget(inbar)

        self.panel = SourcePanel()
        split.addWidget(left)
        split.addWidget(self.panel)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([760, 380])
        root.addWidget(split, 1)

        self.send.clicked.connect(self._submit)
        self.prompt.submitted.connect(self._submit)
        self.set_library([], [])

        self.chat.add_message(
            "Add books in **Library** or save papers in **Papers**, then ask a question. "
            "Answers come only from your library, with the passages they're based on.",
            "ai",
        )

    def set_library(self, books, papers):
        current = self.scope.currentData() or "books|"
        self.scope.blockSignals(True)
        self.scope.clear()
        self.scope.addItem("All books", "books|")
        self.scope.addItem("All saved papers", "papers|")
        self.scope.addItem("Books and papers", "both|")
        for b in books:
            self.scope.addItem(f"Book · {b['title']}", f"books|{b['book_id']}")
        for p in papers:
            self.scope.addItem(f"Paper · {p['title']}", f"papers|{p['paper_id']}")
        idx = self.scope.findData(current)
        self.scope.setCurrentIndex(max(idx, 0))
        self.scope.blockSignals(False)

    def set_busy(self, busy):
        self.send.setEnabled(not busy)
        self.prompt.setReadOnly(busy)

    def _submit(self):
        q = self.prompt.toPlainText().strip()
        if not q or not self.send.isEnabled():
            return
        self.prompt.clear()
        scope, _, doc_id = (self.scope.currentData() or "books|").partition("|")
        self.ask_requested.emit(q, scope, doc_id or None)

    def add_user(self, text):
        return self.chat.add_message(html.escape(text), "user")

    def add_ai(self, text):
        return self.chat.add_message(text, "ai")


# =====================================================================
#  Library page (books + saved papers)
# =====================================================================
class LibraryPage(QWidget):
    add_requested = pyqtSignal(list)
    remove_requested = pyqtSignal(str, str)        # kind ("book"/"paper"), id

    def __init__(self):
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 22, 28, 22)
        root.setSpacing(12)

        head = QHBoxLayout()
        title = QLabel("Book library")
        title.setObjectName("h1")
        self.add_btn = QPushButton("+  Add PDF books")
        self.add_btn.setObjectName("primary")
        self.add_btn.setFixedHeight(40)
        self.rm_btn = QPushButton("Remove selected")
        self.rm_btn.setFixedHeight(40)
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(self.rm_btn)
        head.addWidget(self.add_btn)
        root.addLayout(head)

        hint = QLabel("Tip: you can also drag and drop PDF files anywhere onto this window.")
        hint.setObjectName("muted")
        root.addWidget(hint)

        self.list = QListWidget()
        root.addWidget(self.list, 3)
        self.empty = QLabel("No books yet. Add a PDF to get started.")
        self.empty.setObjectName("muted")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self.empty)

        phead = QHBoxLayout()
        ptitle = QLabel("Saved papers")
        ptitle.setObjectName("h2")
        self.prm_btn = QPushButton("Remove selected paper")
        self.prm_btn.setFixedHeight(36)
        phead.addWidget(ptitle)
        phead.addStretch(1)
        phead.addWidget(self.prm_btn)
        root.addSpacing(6)
        root.addLayout(phead)
        self.plist = QListWidget()
        root.addWidget(self.plist, 2)
        self.pempty = QLabel("No saved papers. Use the Papers tab to find and save some.")
        self.pempty.setObjectName("muted")
        self.pempty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self.pempty)

        self.prog_label = QLabel("")
        self.prog_label.setObjectName("muted")
        self.prog = QProgressBar()
        self.prog.setRange(0, 100)
        self.prog.setTextVisible(False)
        self.prog.setFixedHeight(8)
        self.prog_label.hide()
        self.prog.hide()
        root.addWidget(self.prog_label)
        root.addWidget(self.prog)

        self.add_btn.clicked.connect(self._pick)
        self.rm_btn.clicked.connect(lambda: self._remove(self.list, "book"))
        self.prm_btn.clicked.connect(lambda: self._remove(self.plist, "paper"))

    def _pick(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Add books", "", "PDF files (*.pdf)")
        if paths:
            self.add_requested.emit(paths)

    def _remove(self, lst, kind):
        item = lst.currentItem()
        if item:
            self.remove_requested.emit(kind, item.data(Qt.ItemDataRole.UserRole))

    def set_library(self, books, papers):
        self.list.clear()
        for b in books:
            it = QListWidgetItem(f"{b['title']}     ·     {b['pages']} pages · "
                                 f"{b['chunks']} chunks · {b['sections']} sections")
            it.setData(Qt.ItemDataRole.UserRole, b["book_id"])
            it.setData(Qt.ItemDataRole.UserRole + 1, b["title"])
            self.list.addItem(it)
        self.empty.setVisible(not books)

        self.plist.clear()
        for p in papers:
            year = f" ({p['year']})" if p.get("year") else ""
            it = QListWidgetItem(f"{p['title']}{year}     ·     {p['chunks']} chunks")
            it.setToolTip(p.get("authors", ""))
            it.setData(Qt.ItemDataRole.UserRole, p["paper_id"])
            it.setData(Qt.ItemDataRole.UserRole + 1, p["title"])
            self.plist.addItem(it)
        self.pempty.setVisible(not papers)

    def title_of(self, kind, doc_id):
        lst = self.list if kind == "book" else self.plist
        for i in range(lst.count()):
            if lst.item(i).data(Qt.ItemDataRole.UserRole) == doc_id:
                return lst.item(i).data(Qt.ItemDataRole.UserRole + 1)
        return doc_id

    def show_progress(self, msg, pct):
        self.prog_label.setText(msg)
        self.prog.setValue(pct)
        self.prog_label.show()
        self.prog.show()

    def hide_progress(self):
        self.prog_label.hide()
        self.prog.hide()


# =====================================================================
#  Papers page
# =====================================================================
def _short_authors(authors, matched=None):
    """First three authors, plus the one that was searched for if it isn't among them."""
    authors = [a for a in authors if a]
    if not authors:
        return "Unknown authors"
    extra = f" … {matched}" if matched and matched not in authors[:3] else ""
    return ", ".join(authors[:3]) + extra + (" et al." if len(authors) > 3 else "")


class PdfViewer(QWidget):
    """A paper's PDF in its own window. Pages are drawn only when scrolled near,
    so a 100-page paper doesn't render (or hold) every page at once. The search
    query is highlighted and the viewer opens at its first match."""
    ZOOM = 1.5

    def __init__(self, paper, query, parent):
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(paper["title"])
        self.resize(1000, 900)
        self.doc, self.pages, self.tops, self.drawn = None, [], [], set()
        self.query, self.hits, self.hit_i, self.pending = query, [], 0, None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        bar = QFrame()
        bar.setObjectName("topbar")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(20, 12, 20, 12)
        title = QLabel(html.escape(paper["title"]))
        title.setObjectName("h2")
        title.setWordWrap(True)
        self.info = QLabel("Downloading PDF…")
        self.info.setObjectName("muted")
        browser = QPushButton("Open in browser")
        browser.clicked.connect(lambda: QDesktopServices.openUrl(
            QUrl(paper.get("pdf_url") or paper.get("page_url") or "")))   # Unpaywall-only papers have no pdf_url
        self.prev_btn, self.next_btn = QPushButton("◀"), QPushButton("Next match ▶")
        self.prev_btn.setToolTip("Previous match")
        self.prev_btn.clicked.connect(lambda: self._go(-1))
        self.next_btn.clicked.connect(lambda: self._go(1))
        for b in (self.prev_btn, self.next_btn):
            b.setEnabled(False)
        bl.addWidget(title, 1)
        bl.addWidget(self.info)
        bl.addWidget(self.prev_btn)
        bl.addWidget(self.next_btn)
        bl.addWidget(browser)
        root.addWidget(bar)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        self.v = QVBoxLayout(body)
        self.v.setContentsMargins(20, 20, 20, 20)
        self.v.setSpacing(14)
        self.scroll.setWidget(body)
        root.addWidget(self.scroll, 1)
        self.scroll.verticalScrollBar().valueChanged.connect(self._draw_visible)
        self.scroll.verticalScrollBar().rangeChanged.connect(self._finish_scroll)

    def show_pdf(self, data):
        try:
            self.doc = pymupdf.open(stream=data, filetype="pdf")
        except Exception as e:
            return self.show_error(f"not a readable PDF ({e})")
        y = self.v.contentsMargins().top()
        for page in self.doc:
            lab = QLabel()
            lab.setFixedSize(int(page.rect.width * self.ZOOM), int(page.rect.height * self.ZOOM))
            self.tops.append(y)            # known now; lab.y() is only right once Qt has laid out
            y += lab.height() + self.v.spacing()
            lab.setStyleSheet("background:white; border-radius:4px;")
            self.v.addWidget(lab, 0, Qt.AlignmentFlag.AlignHCenter)
            self.pages.append(lab)
        self.hits = self._find(self.query)
        if self.hits:
            self.prev_btn.setEnabled(True)
            self.next_btn.setEnabled(True)
            # open where the paper talks about the query most; page 1 is the title +
            # abstract, which matched by definition and is already on the result card
            counts = Counter(i for i, _ in self.hits if i > 0) or Counter(i for i, _ in self.hits)
            best = min(counts, key=lambda p: (-counts[p], p))
            self.hit_i = next(k for k, (i, _) in enumerate(self.hits) if i == best)
            self._go(0)
            self.info.setText(self.info.text() + " · most matches")
        else:
            self.info.setText(f"{len(self.pages)} pages" +
                              (f" · “{self.query}” not found in the text" if self.query else ""))
        QTimer.singleShot(0, self._draw_visible)

    def show_error(self, msg):
        self.info.setText(f"Couldn't load the PDF: {msg}")

    def _find(self, query):
        """Highlight the query in the PDF; return every hit as (page, rect) in reading order.
        Looks for the whole phrase first, and for its separate words only if the phrase isn't there."""
        words = [w for w in _words(query) if w not in _STOP and len(w) > 2]
        for terms in ([query.strip()], words):
            hits = [(i, r) for i, page in enumerate(self.doc) for t in terms if t
                    for r in page.search_for(t)]
            if hits:
                break
        for i in {i for i, _ in hits}:
            self.doc[i].add_highlight_annot([r for j, r in hits if j == i])
        return sorted(hits, key=lambda h: (h[0], h[1].y0, h[1].x0))

    def _go(self, step):
        """Jump to the next (step=1), previous (-1) or current (0) match."""
        self.hit_i = (self.hit_i + step) % len(self.hits)
        i, r = self.hits[self.hit_i]
        self.info.setText(f"Match {self.hit_i + 1} of {len(self.hits)} · page {i + 1} of {len(self.pages)}")
        self._scroll_to(int(self.tops[i] + r.y0 * self.ZOOM) - 150)

    def _scroll_to(self, y):
        bar = self.scroll.verticalScrollBar()
        self.pending = y if y > bar.maximum() else None     # page area not grown yet: rangeChanged finishes it
        bar.setValue(y)

    def _finish_scroll(self, _min, max_):
        if self.pending is not None and max_ >= self.pending:
            self._scroll_to(self.pending)

    def _draw_visible(self):
        if not self.doc:
            return
        top = self.scroll.verticalScrollBar().value() - 800          # also draw a page ahead
        bottom = top + self.scroll.viewport().height() + 1600
        dpr = self.devicePixelRatioF()                                 # sharp text on HiDPI screens
        for i, lab in enumerate(self.pages):
            if i in self.drawn or self.tops[i] > bottom or self.tops[i] + lab.height() < top:
                continue
            z = self.ZOOM * dpr
            pix = self.doc[i].get_pixmap(matrix=pymupdf.Matrix(z, z))
            img = QImage(pix.samples, pix.width, pix.height, pix.stride, QImage.Format.Format_RGB888)
            qpix = QPixmap.fromImage(img.copy())
            qpix.setDevicePixelRatio(dpr)
            lab.setPixmap(qpix)
            self.drawn.add(i)


class WebViewer(QWidget):
    """A web page (a paper's landing page) in its own window, with back / forward / reload."""

    def __init__(self, url, title, parent):
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(title)
        self.resize(1100, 900)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        bar = QFrame()
        bar.setObjectName("topbar")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(16, 10, 16, 10)
        self.web = QWebEngineView()
        back, fwd, reload = QPushButton("◀"), QPushButton("▶"), QPushButton("⟳")
        for b, tip, slot in ((back, "Back", self.web.back), (fwd, "Forward", self.web.forward),
                             (reload, "Reload", self.web.reload)):
            b.setToolTip(tip)
            b.clicked.connect(slot)
            bl.addWidget(b)
        self.address = QLabel(url)
        self.address.setObjectName("muted")
        self.address.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        browser = QPushButton("Open in browser")
        browser.clicked.connect(lambda: QDesktopServices.openUrl(self.web.url()))
        bl.addWidget(self.address, 1)
        bl.addWidget(browser)
        root.addWidget(bar)
        root.addWidget(self.web, 1)

        self.web.urlChanged.connect(lambda u: self.address.setText(u.toString()))
        self.web.loadProgress.connect(
            lambda pct: self.address.setText(self.web.url().toString() + (f"   · loading {pct}%" if pct < 100 else "")))
        self.web.setUrl(QUrl(url))


class PaperCard(QFrame):
    save_clicked = pyqtSignal(object)
    pdf_clicked = pyqtSignal(object)

    def __init__(self, paper, saved, show_score=True):
        super().__init__()
        self.show_score = show_score
        self.setObjectName("card")
        InkShadow(self, rest=3, lift=8)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(8)

        title = QLabel(html.escape(paper["title"]))
        title.setObjectName("cardTitle")
        title.setWordWrap(True)
        title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(title)

        self.meta = QLabel()
        self.meta.setObjectName("muted")
        self.meta.setWordWrap(True)
        self.score = QLabel()
        self.score.setObjectName("score")
        top = QHBoxLayout()
        top.addWidget(self.meta, 1)
        top.addWidget(self.score, 0, Qt.AlignmentFlag.AlignTop)
        lay.addLayout(top)

        self.abstract = QLabel()
        self.abstract.setWordWrap(True)
        self.abstract.setObjectName("abstract")
        self.abstract.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.abstract.hide()

        row = QHBoxLayout()
        row.setSpacing(8)
        self.toggle = QPushButton("Show abstract ▾")
        self.toggle.setObjectName("refChip")
        self.toggle.clicked.connect(self._toggle)
        self.save = QPushButton("Save paper")
        self.save.clicked.connect(lambda: self.save_clicked.emit(self))
        self.page_btn = QPushButton("Open page")
        self.page_btn.clicked.connect(self._open_page)
        self.pdf_btn = QPushButton("PDF")
        self.pdf_btn.clicked.connect(lambda: self.pdf_clicked.emit(self))
        row.addWidget(self.toggle)
        row.addStretch(1)
        row.addWidget(self.page_btn)
        row.addWidget(self.pdf_btn)
        row.addWidget(self.save)
        lay.addWidget(self.abstract)
        lay.addLayout(row)

        self.set_paper(paper)
        if saved:
            self.set_saved()

    def set_paper(self, paper):
        """Fill in everything that can change when another source finds the same paper."""
        self.paper = paper
        bits = [_short_authors(paper["authors"], paper.get("matched_author"))]
        if paper.get("year"):
            bits.append(str(paper["year"]))
        bits.append(" + ".join(SOURCES.get(s, s) for s in paper["sources"]))
        if paper.get("citations") is not None:
            bits.append(f"{paper['citations']:,} citations")
        if paper.get("upvotes") is not None:
            bits.append(f"▲ {paper['upvotes']} upvotes")
        self.meta.setText("   ·   ".join(html.escape(b) for b in bits))
        has_score = self.show_score and paper.get("score") is not None
        self.score.setText(f"{paper['score']}% match" if has_score else "")
        self.score.setVisible(has_score)
        self.abstract.setText(html.escape(paper["abstract"] or "No abstract available."))
        self.page_btn.setEnabled(bool(paper.get("page_url")))
        pdf = has_pdf(paper)
        tip = ("" if paper.get("pdf_url") else
               "No direct PDF link; Unpaywall will be asked for a free copy." if pdf else
               "No open-access PDF for this paper.")
        self.pdf_btn.setEnabled(pdf)
        self.pdf_btn.setToolTip(tip)
        if self.save.text() == "Save paper":                # leave "Saving…" / "Saved ✓" alone
            self.save.setEnabled(pdf)
            self.save.setToolTip(tip)

    def _open_page(self):
        url = self.paper["page_url"]
        if QWebEngineView is None:
            QDesktopServices.openUrl(QUrl(url))
        else:
            WebViewer(url, self.paper["title"], self.window()).show()

    def _toggle(self):
        vis = not self.abstract.isVisible()
        self.abstract.setVisible(vis)
        self.toggle.setText("Hide abstract ▴" if vis else "Show abstract ▾")

    def set_saving(self, text):
        self.save.setEnabled(False)
        self.save.setText(text)

    def set_saved(self):
        self.save.setEnabled(False)
        self.save.setText("Saved ✓")
        self.save.setToolTip("")

    def reset_save(self):
        self.save.setEnabled(True)
        self.save.setText("Save paper")


class PapersPage(QWidget):
    search_requested = pyqtSignal(str, str, list, int)     # topic, author, sources, limit
    trending_requested = pyqtSignal()
    save_requested = pyqtSignal(object)            # PaperCard
    pdf_requested = pyqtSignal(object)             # paper dict

    def __init__(self):
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        bar = QFrame()
        bar.setObjectName("topbar")
        bl = QVBoxLayout(bar)
        bl.setContentsMargins(24, 14, 24, 14)
        bl.setSpacing(10)

        r1 = QHBoxLayout()
        title = QLabel("Find papers")
        title.setObjectName("h1")
        self.query = QLineEdit()
        self.query.setPlaceholderText("Search papers, e.g. retrieval augmented generation")
        self.author = QLineEdit()
        self.author.setPlaceholderText("Author, e.g. Yann LeCun")
        self.author.setToolTip("Fill in the topic, the author, or both")
        self.search_btn = QPushButton("Search")
        self.search_btn.setObjectName("primary")
        self.search_btn.setFixedHeight(40)
        self.trend_btn = QPushButton("Trending today")
        self.trend_btn.setFixedHeight(40)
        r1.addWidget(title)
        r1.addSpacing(12)
        r1.addWidget(self.query, 2)
        r1.addWidget(self.author, 1)
        r1.addWidget(self.search_btn)
        r1.addWidget(self.trend_btn)
        bl.addLayout(r1)

        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Sources:"))
        self.checks = {}
        for key, name in SOURCES.items():
            cb = QCheckBox(name)
            cb.setChecked(True)
            self.checks[key] = cb
            r2.addWidget(cb)
        r2.addStretch(1)
        r2.addWidget(QLabel("Results per source:"))
        self.limit = QSpinBox()
        self.limit.setRange(3, 50)
        self.limit.setValue(10)
        r2.addWidget(self.limit)
        bl.addLayout(r2)

        self.status = QLabel("Search four sources at once. Duplicates are merged and ranked by how well the abstract matches.")
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        bl.addWidget(self.status)
        root.addWidget(bar)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        self.v = QVBoxLayout(body)
        self.v.setContentsMargins(24, 18, 24, 18)
        self.v.setSpacing(12)
        self.v.addStretch(1)
        self.scroll.setWidget(body)
        root.addWidget(self.scroll, 1)
        self.cards = []

        self.search_btn.clicked.connect(self._search)
        self.query.returnPressed.connect(self._search)
        self.author.returnPressed.connect(self._search)
        self.trend_btn.clicked.connect(self.trending_requested.emit)

    def _search(self):
        q, author = self.query.text().strip(), self.author.text().strip()
        sources = [k for k, cb in self.checks.items() if cb.isChecked()]
        if not q and not author:
            return
        if not sources:
            self.status.setText("Turn on at least one source.")
            return
        self.search_requested.emit(q, author, sources, self.limit.value())

    def set_busy(self, busy, text=None):
        self.search_btn.setEnabled(not busy)
        self.trend_btn.setEnabled(not busy)
        if text:
            self.status.setText(text)

    def clear(self):
        while self.v.count() > 1:                  # everything but the trailing stretch
            # no deleteLater: a card whose save is still running is kept alive by it, then freed
            self.v.takeAt(0).widget().setParent(None)
        self.cards = []
        self.scroll.verticalScrollBar().setValue(0)

    def set_results(self, papers, saved_keys, show_score=True):
        """Papers grouped by the site that found them first; each paper appears once.
        Called again as more sites answer, and nothing already shown moves: a paper a
        later site also found keeps its card (which gains that site's name), and the
        rest are added at the bottom under the new site's heading, best match first."""
        shown = {k: c for c in self.cards for k in c.paper.get("all_keys", [])}
        new, kept, also = [], [], Counter()          # also[site] = papers it found that were already shown
        for p in papers:
            card = next((shown[k] for k in p.get("all_keys", []) if k in shown), None)
            if card is None or card in kept:
                new.append(p)
                continue
            also.update(set(p["sources"]) - set(card.paper["sources"]))
            card.set_paper(p)
            kept.append(card)
        for c in self.cards:
            if c not in kept:                        # rare: two shown papers turned out to be one
                c.setParent(None)                    # see clear(): no deleteLater
        self.cards = kept

        firsts = {p["sources"][0] for p in new}
        for s in [s for s in SOURCES if s in firsts or also[s]]:
            group = [p for p in new if p["sources"][0] == s]
            parts = [SOURCES[s]]
            if group:
                parts.append(f"{len(group)} paper{'s' * (len(group) != 1)}")
            if also[s]:
                parts.append(f"+{also[s]} already listed above")
            head = QLabel("  ·  ".join(parts))
            head.setObjectName("h2")
            self.v.insertWidget(self.v.count() - 1, head)
            for i, p in enumerate(group):
                card = PaperCard(p, bool(saved_keys & set(p.get("all_keys", []))), show_score)
                card.save_clicked.connect(self.save_requested.emit)
                card.pdf_clicked.connect(lambda c: self.pdf_requested.emit(c.paper))
                self.v.insertWidget(self.v.count() - 1, card)
                self.cards.append(card)
                QTimer.singleShot(min(i, 12) * 40, lambda c=card: fade_in(c, 280))

    def refresh_saved(self, saved_keys):
        for c in self.cards:
            if saved_keys & set(c.paper.get("all_keys", [])):
                c.set_saved()


# =====================================================================
#  Settings page
# =====================================================================
class SettingsPage(QWidget):
    applied = pyqtSignal(dict)

    def __init__(self, settings, defaults):
        super().__init__()
        self.settings = settings
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 22, 28, 22)
        root.setSpacing(14)
        title = QLabel("Settings")
        title.setObjectName("h1")
        root.addWidget(title)
        note = QLabel("Search models load from these local folders; answers come from Ollama on this "
                      "computer. Nothing is downloaded.")
        note.setObjectName("muted")
        root.addWidget(note)

        form = QFormLayout()
        form.setVerticalSpacing(14)
        form.setHorizontalSpacing(18)

        self.embed = QLineEdit(settings.value("embed_model", defaults["embed_model"]))
        self.llm = QComboBox()                       # filled by set_models when the page opens
        self.llm.addItems(dict.fromkeys([settings.value("llm_model", defaults["llm_model"]),
                                         defaults["llm_model"]]))
        self.rerank = QLineEdit(settings.value("rerank_model", defaults["rerank_model"]))
        self.use_rerank = QCheckBox("Rerank passages with the cross-encoder (better answers, slower)")
        self.use_rerank.setChecked(settings.value("use_reranker", True, type=bool))
        self.device = QComboBox()
        self.device.addItems(["auto", "cuda", "cpu"])
        self.device.setCurrentText(settings.value("embed_device", "auto"))
        self.topk = QSpinBox()
        self.topk.setRange(1, 20)
        self.topk.setValue(int(settings.value("top_k", 6)))

        form.addRow("Embedding model folder", self._with_browse(self.embed))
        form.addRow("Ollama model", self.llm)
        form.addRow("Reranker model folder", self._with_browse(self.rerank))
        form.addRow("", self.use_rerank)
        form.addRow("Embedding / reranker device", self.device)
        form.addRow("Passages per answer (top-k)", self.topk)
        root.addLayout(form)

        row = QHBoxLayout()
        save = QPushButton("Save settings")
        save.setObjectName("primary")
        save.setFixedHeight(40)
        reset = QPushButton("Reset models")
        reset.setFixedHeight(40)
        self.saved = QLabel("")
        self.saved.setObjectName("muted")
        row.addWidget(save)
        row.addWidget(reset)
        row.addWidget(self.saved)
        row.addStretch(1)
        root.addLayout(row)
        root.addStretch(1)
        save.clicked.connect(self._save)
        reset.clicked.connect(lambda: (self.embed.setText(defaults["embed_model"]),
                                       self.llm.setCurrentText(defaults["llm_model"]),
                                       self.rerank.setText(defaults["rerank_model"])))

    def set_models(self, names):
        """Add the models Ollama has to the list; the selected one stays selected."""
        have = {self.llm.itemText(i) for i in range(self.llm.count())}
        self.llm.addItems([n for n in names if n not in have])

    def _with_browse(self, edit):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        b = QPushButton("Browse…")
        b.clicked.connect(lambda: self._browse(edit))
        h.addWidget(edit, 1)
        h.addWidget(b)
        return w

    def _browse(self, edit):
        d = QFileDialog.getExistingDirectory(self, "Choose model folder", edit.text())
        if d:
            edit.setText(str(Path(d)))

    def values(self):
        return {
            "embed_model": self.embed.text().strip(),
            "llm_model": self.llm.currentText(),
            "rerank_model": self.rerank.text().strip(),
            "use_reranker": self.use_rerank.isChecked(),
            "embed_device": self.device.currentText(),
            "top_k": self.topk.value(),
        }

    def backend_values(self):
        v = self.values()
        v["embed_device"] = None if v["embed_device"] == "auto" else v["embed_device"]
        return v

    def _save(self):
        for k, v in self.values().items():
            self.settings.setValue(k, v)
        self.applied.emit(self.backend_values())
        self.saved.setText("Saved. Changed models reload the next time they're used.")


# =====================================================================
#  Main window
# =====================================================================
class MainWindow(QMainWindow):
    warmed = pyqtSignal(str)           # search model preload finished: "" or the error

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Ujir")
        self.resize(1240, 800)
        self.setMinimumSize(1000, 640)
        self.setAcceptDrops(True)

        self.backend = Backend()
        self.settings = QSettings("Ujir", "App")
        if not self.settings.allKeys():  # carry settings over from the old name, Book Agent
            legacy = QSettings("BookAgent", "App")
            for k in legacy.allKeys():
                self.settings.setValue(k, legacy.value(k))
        self.workers = set()
        self.busy = False              # ask / add / remove (one at a time)
        self.saving = 0                # paper downloads running
        self.warming = 0               # search model preloads running
        self.warm_error = ""           # why the last preload failed
        self.results_query = ""        # the search the Papers page is showing

        central = QWidget()
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        side = PaintedPanel(ASSETS / "sidebar-marble.jpg")
        side.setObjectName("sidebar")
        side.setFixedWidth(216)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(12, 20, 12, 16)
        sl.setSpacing(4)
        brand = QLabel("Ujir")
        brand.setObjectName("brand")
        sl.addWidget(brand)
        sl.addSpacing(20)

        self.stack = QStackedWidget()
        self.ask_page = AskPage()
        self.lib_page = LibraryPage()
        self.pap_page = PapersPage()
        self.set_page = SettingsPage(self.settings, Backend.defaults())
        for p in (self.ask_page, self.lib_page, self.pap_page, self.set_page):
            self.stack.addWidget(p)

        group = QButtonGroup(self)
        group.setExclusive(True)
        for i, name in enumerate(["Ask", "Library", "Papers", "Settings"]):
            b = QPushButton(name)
            b.setObjectName("navBtn")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, i=i: self.stack.setCurrentIndex(i))
            group.addButton(b)
            sl.addWidget(b)
            if i == 0:
                b.setChecked(True)
        self.nav_group = group

        sl.addStretch(1)
        self.status = QLabel("● Ready")
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        sl.addWidget(self.status)

        outer.addWidget(side)
        outer.addWidget(self.stack, 1)
        self.stack.currentChanged.connect(lambda i: fade_in(self.stack.widget(i), 220))
        self.stack.currentChanged.connect(self._list_models)

        self.ask_page.ask_requested.connect(self.on_ask)
        self.lib_page.add_requested.connect(self.on_add)
        self.lib_page.remove_requested.connect(self.on_remove)
        self.pap_page.search_requested.connect(self.on_paper_search)
        self.pap_page.trending_requested.connect(self.on_trending)
        self.pap_page.save_requested.connect(self.on_save_paper)
        self.pap_page.pdf_requested.connect(self.on_open_pdf)
        self.set_page.applied.connect(lambda v: (self.backend.configure(**v), self.warm_up()))
        self.warmed.connect(self._on_warmed)

        self.backend.configure(**self.set_page.backend_values())
        self.refresh_library()
        self.warm_up()

    # ---------- search model preload ----------
    def warm_up(self):
        """Load the search model in the background so the first search, question or
        added PDF doesn't wait ~15 s for it. Nothing waits on this; using the model
        before it's ready just waits for the load already running."""
        def work():
            try:
                self.backend.warm_up()
                self.warmed.emit("")
            except Exception as e:
                self.warmed.emit(str(e) or type(e).__name__)

        self.warming += 1
        self._idle_status()
        threading.Thread(target=work, daemon=True).start()   # daemon: quitting never waits for it

    def _on_warmed(self, err):
        self.warming -= 1
        self.warm_error = err
        self.status.setToolTip(f"The search model could not be loaded:\n{err}" if err else "")
        self._idle_status()

    def _idle_status(self):
        """Status line when no ask / add / remove is running."""
        if self.busy:
            return
        if self.saving:
            text = f"● Saving {self.saving} paper(s)…"
        elif self.warming:
            text = "● Loading the search model…"
        elif self.warm_error:
            text = "● Ready (search model not loaded: see Settings)"
        else:
            text = "● Ready"
        self.status.setText(text)

    # ---------- settings ----------
    def _list_models(self, i):
        """Opening Settings refreshes its list of Ollama models."""
        if self.stack.widget(i) is self.set_page:
            self.run(Worker(self.backend.llm_models), self.set_page.set_models, self.set_page.saved.setText)

    # ---------- helpers ----------
    def run(self, worker, on_done, on_fail):
        self.workers.add(worker)
        worker.done.connect(on_done)
        worker.failed.connect(on_fail)
        worker.finished.connect(lambda w=worker: self.workers.discard(w))
        worker.start()

    def set_busy(self, busy, text=None):
        self.busy = busy
        if busy or text:
            self.status.setText(text or "● Working…")
        else:
            self._idle_status()
        self.ask_page.set_busy(busy)
        self.lib_page.add_btn.setEnabled(not busy)

    def refresh_library(self):
        books, papers = self.backend.list_books(), self.backend.list_papers()
        self.lib_page.set_library(books, papers)
        self.ask_page.set_library(books, papers)
        self.pap_page.refresh_saved(self.backend.saved_keys())

    # ---------- ask ----------
    def on_ask(self, question, scope, doc_id):
        if self.busy:
            return
        self.set_busy(True, "● Thinking…  (the first answer also loads the models)")
        self.ask_page.add_user(question)
        where = {"books": "your books", "papers": "your saved papers", "both": "your library"}[scope]
        bubble = self.ask_page.add_ai(f"_Searching {where}…_")
        w = Worker(self.backend.ask, (question,),
                   {"scope": scope, "doc_id": doc_id, "top_k": self.set_page.values()["top_k"]},
                   with_partial=True)

        def stream(text):
            if self.status.text() != "● Writing the answer…":
                self.status.setText("● Writing the answer…")
            bubble.set_text(text)

        w.partial.connect(stream)

        def done(res):
            text = res["answer"]
            if res.get("notes"):
                text += "\n\n" + "\n".join(f"Note: {n}" for n in res["notes"])
            bubble.set_text(text)
            bubble.add_refs(res["refs"], self.ask_page.panel.show_ref)
            QTimer.singleShot(80, self.ask_page.chat.scroll_bottom)
            self.set_busy(False)

        def fail(err):
            bubble.set_text(f"**Error:** {html.escape(err)}".replace("\n", "  \n"))
            self.set_busy(False)

        self.run(w, done, fail)

    # ---------- library ----------
    def on_add(self, paths):
        paths = [p for p in paths if p.lower().endswith(".pdf")]
        if not paths:
            return
        if self.busy:
            QMessageBox.information(self, "Busy", "Please wait for the current task to finish.")
            return
        self.set_busy(True, "● Adding books…")

        def ingest_many(progress):
            results, errors = [], []
            for i, p in enumerate(paths, 1):
                try:
                    _, status = self.backend.ingest(
                        p, progress=lambda m, pct, i=i: progress(f"({i}/{len(paths)})  {m}", pct))
                    results.append((Path(p).name, status))
                except Exception as e:
                    errors.append(f"{Path(p).name}: {e}")
            return results, errors

        w = Worker(ingest_many, with_progress=True)
        w.progress.connect(self.lib_page.show_progress)

        def finish(res=None):
            self.lib_page.hide_progress()
            self.refresh_library()
            self.set_busy(False)
            if not res:
                return
            results, errors = res
            dups = [n for n, s in results if s == "duplicate"]
            msg = []
            if dups:
                msg.append("Already in your library (skipped):\n" + "\n".join(dups))
            if errors:
                msg.append("Could not add:\n" + "\n\n".join(errors))
            if msg:
                QMessageBox.information(self, "Add books", "\n\n".join(msg))

        def fail(err):
            finish()
            QMessageBox.warning(self, "Could not add book", err)

        self.run(w, finish, fail)

    def on_remove(self, kind, doc_id):
        if self.busy:
            return
        title = self.lib_page.title_of(kind, doc_id)
        if QMessageBox.question(self, f"Remove {kind}", f"Remove '{title}' from the library?") \
                != QMessageBox.StandardButton.Yes:
            return
        self.set_busy(True, "● Removing…")
        fn = self.backend.remove_book if kind == "book" else self.backend.remove_paper
        w = Worker(fn, (doc_id,))

        def finish(_=None):
            self.refresh_library()
            self.set_busy(False)

        self.run(w, finish, lambda e: (finish(), QMessageBox.warning(self, "Error", e)))

    # ---------- papers ----------
    def _show_papers(self, res, label, show_score, final=True):
        papers, errors = res
        self.pap_page.set_results(papers, self.backend.saved_keys(), show_score)
        text = f"{len(papers)} papers {label}."
        if errors:
            text += "   ·   " + "   ".join(f"{SOURCES.get(s, s)} failed: {e}" for s, e in errors.items())
        self.pap_page.set_busy(not final, text)

    def on_paper_search(self, query, author, sources, limit):
        self.results_query = query                       # highlighted when a result's PDF is opened
        self.pap_page.set_busy(True, f"Searching {', '.join(SOURCES[s] for s in sources)}…")
        self.pap_page.clear()
        w = Worker(self.backend.search_papers, (query, sources, limit), {"author": author},
                   with_partial=True)
        w.partial.connect(lambda r: self._show_papers(r, "so far, still searching…", True, final=False))
        names = ", ".join(SOURCES[s] for s in sources)
        by = f"by {author} " if author else ""
        order = "best match" if query else "most cited"
        self.run(w, lambda r: self._show_papers(r, f"{by}from {names}, {order} first under each site", True),
                 lambda e: self.pap_page.set_busy(False, f"Search failed: {e}"))

    def on_trending(self):
        self.results_query = ""
        self.pap_page.set_busy(True, "Loading today's trending papers from Hugging Face…")
        self.pap_page.clear()
        w = Worker(self.backend.trending_papers)
        self.run(w, lambda r: self._show_papers(r, "trending today on Hugging Face, by upvotes", False),
                 lambda e: self.pap_page.set_busy(False, f"Hugging Face failed: {e}"))

    def on_open_pdf(self, paper):
        viewer = PdfViewer(paper, self.results_query, self)
        viewer.show()
        # bound methods: Qt drops the connection if the window is closed before the download ends
        self.run(Worker(self.backend.paper_pdf, (paper,)), viewer.show_pdf, viewer.show_error)

    def on_save_paper(self, card):
        card.set_saving("Downloading…")
        self.saving += 1
        self.status.setText(f"● Saving {self.saving} paper(s)…")
        w = Worker(self.backend.save_paper, (card.paper,), with_progress=True)
        w.progress.connect(lambda m, pct, c=card: c.set_saving(f"Saving… {pct}%"))

        def end():
            self.saving -= 1
            self._idle_status()

        def done(status):
            end()
            card.set_saved()
            self.refresh_library()

        def fail(err):
            end()
            card.reset_save()
            QMessageBox.warning(self, "Could not save paper", f"{card.paper['title']}\n\n{err}")

        self.run(w, done, fail)

    # ---------- drag & drop ----------
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls()]
        pdfs = [p for p in paths if p.lower().endswith(".pdf")]
        if pdfs:
            self.stack.setCurrentIndex(1)
            self.nav_group.buttons()[1].setChecked(True)
            self.on_add(pdfs)

    def closeEvent(self, e):
        if self.workers:
            if QMessageBox.question(self, "Quit", "A task is still running. Quit anyway?") \
                    != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
        for w in list(self.workers):
            w.wait(3000)
        self.backend.close()
        super().closeEvent(e)


if __name__ == "__main__":
    if sys.stdout is None:  # started without a console (pythonw / desktop shortcut): keep errors in a log
        from pathlib import Path
        sys.stdout = sys.stderr = open(Path(__file__).with_name("data") / "app.log", "a", encoding="utf-8", buffering=1)
    if sys.platform == "win32":  # own taskbar entry and icon, not Python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Ujir")
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(str(ASSETS / "ujir.ico")))
    load_fonts()
    app.setFont(QFont(FONT_BODY, 10))
    app.setStyleSheet(STYLE)
    smooth = SmoothScroll(app)
    app.installEventFilter(smooth)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
