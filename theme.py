# theme.py: look and feel of the whole app.
#
# Direction: a 90's comic read under moonlight. The sidebar carries an indigo
# marble texture; everything else is quiet indigo with plain chat text. Titles,
# buttons, tabs and all reading text are set in comic lettering (Bangers).
# The signature is a hard, unblurred ink shadow (like a comic panel) that pops up
# on hover with a little overshoot and presses flat on click.
# One accent, a comic yellow, marks each page's primary action and the selection.
from pathlib import Path

from PyQt6.QtCore import QEasingCurve, QEvent, QObject, QPointF, QPropertyAnimation, Qt
from PyQt6.QtGui import QColor, QFontDatabase, QLinearGradient, QPainter, QPixmap
from PyQt6.QtWidgets import (QAbstractScrollArea, QApplication, QFrame, QGraphicsDropShadowEffect,
                             QGraphicsOpacityEffect, QPushButton)

# ======================= FONTS =======================
ASSETS = Path(__file__).parent / "assets"
FONT_DIR = Path(__file__).parent / "fonts"   # extra .ttf / .otf files are loaded from here
FONT_BODY = "Bangers"                        # bold 90's comic lettering everywhere, one weight only (SIL OFL)
FONT_HEAD = "Bangers"                        # titles: same family, larger
# (fonts/ also holds Comic Neue, a calmer comic face: set FONT_BODY = "Comic Neue" for plainer reading text)
FONT_MONO = "Consolas"                       # figures and meta


def load_fonts():
    """Call once after QApplication is created. Prints the real family names it finds."""
    files = list(FONT_DIR.glob("*.ttf")) + list(FONT_DIR.glob("*.otf"))
    for f in sorted(files):
        fid = QFontDatabase.addApplicationFont(str(f))
        if fid == -1:
            print(f"Could not load {f.name}")
        else:
            print(f"{f.name} -> {QFontDatabase.applicationFontFamilies(fid)}")


# ======================= PALETTE =======================
PALETTE = {
    # moonlit indigo ramp, sampled from the sidebar marble
    "bg": "#10153A",          # page
    "bg2": "#0C102E",         # side panel
    "surface": "#171E4F",     # inputs, cards
    "surface2": "#212A66",    # hover, selection
    "line": "rgba(226,230,255,0.08)",
    "line2": "rgba(226,230,255,0.15)",
    "line3": "rgba(226,230,255,0.32)",
    # text roles
    "text": "#EFF1FF",
    "text2": "#B4BBEE",
    "muted": "#7C84C6",
    # one accent
    "accent": "#FFD23F",
    "accent_l": "#FFDD6B",
    "accent_d": "#E8B923",
    # ink (the hard shadows) and paper (tooltips read like comic captions)
    "ink": "#02050F",
    "paper": "#F4F0E5",
    "paper_ink": "#1A1F2E",
}

_STYLE = """
QWidget { background:@bg; color:@text; font-family:@font_body; font-size:17px; letter-spacing:0.5px; }
/* Bangers has a single weight: keep it at 400 so Qt never fakes a bold */
QLabel { background:transparent; }
#sidebar { border-right:1px solid @line2; }
#sidebar QLabel, #sidebar QPushButton { background:transparent; }
#brand { font-family:@font_head; font-size:32px; font-weight:400; letter-spacing:1px; color:white; padding-left:12px; }
#sidebar #muted { color:@text; }
#h1 { font-family:@font_head; font-size:30px; font-weight:400; letter-spacing:1px; color:@text; }
#h2 { font-family:@font_head; font-size:21px; font-weight:400; letter-spacing:1px; color:@text; }
#muted { color:@text2; font-size:14px; }
#topbar { background:@bg; border-bottom:1px solid @line; }
#inputbar { background:@bg; border-top:1px solid @line; }
#panel { background:@bg2; border-left:1px solid @line; }

QPushButton { background:@surface; border:1px solid @line2; border-radius:8px;
              padding:8px 16px; color:@text; font-family:@font_head; font-size:17px;
              font-weight:400; letter-spacing:1px; }
QPushButton:hover { background:rgba(255,210,63,0.10); border-color:@accent; color:@accent; }
QPushButton:pressed { background:@bg2; }
QPushButton:focus { border-color:@accent; }
QPushButton:disabled { color:@muted; background:transparent; border-color:@line; }

QPushButton#primary { background:@accent; border:2px solid @ink; color:@ink; }
QPushButton#primary:hover { background:@accent_l; }
QPushButton#primary:pressed { background:@accent_d; }
QPushButton#primary:disabled { background:@surface; color:@muted; border-color:@line2; }

QPushButton#navBtn { text-align:left; padding:8px 12px; border:none; border-radius:8px;
                     color:@text; font-size:21px; }
QPushButton#navBtn:hover { background:rgba(6,8,30,0.50); color:white; }
QPushButton#navBtn:checked { background:rgba(6,8,30,0.75); color:@accent; }

QPushButton#refChip { text-align:left; background:transparent; border:1px solid @line2;
                      border-radius:8px; padding:4px 12px; color:@text2; font-size:15px; }
QPushButton#refChip:hover { color:@accent; border-color:@accent; background:rgba(255,210,63,0.08); }

#card { background:@surface; border:1px solid @line2; border-radius:12px; }
#card:hover { background:@surface2; border-color:@line3; }
#cardTitle { font-family:@font_head; font-size:21px; letter-spacing:1px; color:@text; }
#abstract { color:@text2; padding:4px 0; }
#score { color:@text2; font-size:15px; padding-left:12px; }

QCheckBox { spacing:8px; background:transparent; }
QCheckBox::indicator { width:14px; height:14px; border:1px solid @line3; border-radius:4px; background:@surface; }
QCheckBox::indicator:hover { border-color:@text2; }
QCheckBox::indicator:checked { background:@text; border:3px solid @surface; }

/* chat: plain text with a speaker label; your question reads as a bold line */
#userMsg, #aiMsg { background:transparent; border:none; }
#speaker { font-family:@font_head; font-size:16px; letter-spacing:1px; color:@muted; }
#aiMsg #speaker { color:@accent; }
#userMsg #msgText { font-size:23px; letter-spacing:1px; color:@text; }
#aiMsg #msgText { font-size:18px; color:@text; }

QPlainTextEdit, QLineEdit, QSpinBox, QComboBox, QListWidget, QTextBrowser {
    background:@surface; border:1px solid @line2; border-radius:8px; padding:8px;
    selection-background-color:@accent; selection-color:@ink; }
QTextBrowser#sourceView { background:@bg2; border:none; padding:4px; }
QPlainTextEdit:focus, QLineEdit:focus, QSpinBox:focus, QComboBox:focus { border-color:@accent; }
QSpinBox::up-button, QSpinBox::down-button { width:0; border:none; }
QComboBox::drop-down { border:none; width:28px; }
QComboBox::down-arrow { image:url(@chevron); width:14px; height:14px; }
QComboBox QAbstractItemView { background:@surface; border:1px solid @line2; outline:none;
                              selection-background-color:@surface2; selection-color:@text; }
QListWidget::item { padding:12px; border-radius:8px; }
QListWidget::item:hover { background:@surface2; }
QListWidget::item:selected { background:@surface2; color:@accent; }

QProgressBar { background:@surface2; border:none; border-radius:4px; }
QProgressBar::chunk { background:@accent; border-radius:4px; }
QScrollArea { border:none; }
QScrollBar:vertical { background:transparent; width:10px; margin:2px; }
QScrollBar::handle:vertical { background:rgba(233,237,247,0.14); border-radius:3px; min-height:32px; }
QScrollBar::handle:vertical:hover { background:rgba(233,237,247,0.30); }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background:transparent; }
QSplitter::handle { background:@line2; width:1px; }
QToolTip { background:@paper; color:@paper_ink; border:2px solid @ink; padding:4px 8px; }
QMessageBox { background:@bg; }
"""


def build_style():
    tokens = dict(PALETTE)
    tokens["font_body"] = f'"{FONT_BODY}"'
    tokens["font_head"] = f'"{FONT_HEAD}", "{FONT_BODY}"'
    tokens["font_mono"] = f'"{FONT_MONO}", monospace'
    tokens["chevron"] = (Path(__file__).parent / "assets" / "chevron-down.svg").as_posix()
    s = _STYLE
    for k in sorted(tokens, key=len, reverse=True):      # longest first (@accent_l before @accent)
        s = s.replace("@" + k, tokens[k])
    return s


STYLE = build_style()

EASE = QEasingCurve.Type.OutCubic
POP = QEasingCurve.Type.OutBack            # hover lift overshoots a little, then settles


# ======================= SIGNATURE: ink shadow =======================
class InkShadow(QObject):
    """A hard comic shadow under a widget: lifts on hover, presses flat on click."""

    def __init__(self, widget, rest=3, lift=6):
        super().__init__(widget)
        self.w, self.rest, self.lift = widget, rest, lift
        widget.setAttribute(Qt.WidgetAttribute.WA_Hover)
        widget.installEventFilter(self)
        widget._ink = self                    # fade_in puts the shadow back when it finishes
        self.apply()

    def apply(self):
        self.fx = QGraphicsDropShadowEffect(self.w)
        self.fx.setBlurRadius(0)
        self.fx.setColor(QColor(PALETTE["ink"]))
        self.fx.setOffset(self.rest, self.rest)
        self.w.setGraphicsEffect(self.fx)
        self.anim = QPropertyAnimation(self.fx, b"offset", self.fx)

    def _to(self, d):
        if self.w.graphicsEffect() is not self.fx:      # a fade-in is running on this widget
            return
        lifting = d > self.fx.offset().x()
        self.anim.stop()
        self.anim.setDuration(220 if lifting else 120)
        self.anim.setEasingCurve(POP if lifting else EASE)
        self.anim.setStartValue(self.fx.offset())
        self.anim.setEndValue(QPointF(d, d))
        self.anim.start()

    def eventFilter(self, obj, e):
        t = e.type()
        if t == QEvent.Type.Enter and obj.isEnabled():
            self._to(self.lift)
        elif t == QEvent.Type.Leave:
            self._to(self.rest)
        elif t == QEvent.Type.MouseButtonPress and obj.isEnabled():
            self._to(1)
        elif t == QEvent.Type.MouseButtonRelease:
            self._to(self.lift if obj.underMouse() else self.rest)
        elif t == QEvent.Type.EnabledChange:
            self._to(self.rest)
        return False


class InkButton(QPushButton):
    """Every button in the app. Primary buttons rest on an ink shadow that pops on hover.
    Other buttons hover with colour only: Qt can't draw a graphics effect inside a
    parent that has one (the paper cards), so they must not carry a shadow."""

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def showEvent(self, e):
        # the object name is set after construction, so decide on first show
        if self.objectName() == "primary" and not hasattr(self, "_ink"):
            InkShadow(self, rest=3, lift=6)
        super().showEvent(e)


# ======================= THE PAINTING =======================
class PaintedPanel(QFrame):
    """A panel painted with an image, scaled to cover, darkened toward the bottom so
    the text on it stays readable."""

    def __init__(self, image):
        super().__init__()
        self.pix = QPixmap(str(image))

    def paintEvent(self, e):
        p = QPainter(self)
        r = self.rect()
        if not self.pix.isNull():
            scaled = self.pix.scaled(r.size(), Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                                     Qt.TransformationMode.SmoothTransformation)
            p.drawPixmap(r.x() - (scaled.width() - r.width()) // 2, 0, scaled)
        shade = QLinearGradient(0, 0, 0, r.height())
        shade.setColorAt(0.0, QColor(6, 8, 30, 150))    # calm the bright top under the brand
        shade.setColorAt(0.5, QColor(6, 8, 30, 50))
        shade.setColorAt(1.0, QColor(6, 8, 30, 150))
        p.fillRect(r, shade)
        super().paintEvent(e)


# ======================= MOTION =======================
class SmoothScroll(QObject):
    """App-wide event filter: mouse wheel notches glide instead of jumping.
    Touchpads (pixel deltas) and modified wheels keep their native behaviour."""

    def eventFilter(self, obj, e):
        if (e.type() != QEvent.Type.Wheel or not e.pixelDelta().isNull()
                or e.modifiers() != Qt.KeyboardModifier.NoModifier):
            return False
        area = obj.parent()
        if not isinstance(area, QAbstractScrollArea) or obj is not area.viewport():
            return False
        bar, dy = area.verticalScrollBar(), e.angleDelta().y()
        if not dy or bar.maximum() == bar.minimum():
            return False
        anim = bar.findChild(QPropertyAnimation, "glide")
        if anim is None:
            anim = QPropertyAnimation(bar, b"value", bar)
            anim.setObjectName("glide")
            anim.setDuration(260)
            anim.setEasingCurve(EASE)
        running = anim.state() == QPropertyAnimation.State.Running
        start = anim.endValue() if running else bar.value()
        step = bar.singleStep() * QApplication.wheelScrollLines() * dy / 120
        target = max(bar.minimum(), min(bar.maximum(), int(start - step)))
        anim.stop()
        anim.setStartValue(bar.value())
        anim.setEndValue(target)
        anim.start()
        return True


def fade_in(widget, ms=280):
    """Fade a widget in once when it appears (bubbles, cards, pages)."""
    fx = QGraphicsOpacityEffect(widget)
    widget.setGraphicsEffect(fx)
    anim = QPropertyAnimation(fx, b"opacity", widget)
    anim.setDuration(ms)
    anim.setStartValue(0.0)
    anim.setEndValue(1.0)
    anim.setEasingCurve(EASE)

    def done():
        widget.setGraphicsEffect(None)
        ink = getattr(widget, "_ink", None)
        if ink is not None:
            ink.apply()

    anim.finished.connect(done)
    anim.start()
    widget._fade_anim = anim      # keep a reference so it isn't garbage-collected
