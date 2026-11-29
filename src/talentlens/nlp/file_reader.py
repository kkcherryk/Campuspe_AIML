"""Resume file -> text: PDF, Word (.docx), OpenDocument (.odt), RTF, HTML, Markdown and plain text.

The type is decided from the content first, then the file name. Uploads are untrusted, so unpacked size is limited
and XML with a DOCTYPE (entity tricks) is refused. Anything unsupported gets a clear reason, never an empty string.
"""
from __future__ import annotations

import io
import re
import zipfile
from html.parser import HTMLParser
from xml.etree import ElementTree

from talentlens.nlp.pdf_reader import PDFReadError, pdf_to_text

SUPPORTED = "PDF, Word (.docx), ODT, RTF, HTML, Markdown or .txt"
IMAGES = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".heic", ".bmp", ".tif", ".tiff")
MAX_XML = 4 * 1024 * 1024  # unpacked bytes per part
ZIP, OLE, RTF = b"PK\x03\x04", b"\xd0\xcf\x11\xe0", b"{\\rtf"


class FileReadError(PDFReadError):
    """A non-PDF file that can't be read; the message is shown to the user."""


def error_code(e: PDFReadError) -> str:
    return "INVALID_FILE" if isinstance(e, FileReadError) else "INVALID_PDF"


def _part(z: zipfile.ZipFile, name: str) -> ElementTree.Element:
    with z.open(name) as f:
        data = f.read(MAX_XML + 1)
    if len(data) > MAX_XML:
        raise FileReadError("The document is too large once unpacked.")
    if b"<!DOCTYPE" in data or b"\x00" in data:  # NUL: UTF-16 could hide a DOCTYPE from this check
        raise FileReadError("The document contains XML that isn't allowed.")
    return ElementTree.fromstring(data)


def _walk(el: ElementTree.Element, out: list[str]) -> None:
    space, _, tag = el.tag.rpartition("}")
    if tag in ("Fallback", "del", "tracked-changes", "annotation"):  # repeated text boxes, deleted text, comments
        return
    odf = "opendocument" in space and tag in ("p", "h", "span", "a")
    if tag == "t" or odf:
        out.append(el.text or "")
    elif tag in ("tab", "s"):
        out.append(" ")
    elif tag in ("br", "cr", "line-break"):
        out.append("\n")
    for child in el:
        if child.tag.endswith("}tabs"):  # tab stop settings, not text
            continue
        _walk(child, out)
        if odf:
            out.append(child.tail or "")
    if tag in ("p", "h"):
        out.append("\n")


def _office(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = set(z.namelist())
        if "word/document.xml" in names:
            # the name and contact line often sit in the page header
            parts = sorted(n for n in names if re.fullmatch(r"word/header\d+\.xml", n))[:3] + ["word/document.xml"]
        elif "content.xml" in names and "mimetype" in names and b"opendocument.text" in z.open("mimetype").read(100):
            parts = ["content.xml"]
        else:
            raise FileReadError(f"This file type isn't supported. Use {SUPPORTED}.")
        out: list[str] = []
        for p in parts:
            _walk(_part(z, p), out)
    return "".join(out)


_RTF = re.compile(r"\\([a-zA-Z]{1,32})(-?\d{1,10})? ?|\\'([0-9a-fA-F]{2})|\\([^a-zA-Z])|([{}])|([^\\{}\r\n]+)", re.S)
_RTF_SKIP = {"fonttbl", "colortbl", "stylesheet", "info", "pict", "object", "themedata", "datastore", "latentstyles",
             "listtable", "listoverridetable", "rsidtbl", "xmlnstbl", "fldinst", "generator", "pntext", "pn", "pnseclvl"}
_RTF_TEXT = {"par": "\n", "line": "\n", "row": "\n", "sect": "\n", "page": "\n", "cell": " ", "tab": " ", "bullet": "•",
             "endash": "–", "emdash": "—", "lquote": "'", "rquote": "'", "ldblquote": '"', "rdblquote": '"'}
_RTF_SYMBOL = {"~": " ", "_": "-", "-": "", "\r": "\n", "\n": "\n", "\\": "\\", "{": "{", "}": "}"}


def _rtf(data: bytes) -> str:
    out, stack, skip, uc, pending = [], [], False, 1, 0
    for word, num, hexa, sym, brace, text in _RTF.findall(data.decode("latin-1")):
        if brace:
            pending = 0
            if brace == "{":
                stack.append((skip, uc))
            else:
                skip, uc = stack.pop() if stack else (False, 1)
        elif word == "uc":
            uc = int(num or 1)
        elif word == "u" and num:  # a unicode character, followed by `uc` stand-in characters to ignore
            if not skip:
                out.append(chr(int(num) % 65536))
            pending = uc
        elif word:
            skip = skip or word in _RTF_SKIP
            if not skip:
                out.append(_RTF_TEXT.get(word, ""))
        elif hexa:
            if pending:
                pending -= 1
            elif not skip:
                out.append(bytes([int(hexa, 16)]).decode("cp1252", errors="replace"))
        elif sym:
            skip = skip or sym == "*"
            if not skip:
                out.append(_RTF_SYMBOL.get(sym, ""))
        elif text:
            drop = min(pending, len(text))
            pending -= drop
            if not skip:
                out.append(text[drop:])
    return "".join(out).encode("utf-16", "surrogatepass").decode("utf-16", "replace")  # joins emoji halves


class _Html(HTMLParser):
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "ul", "ol", "table", "header"}
    HIDDEN = {"script", "style", "title", "template"}

    def __init__(self):
        super().__init__()
        self.out: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        self.hidden += tag in self.HIDDEN
        self.out.append("\n" if tag in self.BLOCK else " " if tag in ("td", "th") else "")

    def handle_endtag(self, tag):
        if tag in self.HIDDEN:
            self.hidden = max(0, self.hidden - 1)
        self.out.append("\n" if tag in self.BLOCK else "")

    def handle_data(self, data):
        if not self.hidden:
            self.out.append(re.sub(r"\s+", " ", data))


def _html(text: str) -> str:
    p = _Html()
    p.feed(text)
    p.close()
    return "".join(p.out)


def _plain(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    if b"\x00" in data:
        raise FileReadError(f"This doesn't look like a text file. Use {SUPPORTED}.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _read(data: bytes, ext: str) -> str:
    if ext == ".pages" or data.startswith(OLE):
        raise FileReadError("This format (old Word .doc, Pages or a password-protected file) can't be read. "
                            "Save it as .docx or PDF and try again.")
    if ext in IMAGES:
        raise FileReadError("Images can't be read (no OCR). Upload the original document or paste the text.")
    if data.startswith(ZIP):
        text = _office(data)
    elif data.startswith(RTF):
        text = _rtf(data)
    elif ext in (".html", ".htm"):
        text = _html(_plain(data))
    elif ext == ".md":
        text = _plain(data)
    else:
        raise FileReadError(f"This file can't be read as a resume. Use {SUPPORTED}.")
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t\xa0]+", " ", text))


def file_to_text(data: bytes, filename: str = "") -> str:
    """Raises PDFReadError / FileReadError with a readable reason. Unnamed, unrecognised content counts as a bad PDF."""
    ext = "." + filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if data.startswith(b"%PDF") or (ext in ("", ".pdf") and not data.startswith((ZIP, OLE, RTF))):
        return pdf_to_text(data)
    if not data:
        raise FileReadError("The uploaded file is empty.")
    try:
        text = _plain(data) if ext == ".txt" else _read(data, ext)
    except PDFReadError:
        raise
    except Exception as e:  # damaged archive, broken XML, absurd nesting
        raise FileReadError("The file could not be read. It may be damaged or password-protected.") from e
    if not text.strip():
        raise FileReadError("No readable text found in the file.")
    return text
