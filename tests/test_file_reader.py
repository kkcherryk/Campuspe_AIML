"""Every supported upload type gives the same resume text; everything else gives a clear reason."""
import io
import zipfile

import pytest
from fastapi.testclient import TestClient

from talentlens.api.app import app
from talentlens.inference.predict import predict
from talentlens.nlp.file_reader import FileReadError, file_to_text

LINES = ["Asha Rao", "Summary", "Backend developer with 4 years of experience in Python, C++ & Django.", "Experience",
         "Developer, Acme, 2020 – 2024", "Built REST APIs with Docker and PostgreSQL", "Education", "B.Tech Computer Science, 2020"]
TEXT = "\n".join(LINES)
XML = [x.replace("&", "&amp;") for x in LINES]
JD = "Backend Developer. Requirements: 3+ years of experience, Python, Django and Docker. Bachelor's degree required."


def _zip(parts):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in parts.items():
            z.writestr(k, v)
    return b.getvalue()


def _docx(body):
    return _zip({"word/document.xml": f'<w:document xmlns:w="http://w" xmlns:mc="http://mc"><w:body>{body}</w:body></w:document>'})


FILES = {
    "cv.docx": _docx("".join(f"<w:p><w:pPr><w:tabs><w:tab/></w:tabs></w:pPr><w:r><w:t>{x[:4]}</w:t></w:r><w:r><w:t>{x[4:]}</w:t></w:r></w:p>"
                             for x in XML)),
    "cv.odt": _zip({"mimetype": "application/vnd.oasis.opendocument.text",
                    "content.xml": '<o xmlns:t="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
                                   + "".join(f"<t:p>{x[:2]}<t:span>{x[2:4]}</t:span>{x[4:]}</t:p>" for x in XML) + "</o>"}),
    "cv.rtf": ("{\\rtf1\\ansi{\\fonttbl{\\f0 Arial;}}{\\*\\generator Word;}"
               + "".join(x.replace("–", "\\u8211?") + "\\par\r\n" for x in LINES) + "}").encode(),
    "cv.html": ("<html><head><title>no</title><style>p{}</style></head><body>" + "".join(f"<p>{x}</p>" for x in XML)
                + "<script>var x=1</script></body></html>").encode(),
    "cv.md": TEXT.encode(),
    "cv.txt": TEXT.encode(),
    "CV.TXT": TEXT.encode("utf-16"),
    "old.txt": TEXT.encode("cp1252"),
}


@pytest.mark.parametrize("name", FILES)
def test_same_text_from_every_type(name):
    assert [x.strip() for x in file_to_text(FILES[name], name).splitlines() if x.strip()] == LINES


def test_all_types_give_the_same_prediction_through_the_api():
    want = predict(TEXT, JD)
    with TestClient(app) as c:
        for name, data in FILES.items():
            r = c.post("/api/predict_file", files={"file": (name, data)}, data={"job_description": JD}).json()
            assert (r["matching_score"], r["suitability"]) == (want["matching_score"], want["suitability"]), name
        ranked = c.post("/api/rank", files=[("files", f) for f in FILES.items()], data={"job_description": JD}).json()
        assert len(ranked["ranked"]) == len(FILES) and not ranked["errors"]
        bad = c.post("/api/predict_file", files={"file": ("cv.doc", b"\xd0\xcf\x11\xe0xx")}, data={"job_description": JD}).json()
        assert bad["status"] == "error" and bad["error"]["code"] == "INVALID_FILE" and ".docx" in bad["error"]["message"]


def test_docx_text_boxes_are_read_once_and_deleted_text_never():
    body = ("<w:p><mc:AlternateContent><mc:Choice><w:p><w:r><w:t>Python</w:t></w:r></w:p></mc:Choice>"
            "<mc:Fallback><w:p><w:r><w:t>Python</w:t></w:r></w:p></mc:Fallback></mc:AlternateContent></w:p>"
            "<w:p><w:del><w:r><w:delText>Java</w:delText></w:r></w:del><w:r><w:t>SQL</w:t><w:br/><w:t>AWS</w:t></w:r></w:p>")
    assert file_to_text(_docx(body), "a.docx").split() == ["Python", "SQL", "AWS"]


def test_predict_accepts_docx_bytes():
    assert predict(FILES["cv.docx"], JD)["status"] == "ok"


@pytest.mark.parametrize("name,data", [
    ("a.docx", b""), ("a.docx", b"not a zip"), ("a.docx", b"PK\x03\x04broken"), ("a.docx", _zip({"hello.xml": "x"})),
    ("a.docx", _docx("")), ("a.doc", b"\xd0\xcf\x11\xe0\xa1\xb1"), ("a.png", b"\x89PNG\r\n"), ("a.jpg", b"\xff\xd8"),
    ("a.exe", b"MZ\x00\x01"), ("a.txt", b"abc\x00\x01\x02"), ("a.xlsx", _zip({"xl/workbook.xml": "x"})),
    ("bomb.docx", _zip({"word/document.xml": "<a>" + " " * (9 * 1024 * 1024) + "</a>"})),
    ("entity.docx", _zip({"word/document.xml": '<!DOCTYPE a [<!ENTITY x "boom">]><a>&x;</a>'})),
    ("deep.docx", _zip({"word/document.xml": "<a>" * 20000 + "</a>" * 20000})),
    ("broken.docx", _docx("<w:p>")), ("a.pages", _zip({"Index.zip": "x"})),
], ids=lambda v: v if isinstance(v, str) else "")
def test_bad_files_get_a_reason_and_never_crash(name, data):
    with pytest.raises(FileReadError) as e:
        file_to_text(data, name)
    assert len(str(e.value)) > 15
