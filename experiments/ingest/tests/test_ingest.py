"""Phase 1 readers on small hand-built files (no outside tools needed). The cross-format check on a real book is
equivalence.py; these pin the structure, the locations and the loss report."""
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import adapters as A  # noqa: E402
import canon  # noqa: E402
import ingest  # noqa: E402

WNS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def wp(text, style=None, italic=None):
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    if italic:
        a, b, c = text.partition(italic)
        runs = f'<w:r><w:t xml:space="preserve">{a}</w:t></w:r><w:r><w:rPr><w:i/></w:rPr><w:t>{b}</w:t></w:r>' \
               f'<w:r><w:t xml:space="preserve">{c}</w:t></w:r>'
    else:
        runs = f'<w:r><w:t xml:space="preserve">{text}</w:t></w:r>'
    return f"<w:p>{ppr}{runs}</w:p>"


def make_docx(path):
    body = "".join([
        wp("Cast", "Heading1"), wp("Brutus, a praetor."),
        wp("Act 1: Foundations", "Heading1"),
        wp("Chapter 1"), wp("Soft Chain", "Heading2"),
        wp("Cassius smiled with his teeth.", italic="teeth"),
        '<w:p><w:r><w:t xml:space="preserve">He counted the guests</w:t></w:r><w:r><w:footnoteReference w:id="2"/></w:r>'
        '<w:del w:id="9"><w:r><w:delText> twice</w:delText></w:r></w:del><w:r><w:t>.</w:t></w:r></w:p>',
        '<w:p><w:commentRangeStart w:id="0"/><w:r><w:t>The door opened by itself.</w:t></w:r>'
        '<w:commentRangeEnd w:id="0"/></w:p>',
        '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Year</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Event</w:t></w:r></w:p>'
        '</w:tc></w:tr><w:tr><w:tc><w:p><w:r><w:t>44 BC</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>The Ides</w:t>'
        '</w:r></w:p></w:tc></w:tr></w:tbl>',
        '<w:p><w:r><w:drawing><wp:docPr xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"'
        ' id="1" name="Picture 1" descr="A map of Rome"/></w:drawing></w:r></w:p>',
        wp("Chapter 2"), wp("Lupercalia", "Heading2"), wp("Antony liked the Lupercalia."),
        wp("Historical Note", "Heading1"), wp("The spine of this book is history."),
    ])
    styles = (f'<w:styles {WNS}><w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/>'
              '</w:style><w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/></w:style>'
              '</w:styles>')
    notes = (f'<w:footnotes {WNS}><w:footnote w:type="separator" w:id="-1"><w:p/></w:footnote>'
             '<w:footnote w:id="2"><w:p><w:r><w:t>Plutarch says nine.</w:t></w:r></w:p></w:footnote></w:footnotes>')
    comments = (f'<w:comments {WNS}><w:comment w:id="0" w:author="Editor"><w:p><w:r><w:t>Too convenient?</w:t></w:r>'
                '</w:p></w:comment></w:comments>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", f"<w:document {WNS}><w:body>{body}<w:sectPr/></w:body></w:document>")
        z.writestr("word/styles.xml", styles)
        z.writestr("word/footnotes.xml", notes)
        z.writestr("word/comments.xml", comments)


def make_epub(path):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml", '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                   '<rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>')
        z.writestr("OEBPS/content.opf", '<package xmlns="http://www.idpf.org/2007/opf" '
                   'xmlns:dc="http://purl.org/dc/elements/1.1/"><metadata><dc:title>Ides</dc:title></metadata>'
                   '<manifest><item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>'
                   '<item id="c2" href="c2.xhtml" media-type="application/xhtml+xml"/></manifest>'
                   '<spine><itemref idref="c2"/><itemref idref="c1"/></spine></package>')
        z.writestr("OEBPS/c2.xhtml", "<html><body><h1>Chapter 1: Soft Chain</h1><p>Cassius <em>smiled</em>."
                   "</p><p>See note<a href='#n1'>1</a>.</p><aside epub:type='footnote' id='n1'><p>1. A note.</p>"
                   "</aside></body></html>")
        z.writestr("OEBPS/c1.xhtml", "<html><body><h1>Chapter 2: Lupercalia</h1><p>Antony liked it.</p>"
                   "<ul><li>one</li><li>two</li></ul></body></html>")


class TestDocx(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        make_docx(self.d / "book.docx")
        self.doc = ingest.load(self.d / "book.docx")

    def test_structure_and_locations(self):
        heads = [b["text"] for b in self.doc["blocks"] if b["type"] == "heading"]
        self.assertEqual(heads, ["Cast", "Act 1: Foundations", "Chapter 1: Soft Chain", "Chapter 2: Lupercalia",
                                 "Historical Note"])
        self.assertEqual(self.doc["metadata"]["chapters"], [1, 2])
        by_text = {b["text"]: b for b in self.doc["blocks"]}
        self.assertTrue(by_text["Brutus, a praetor."]["loc"]["apparatus"])
        self.assertEqual(by_text["Cassius smiled with his teeth."]["loc"], {"chapter": 1, "para": 1})
        self.assertEqual(by_text["Antony liked the Lupercalia."]["loc"], {"chapter": 2, "para": 1})
        self.assertTrue(by_text["The spine of this book is history."]["loc"]["apparatus"])

    def test_nothing_lost_silently(self):
        b = {x["text"]: x for x in self.doc["blocks"]}
        self.assertEqual(b["Cassius smiled with his teeth."]["marks"], [[24, 29, "italic"]])
        self.assertIn("He counted the guests[^2].", b)
        self.assertEqual(b["He counted the guests[^2]."]["attrs"]["deleted"], [" twice"])
        fn = [x for x in self.doc["blocks"] if x["type"] == "footnote"]
        self.assertEqual((fn[0]["ref"], fn[0]["text"]), ("2", "Plutarch says nine."))
        cm = [x for x in self.doc["blocks"] if x["type"] == "comment"][0]
        self.assertEqual((cm["author"], cm["text"], cm["anchor"]), ("Editor", "Too convenient?", "The door opened by itself."))
        tb = [x for x in self.doc["blocks"] if x["type"] == "table"][0]
        self.assertEqual(tb["rows"], [["Year", "Event"], ["44 BC", "The Ides"]])
        img = [x for x in self.doc["blocks"] if x["type"] == "image"][0]
        self.assertEqual(img["alt"], "A map of Rome")
        lost = {x["what"] for x in self.doc["losses"]}
        self.assertTrue({"image", "tracked deletion"} <= lost, lost)

    def test_markdown_keeps_what_the_corpus_needs(self):
        md = canon.to_markdown(self.doc)
        self.assertIn("## Chapter 1: Soft Chain", md)
        self.assertIn("*teeth*", md)
        self.assertIn("| 44 BC | The Ides |", md)
        self.assertIn("[^2]: Plutarch says nine.", md)
        self.assertIn("Too convenient?", md)

    def test_detects_by_content_not_name(self):
        (self.d / "renamed.bin").write_bytes((self.d / "book.docx").read_bytes())
        self.assertEqual(A.detect(self.d / "renamed.bin"), "docx")


class TestOthers(unittest.TestCase):
    def test_epub_spine_order_footnotes_lists(self):
        d = Path(tempfile.mkdtemp())
        make_epub(d / "b.epub")
        doc = ingest.load(d / "b.epub")
        heads = [b["text"] for b in doc["blocks"] if b["type"] == "heading"]
        self.assertEqual(heads, ["Chapter 1: Soft Chain", "Chapter 2: Lupercalia"])   # spine, not file name order
        self.assertEqual(doc["metadata"]["title"], "Ides")
        self.assertEqual([b["text"] for b in doc["blocks"] if b["type"] == "footnote"], ["A note."])
        self.assertEqual([b["text"] for b in doc["blocks"] if b["type"] == "list_item"], ["one", "two"])
        p = next(b for b in doc["blocks"] if b["text"].startswith("Cassius"))
        self.assertEqual(p["marks"], [[8, 14, "italic"]])

    def test_html_tables_and_chapter_lines(self):
        d = Path(tempfile.mkdtemp())
        (d / "x.html").write_text("<html><head><title>T</title><style>p{}</style></head><body><p>Chapter 3</p>"
                                  "<h2>Debt</h2><p>Caesar had the verdict.<br>Next line.</p><table><tr><th>a</th>"
                                  "<th>b</th></tr><tr><td>1</td><td>2</td></tr></table></body></html>")
        doc = ingest.load(d / "x.html")
        self.assertEqual(doc["blocks"][0]["text"], "Chapter 3: Debt")
        self.assertEqual(doc["blocks"][1]["text"], "Caesar had the verdict.\nNext line.")
        self.assertEqual(doc["blocks"][2]["rows"], [["a", "b"], ["1", "2"]])

    def test_later_phase_formats_say_so(self):
        d = Path(tempfile.mkdtemp())
        (d / "a.mp3").write_bytes(b"ID3\x00\x00")
        with self.assertRaises(A.Unsupported) as e:
            ingest.load(d / "a.mp3")
        self.assertIn("phase 3", str(e.exception))

    def test_broken_file_is_reported_not_raised_raw(self):
        d = Path(tempfile.mkdtemp())
        (d / "bad.docx").write_bytes(b"PK\x03\x04 not a zip")
        with self.assertRaises(A.Unsupported):
            ingest.load(d / "bad.docx")


if __name__ == "__main__":
    unittest.main()
