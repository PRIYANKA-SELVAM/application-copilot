"""Cover-letter files: Word (.docx) and PDF.

The PDF uses the built-in Helvetica font with plain ASCII punctuation, so the text copies
and parses cleanly (no "ﬁ"/"ﬂ" ligature glyphs, no missing-glyph boxes). Contact details
are added here, locally, after the model step.
"""

import datetime as dt
import io
import unicodedata
from xml.sax.saxutils import escape

PUNCTUATION = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": " - ",
               "\u2026": "...", "\u00a0": " ", "\u2022": "-", "\u00b7": "|", "\u200b": ""}


def plain_text(text):
    """NFKC (splits ligatures like 'ﬁ' into 'fi'), ASCII punctuation, drop anything else non-ASCII."""
    text = unicodedata.normalize("NFKC", text or "")
    text = "".join(PUNCTUATION.get(ch, ch) for ch in text)
    text = unicodedata.normalize("NFKD", text)
    return text.encode("ascii", "ignore").decode("ascii")


def letter_parts(letter_body, job, contact, date=None):
    date = date or dt.date.today()
    name = contact.get("name") or ""
    contact_line = " | ".join(x for x in [contact.get("location"), contact.get("email"), contact.get("phone"),
                                           *contact.get("links", [])[:3]] if x)
    role = job.get("role", "")
    if job.get("job_id"):
        role += f" (Job ID {job['job_id']})"
    paragraphs = [p.strip() for p in (letter_body or "").split("\n\n") if p.strip()]
    return {
        "name": plain_text(name),
        "contact": plain_text(contact_line),
        "date": date.strftime("%B %d, %Y").replace(" 0", " "),
        "recipient": plain_text(f"Hiring Team, {job.get('company', '')}"),
        "subject": plain_text(f"Re: {role}"),
        "paragraphs": [plain_text(p) for p in paragraphs],
        "closing": "Sincerely,",
    }


def cover_letter_docx(parts):
    from docx import Document
    from docx.shared import Inches, Pt

    doc = Document()
    doc.core_properties.author = parts["name"]
    doc.core_properties.title = parts["subject"]
    doc.core_properties.comments = ""
    for section in doc.sections:
        section.top_margin = section.bottom_margin = Inches(0.9)
        section.left_margin = section.right_margin = Inches(1)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(8)
    if parts["name"]:
        run = doc.add_paragraph().add_run(parts["name"])
        run.bold = True
        run.font.size = Pt(15)
    if parts["contact"]:
        doc.add_paragraph(parts["contact"])
    doc.add_paragraph(parts["date"])
    doc.add_paragraph(parts["recipient"])
    doc.add_paragraph().add_run(parts["subject"]).bold = True
    for paragraph in parts["paragraphs"]:
        doc.add_paragraph(paragraph)
    doc.add_paragraph(parts["closing"])
    doc.add_paragraph(parts["name"])
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def cover_letter_pdf(parts):
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, leftMargin=inch, rightMargin=inch, topMargin=0.9 * inch,
                            bottomMargin=0.9 * inch, title=parts["subject"], author=parts["name"], creator="",
                            producer="", subject="Cover letter")
    body = ParagraphStyle("body", fontName="Helvetica", fontSize=11, leading=15, spaceAfter=9)
    name = ParagraphStyle("name", fontName="Helvetica-Bold", fontSize=15, leading=19, spaceAfter=2)
    small = ParagraphStyle("small", parent=body, fontSize=9.5, leading=13, spaceAfter=14)
    bold = ParagraphStyle("bold", parent=body, fontName="Helvetica-Bold")
    story = []
    if parts["name"]:
        story.append(Paragraph(escape(parts["name"]), name))
    if parts["contact"]:
        story.append(Paragraph(escape(parts["contact"]), small))
    story += [Paragraph(escape(parts["date"]), body), Paragraph(escape(parts["recipient"]), body),
              Paragraph(escape(parts["subject"]), bold)]
    story += [Paragraph(escape(p), body) for p in parts["paragraphs"]]
    story += [Spacer(1, 4), Paragraph(parts["closing"], body), Paragraph(escape(parts["name"]), body)]
    doc.build(story)
    return buffer.getvalue()
