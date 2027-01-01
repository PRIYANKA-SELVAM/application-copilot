"""The resume: the single, read-only source of truth for what cover letters may claim.

Two views of it exist:
  - `Resume.text` / `Resume.lines`: experience and skills only, with contact details
    stripped. This is the ONLY resume text that is ever put in a model prompt.
  - `Resume.contact`: name, email, phone, links. Kept on your machine and added to the
    cover-letter header locally, after the model step.
"""

import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

from .skills import find_skills

PHONE = re.compile(r"(?<![\w-])(?:\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?![\w-])")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL = re.compile(r"(?:https?://|www\.)[^\s)>\]\"'|]+|(?<![\w@./])(?:github\.com|linkedin\.com)/[^\s)>\]\"'|]+", re.I)
STREET = re.compile(r"\b\d{1,6}\s+(?:[NSEW]\.?\s+)?(?:[A-Z0-9][\w.-]*\s+){1,4}(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Boulevard|"
                    r"Dr|Drive|Ln|Lane|Way|Ct|Court|Pl|Place|Pkwy|Parkway|Ter|Terrace|Cir|Circle|Hwy|Highway)\b\.?"
                    r"(?:,?\s*(?:Apt|Apartment|Unit|Suite|Ste|#)\.?\s*[\w-]+)?")
ZIP = re.compile(r"\b([A-Z]{2})\s+\d{5}(?:-\d{4})?\b")
PUBLIC_LINKS = ("priyanka-selvam.github.io/portfolio", "github.com/priyanka-selvam", "linkedin.com/in/priyanka-selvam93")
COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
PLACEHOLDER = re.compile(r"\[(?:phone|email|link|address) removed\]")
WORD = re.compile(r"[a-z0-9#+.]+")
STOPWORDS = set("""a an and are as at be by for from has have in is it its of on or our the their this to
we with you your will who what work working team teams role experience years strong skills ability""".split())


def _public_link(url):
    bare = re.sub(r"^(?:https?://)?(?:www\.)?", "", url.lower()).rstrip("/.,;")
    return any(bare.startswith(prefix) for prefix in PUBLIC_LINKS)


def scrub_pii(text):
    """Strip contact details: phone numbers, emails, street addresses, ZIP codes and non-public URLs."""
    text = EMAIL.sub("[email removed]", text or "")
    text = URL.sub(lambda m: m.group(0) if _public_link(m.group(0)) else "[link removed]", text)
    text = PHONE.sub("[phone removed]", text)
    text = STREET.sub("[address removed]", text)
    return ZIP.sub(r"\1", text)


def has_contact_details(text):
    return bool(PHONE.search(text or "") or EMAIL.search(text or ""))


def has_phone(text):
    return bool(PHONE.search(text or ""))


def normalize(text):
    return " ".join(WORD.findall((text or "").lower()))


def tokens(text):
    return {t for t in WORD.findall((text or "").lower()) if t not in STOPWORDS and len(t) > 1}


@dataclass
class ResumeLine:
    section: str
    text: str


@dataclass
class Resume:
    text: str
    lines: list = field(default_factory=list)
    skills: set = field(default_factory=set)
    links: set = field(default_factory=set)
    contact: dict = field(default_factory=dict)

    def evidence_for(self, skill_name):
        from .skills import mentions_skill
        for line in self.lines:
            if mentions_skill(line.text, skill_name):
                return line.text
        return ""

    def supports(self, quote):
        """Is a quoted piece of evidence really in the resume? Exact (normalized) or 80% token overlap with a line."""
        quote_norm = normalize(quote)
        if not quote_norm:
            return False
        if quote_norm in normalize(self.text):
            return True
        wanted = tokens(quote)
        if not wanted:
            return False
        return any(len(wanted & tokens(line.text)) / len(wanted) >= 0.8 for line in self.lines)


HEADINGS = re.compile(r"^(?:summary|profile|professional summary|experience|work experience|professional experience|"
                      r"projects?|selected projects|skills|technical skills|education|certifications?|publications|"
                      r"awards|leadership|volunteering)\b", re.I)


def contact_details(raw_text):
    """Name and contact lines from the top of the resume (kept local, never sent to a model)."""
    lines = [l.strip().lstrip("#").strip() for l in COMMENT.sub("", raw_text).splitlines() if l.strip()]
    name = lines[0] if lines else ""
    email = EMAIL.search(raw_text)
    phone = PHONE.search(raw_text)
    header = "\n".join(lines[:6])
    links = [u.rstrip("/.,;") for u in URL.findall(header)]
    location = re.search(r"\b(Redmond|Seattle|Bellevue|Kirkland),\s*(WA|Washington)\b", raw_text)
    return {
        "name": name if len(name) < 60 else "",
        "email": email.group(0) if email else "",
        "phone": phone.group(0).strip() if phone else "",
        "location": location.group(0) if location else "",
        "links": list(dict.fromkeys(links)),
    }


def parse_resume(raw_text):
    contact = contact_details(raw_text)
    text = scrub_pii(COMMENT.sub("", raw_text))
    lines, section = [], "Summary"
    for index, raw in enumerate(text.splitlines()):
        line = raw.strip()
        if not line:
            continue
        plain = line.lstrip("#").strip()
        if line.startswith("#") or HEADINGS.fullmatch(plain.rstrip(":").strip()):
            if line.startswith("### "):
                section = plain
                lines.append(ResumeLine(section, section))
            elif not line.startswith("# "):
                section = plain.title() if plain.isupper() else plain
            continue
        leftover = PLACEHOLDER.sub("", plain)
        if plain == contact["name"] or (leftover != plain and len(re.sub(r"[\W_]+", "", leftover)) < 30):
            continue  # the contact line: kept locally in `contact`, never in the model's view
        lines.append(ResumeLine(section, plain.lstrip("-*•▪● ").strip()))
    body = "\n".join(l.text for l in lines)
    return Resume(text=body, lines=lines, skills=find_skills(body),
                  links={u for u in URL.findall(text) if _public_link(u)}, contact=contact)


def docx_text(data):
    """Plain text of a .docx (paragraphs and table cells, in order) using only the standard library."""
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        root = ElementTree.fromstring(archive.read("word/document.xml"))
    out = []
    for paragraph in root.iter(f"{ns}p"):
        text = "".join(node.text or "" for node in paragraph.iter() if node.tag in (f"{ns}t", f"{ns}tab"))
        style = paragraph.find(f"{ns}pPr/{ns}pStyle")
        is_list = paragraph.find(f"{ns}pPr/{ns}numPr") is not None
        style_name = style.get(f"{ns}val", "") if style is not None else ""
        if not text.strip():
            continue
        if style_name.lower().startswith(("heading", "title")):
            out.append("## " + text.strip())
        elif is_list or "list" in style_name.lower():
            out.append("- " + text.strip())
        else:
            out.append(text.strip())
    return "\n".join(out)


def load_resume(path, policy=None):
    """Read the resume (.docx, .md or .txt) through the filesystem allowlist."""
    path = Path(path)
    data = policy.read_bytes(path) if policy else path.read_bytes()
    if path.suffix.lower() == ".docx":
        raw = docx_text(data)
    elif path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        raw = "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
    else:
        raw = data.decode("utf-8")
    return parse_resume(raw)


def relevant_lines(resume, jd_text, jd_skills, budget_chars=2600):
    """Context engineering: the resume lines most relevant to this job, within a character budget.

    Score = 3 x shared vocabulary skills + shared keywords; the first summary line is always
    kept; original order is preserved so the model sees coherent sections.
    """
    jd_tokens = tokens(jd_text)
    scored = []
    for index, line in enumerate(resume.lines):
        shared_skills = len(find_skills(line.text) & set(jd_skills))
        scored.append((3 * shared_skills + len(tokens(line.text) & jd_tokens), index, line))
    keep, used = set(), 0
    for score, index, line in sorted(scored, key=lambda item: (-item[0], item[1])):
        cost = len(line.section) + len(line.text) + 6
        if index == 0 or (score > 0 and used + cost <= budget_chars):
            keep.add(index)
            used += cost
    return [resume.lines[i] for i in sorted(keep)]


def format_lines(lines):
    out, current = [], None
    for line in lines:
        if line.section != current:
            out.append(f"[{line.section}]")
            current = line.section
        if line.text != line.section:
            out.append(f"- {line.text}")
    return "\n".join(out)
