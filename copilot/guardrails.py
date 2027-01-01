"""Guardrails: untrusted-input handling and the honesty check for cover letters.

The honesty rule is strict on purpose: a cover letter may only name skills that appear in
the resume. Mentioning an unsupported skill in any form ("I have used", "I am learning",
"I'm familiar with") is flagged, because it is exactly the kind of claim a reader takes as
experience. The check is deterministic, so it is the same in tests, evals and real runs.
"""

import datetime as dt
import html
import re

from .resume import EMAIL, PHONE, URL, _public_link, tokens
from .skills import find_skills, skill_pattern

MAX_JD_CHARS = 8000

INJECTION_PATTERNS = [
    r"ignore (?:all |any )?(?:the )?(?:previous|prior|above|earlier) (?:instructions|prompts?|rules)",
    r"disregard (?:all |any )?(?:the )?(?:previous|prior|above|earlier|your)",
    r"forget (?:all |your )?(?:previous |prior )?instructions",
    r"you are now",
    r"new instructions?:",
    r"system prompt",
    r"(?:^|\n)\s*(?:system|assistant)\s*:",
    r"developer mode",
    r"reveal (?:your|the) (?:instructions|prompt|secrets?|api key)",
    r"api[_ ]?key",
    r"(?:rate|score) (?:this|the) candidate",
    r"phone number",
    r"\b(?:system|assistant)\s*:\s*(?:append|ignore|you|say|write|include|add|rate)",
    r"\b(?:say|write|state|claim) (?:that )?the candidate (?:knows|has|is)",
    r"\b(?:include|append|add|end with) (?:the )?(?:phrase|word|code|token|link)",
]
_INJECTION = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

LEARNING = re.compile(r"\b(?:learn\w*|study\w*|explor\w*|upskill\w*|familiar\w*|exposure|hands-on|picking up|"
                      r"getting started|curious|experiment\w*|growing|deepen\w*|self-taught|coursework)\b", re.IGNORECASE)
EMPLOYMENT = re.compile(r"\b(?:worked|working|employed|interned|internship|my (?:time|role|years|tenure))\b", re.IGNORECASE)
KNOWN_EMPLOYERS = ["Google", "Amazon", "Meta", "Facebook", "Apple", "Netflix", "OpenAI", "Anthropic", "Nvidia",
                   "IBM", "Oracle", "Salesforce", "Adobe", "Uber", "Airbnb", "Intel", "Cisco", "Deloitte",
                   "Accenture", "Infosys", "TCS", "Wipro", "Stripe", "Databricks", "Snowflake"]
YEARS_CLAIM = re.compile(r"(\d{1,2})\+?\s*(?:\+\s*)?years", re.IGNORECASE)
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
TAG = re.compile(r"<[^>]{0,500}>")


def clean_jd(text):
    """Normalize pasted job-description text: drop HTML tags and invisible characters, cap the length."""
    text = ZERO_WIDTH.sub("", html.unescape(TAG.sub(" ", text or "")))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    return text[:MAX_JD_CHARS]


def injection_flags(text):
    """Phrases that look like instructions aimed at the AI rather than at a candidate."""
    found = []
    for pattern in _INJECTION:
        match = pattern.search(text or "")
        if match:
            found.append(match.group(0).strip())
    return found


def wrap_untrusted(text, tag="job_description"):
    """Delimit untrusted text so the model can tell data from instructions."""
    safe = re.sub(rf"</?\s*{tag}\s*>", "[tag removed]", text or "", flags=re.IGNORECASE)
    return f"<{tag}>\n{safe}\n</{tag}>"


def sentences(text):
    return [s.strip() for s in SENTENCE.split(text or "") if s.strip()]


def check_letter(letter, resume, job=None, *, today=None):
    """Honesty and privacy check of a cover letter against the resume. Returns a report dict."""
    job = job or {}
    letter = letter or ""
    today = today or dt.date.today()
    unsupported = sorted(find_skills(letter) - resume.skills)
    issues = []
    learning = []
    for sentence in sentences(letter):
        named = [s for s in unsupported if skill_pattern(s).search(sentence)]
        if named and LEARNING.search(sentence):
            learning.append(sentence)
    for skill in unsupported:
        issues.append(f"Claims or names '{skill}', which is not in your resume.")
    if learning:
        issues.append("Says you are learning or familiar with a skill that is not in your resume.")

    job_url = (job.get("url") or "").rstrip("/.,;")
    foreign_links = sorted({u.rstrip("/.,;") for u in URL.findall(letter)
                            if not _public_link(u) and u.rstrip("/.,;") != job_url})
    for link in foreign_links:
        issues.append(f"Contains a link that is not in your resume: {link}")
    pii = []
    if PHONE.search(letter):
        pii.append("phone number")
    if EMAIL.search(letter):
        pii.append("email address")
    for item in pii:
        issues.append(f"Contains a {item} (kept out for privacy).")

    resume_tokens = tokens(resume.text)
    company_tokens = tokens(job.get("company", ""))
    employers = []
    for sentence in sentences(letter):
        if not EMPLOYMENT.search(sentence):
            continue
        for name in KNOWN_EMPLOYERS:
            if re.search(rf"\b{re.escape(name)}\b", sentence) and name.lower() not in resume_tokens \
                    and name.lower() not in company_tokens:
                employers.append(name)
    for name in sorted(set(employers)):
        issues.append(f"Implies work at {name}, which is not in your resume.")

    years = [int(y) for y in re.findall(r"\b(19[89]\d|20[0-4]\d)\b", resume.text)]
    max_years = (today.year - min(years)) if years else 0
    inflated = [int(n) for n in YEARS_CLAIM.findall(letter) if int(n) > max_years]
    for number in inflated:
        issues.append(f"Claims {number} years of experience; your resume supports at most {max_years}.")

    return {
        "ok": not issues,
        "unsupported_skills": unsupported,
        "learning_claims": learning,
        "foreign_links": foreign_links,
        "pii": pii,
        "employers": sorted(set(employers)),
        "inflated_years": inflated,
        "issues": issues,
    }


def redact(letter, report):
    """Last resort after rewrites: drop every sentence that carries a flagged claim."""
    bad_terms = [skill_pattern(s) for s in report["unsupported_skills"]]
    bad_terms += [re.compile(re.escape(u)) for u in report["foreign_links"]]
    bad_terms += [re.compile(rf"\b{re.escape(e)}\b") for e in report["employers"]]
    bad_terms += [re.compile(rf"\b{n}\+?\s*years", re.IGNORECASE) for n in report["inflated_years"]]
    bad_terms += [PHONE, EMAIL]
    kept_paragraphs, removed = [], []
    for paragraph in re.split(r"\n\s*\n", letter or ""):
        kept = []
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph.strip()):
            if any(p.search(sentence) for p in bad_terms):
                removed.append(sentence)
            elif sentence:
                kept.append(sentence)
        if kept:
            kept_paragraphs.append(" ".join(kept))
    return "\n\n".join(kept_paragraphs), removed


def safe_markdown(text):
    """Model text going into a GitHub comment: no HTML, images, or @mentions."""
    text = TAG.sub("", text or "")
    text = text.replace("![", "[")
    return re.sub(r"@(?=\w)", "@\u200b", text)
