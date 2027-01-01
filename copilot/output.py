"""The output folder: one neatly named folder per drafted role, plus an index.

    ~/Downloads/Job Applications/
        index.md                                   <- every drafted role: status, fit, apply link
        2027-01-02 Contoso - AI Engineer (4410321)/
            Cover Letter.pdf
            Cover Letter.docx
            job_description.md
            fit_analysis.md
            application.json                       <- the copilot's record (status etc.)

Files are only ever created new: if a folder name is taken, " (2)" is added. The only files
rewritten later are the copilot's own index.md and application.json (status changes).
"""

import datetime as dt
import json
import re

from .documents import cover_letter_docx, cover_letter_pdf, letter_parts
from .fsguard import OWN_MARKER

SEPARATORS = re.compile(r"[\\/|]+")
UNSAFE = re.compile(r'[:*?"<>\x00-\x1f\x7f]+')


def safe_name(text, limit=150):
    text = UNSAFE.sub(" ", SEPARATORS.sub("-", text or ""))
    text = re.sub(r"\s+", " ", text).strip(" .-")
    return text[:limit].rstrip(" .-") or "Untitled"


def folder_name(job, date):
    name = f"{date:%Y-%m-%d} {safe_name(job.get('company'), 60)} - {safe_name(job.get('role'), 80)}"
    if job.get("job_id"):
        name += f" ({safe_name(str(job['job_id']), 40)})"
    return safe_name(name, 180)


def unique_folder(policy, name):
    candidate = policy.output / name
    number = 2
    while candidate.exists() or candidate.is_symlink():
        candidate = policy.output / f"{name} ({number})"
        number += 1
    return candidate


def job_description_md(job):
    lines = [f"# {job.get('role', '')} at {job.get('company', '')}", ""]
    for label, value in [("Company", job.get("company")), ("Role", job.get("role")), ("Job ID", job.get("job_id")),
                         ("Location", job.get("location")), ("Salary", job.get("salary") or "Not listed"),
                         ("Sponsorship", job.get("sponsorship") or "Not mentioned"),
                         ("Sponsorship text", job.get("sponsorship_evidence")), ("Posted", job.get("posted")),
                         ("Source", job.get("url") or "Pasted by you")]:
        if value:
            lines.append(f"- **{label}:** {value}")
    lines += ["", "## Job description", "", job.get("description", "").strip(), ""]
    return "\n".join(lines)


def fit_analysis_md(draft):
    job, fit, check = draft["job"], draft.get("fit") or {}, draft.get("check") or {}
    lines = [f"# Fit analysis: {job.get('role', '')} at {job.get('company', '')}", "",
             f"**Verdict:** {fit.get('verdict', '?')} | **Score:** {fit.get('score', '?')}/100 | "
             f"**Skill coverage:** {fit.get('coverage_pct', '?')}% of the skills this posting names", "",
             fit.get("summary", ""), "", "## Strengths (with evidence from your resume)", ""]
    for s in fit.get("strengths") or []:
        lines.append(f"- **{s.get('point', '')}**: \"{s.get('evidence', '')}\"")
    lines += ["", "## Gaps (be ready to talk about these honestly)", ""]
    for g in fit.get("gaps") or []:
        lines.append(f"- **{g.get('point', '')}**: {g.get('note', '')}")
    if fit.get("adjustments"):
        lines += ["", "## Checks applied to the model's analysis", ""] + [f"- {a}" for a in fit["adjustments"]]
    lines += ["", "## Cover letter honesty check", ""]
    if check.get("ok"):
        lines.append("- Passed: the letter names only skills that are in your resume.")
    for issue in check.get("issues") or []:
        lines.append(f"- {issue}")
    for sentence in draft.get("removed_sentences") or []:
        lines.append(f"- Removed sentence: \"{sentence}\"")
    if draft.get("injection_flags"):
        lines += ["", "## Warning: instructions aimed at AI found in the posting", ""]
        lines += [f"- \"{f}\" (ignored)" for f in draft["injection_flags"]]
    lines += ["", "_AI-generated draft. Read it before you use it._", ""]
    return "\n".join(lines)


def write_application(policy, draft, contact, *, date=None):
    """Create one role folder with its files. Returns the application record."""
    date = date or dt.date.today()
    job = draft["job"]
    policy.make_output_root()
    folder = policy.create_dir(unique_folder(policy, folder_name(job, date)))
    parts = letter_parts(draft["letter"], job, contact, date)
    policy.write_new_bytes(folder / "Cover Letter.pdf", cover_letter_pdf(parts))
    policy.write_new_bytes(folder / "Cover Letter.docx", cover_letter_docx(parts))
    policy.write_new_text(folder / "job_description.md", job_description_md(job))
    policy.write_new_text(folder / "fit_analysis.md", fit_analysis_md(draft))
    record = {
        "_marker": OWN_MARKER,
        "id": draft["id"],
        "status": "Drafted",
        "drafted_on": date.isoformat(),
        "applied_on": "",
        "folder": folder.name,
        "company": job.get("company", ""),
        "role": job.get("role", ""),
        "job_id": str(job.get("job_id") or ""),
        "location": job.get("location", ""),
        "salary": job.get("salary", ""),
        "sponsorship": job.get("sponsorship", ""),
        "url": job.get("url", ""),
        "fit_verdict": (draft.get("fit") or {}).get("verdict", ""),
        "fit_score": (draft.get("fit") or {}).get("score", ""),
        "letter_check_ok": bool((draft.get("check") or {}).get("ok")),
    }
    policy.write_new_text(folder / "application.json", json.dumps(record, indent=2) + "\n")
    return record


def read_records(policy):
    records = []
    for folder in policy.list_output():
        path = folder / "application.json"
        if path.is_file():
            try:
                record = json.loads(policy.read_text(path))
            except ValueError:
                continue
            if record.get("_marker") == OWN_MARKER:
                records.append(record)
    return records


def update_record(policy, record, **fields):
    record = dict(record, **fields)
    policy.write_own_text(policy.output / record["folder"] / "application.json", json.dumps(record, indent=2) + "\n")
    return record


def _cell(text):
    return str(text or "").replace("|", "/").replace("\n", " ")


def rebuild_index(policy, attach_resume):
    records = sorted(read_records(policy), key=lambda r: (r.get("status") != "Drafted", r.get("drafted_on", "")), reverse=False)
    lines = [f"<!-- {OWN_MARKER}. This file is rebuilt by the copilot; edit the role folders, not this file. -->",
             "# Job applications", "",
             f"Drafted by the application copilot. Review each folder, apply yourself, then run "
             f"`python -m copilot applied` to record it in your tracker.", "",
             f"**Resume to attach:** `{attach_resume}` (not copied here; your resume is used read-only).", "",
             "| Status | Drafted | Company | Role | Job ID | Location | Fit | Folder | Apply link |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        apply_link = f"[apply]({r['url']})" if r.get("url") else ""
        cells = [r.get("status"), r.get("drafted_on"), r.get("company"), r.get("role"), r.get("job_id"),
                 r.get("location"), f"{r.get('fit_verdict', '')} {r.get('fit_score', '')}"]
        lines.append("| " + " | ".join(_cell(c) for c in cells) +
                     f" | [{_cell(r['folder'])}](<{r['folder']}/fit_analysis.md>) | {apply_link} |")
    if not records:
        lines.append("| | | | | | | | | |")
    lines.append("")
    path = policy.output / "index.md"
    if path.exists():
        policy.write_own_text(path, "\n".join(lines))
    else:
        policy.make_output_root()
        policy.write_new_text(path, "\n".join(lines))
    return path
