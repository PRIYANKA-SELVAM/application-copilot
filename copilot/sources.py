"""Job search: public Greenhouse, Lever and Ashby job-board APIs (plus optional Adzuna).

Read-only by design. The only network function here is `http_get_json`, which sends GET
requests to an allowlist of job-board API hosts. There is no code anywhere in this
project that submits an application: you apply yourself.

Filters are ported from the private job-search-agent: title include/exclude patterns
(mid-level AI/ML/GenAI engineering, excluding senior, forward-deployed, solutions and
other customer-facing roles), Seattle-area first, then remote-US, then other US.
"""

import datetime as dt
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

BOARD_URLS = {
    "greenhouse": "https://boards-api.greenhouse.io/v1/boards/{}/jobs?content=true",
    "lever": "https://api.lever.co/v0/postings/{}?mode=json",
    "ashby": "https://api.ashbyhq.com/posting-api/job-board/{}?includeCompensation=true",
}
ALLOWED_HOSTS = {"boards-api.greenhouse.io", "api.lever.co", "api.ashbyhq.com", "api.adzuna.com"}


class SearchError(Exception):
    pass


def http_get_json(url, *, timeout=40):
    """GET a JSON document from an allowlisted job-board API. Never sends data."""
    host = urlsplit(url).hostname or ""
    if urlsplit(url).scheme != "https" or host not in ALLOWED_HOSTS:
        raise SearchError(f"refusing to contact {host or url!r}: not an allowlisted job-board API")
    request = Request(url, method="GET", headers={"Accept": "application/json", "User-Agent": "application-copilot/1.0"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        raise SearchError(f"HTTP {error.code}") from None
    except (URLError, TimeoutError, OSError, ValueError) as error:
        raise SearchError(type(error).__name__) from None


class _Text(HTMLParser):
    BLOCKS = {"p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "tr"}

    def __init__(self):
        super().__init__()
        self.parts, self.hidden = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "template"}:
            self.hidden += 1
        if not self.hidden and tag in self.BLOCKS:
            self.parts.append("\n- " if tag == "li" else "\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "template"} and self.hidden:
            self.hidden -= 1
        if not self.hidden and tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def html_to_text(markup):
    markup = markup or ""
    if re.search(r"&lt;/?(?:p|div|ul|li|br|strong|span)\b", markup, re.I) and "<" not in markup:
        markup = unescape(markup)
    parser = _Text()
    parser.feed(markup)
    parser.close()
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def safe_url(url):
    if not isinstance(url, str) or re.search(r"[\s<>\x00-\x1f\x7f\\]", url):
        return False
    parts = urlsplit(url)
    host = parts.hostname or ""
    return parts.scheme == "https" and re.fullmatch(r"[a-z0-9.-]+\.[a-z]{2,}", host) is not None


# --------------------------------------------------------------------------- details


SALARY = re.compile(r"\$\s?\d{2,3}(?:,\d{3}|(?:\.\d+)?\s?[kK])(?:\s?(?:USD))?\s?(?:-|–|—|to)\s?\$?\s?\d{2,3}(?:,\d{3}|(?:\.\d+)?\s?[kK])")
SPONSOR_WORD = re.compile(r"\b(?:visa|sponsor(?:ship)?|h-?1b|work authori[sz]ation|immigration)\b", re.I)
NO_SPONSOR = re.compile(r"\b(?:unable|not able|unwilling|cannot|can['\u2019]t|will not|won['\u2019]t|do(?:es)? not)\s+"
                        r"(?:to\s+)?(?:offer|provide|support)?\s*(?:visa\s+|immigration\s+|employment\s+)?sponsor|"
                        r"\bsponsorship\s+(?:is\s+)?(?:not|un)\s?available|\bwithout\s+(?:the need for\s+)?sponsorship", re.I)
YES_SPONSOR = re.compile(r"\b(?:we|this role)\s+(?:will|can|do)\s+(?:offer\s+|provide\s+|consider\s+)?(?:visa\s+)?sponsor|"
                         r"\bsponsorship\s+(?:is\s+)?(?:available|offered|provided)|\bvisa sponsorship available", re.I)


def salary_from_text(text):
    match = SALARY.search(text or "")
    return re.sub(r"\s+", " ", match.group(0)).strip() if match else ""


def location_from_text(text):
    match = re.search(r"(?i)\b(?:location|based in)\s*[:\-]\s*([^\n.;|*]{2,80})", text or "")
    return match.group(1).strip() if match else ""


def sponsorship_from_text(text):
    """('Sponsorship available' | 'No sponsorship' | 'Not mentioned', evidence sentence)."""
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text or ""):
        if len(sentence) > 600 or not SPONSOR_WORD.search(sentence):
            continue
        if NO_SPONSOR.search(sentence):
            return "No sponsorship", sentence.strip()
        if YES_SPONSOR.search(sentence):
            return "Sponsorship available", sentence.strip()
    return "Not mentioned", ""


LOCAL = re.compile(r"\b(?:Seattle|Redmond|Bellevue|Kirkland|Puget Sound)\b", re.I)
REMOTE = re.compile(r"\bremote\b", re.I)
US = re.compile(r"\b(?:United States|USA?|U\.S\.|[A-Z][a-z]+,\s*(?:A[LKZR]|C[AOT]|D[EC]|FL|GA|HI|I[ADLN]|K[SY]|LA|"
                r"M[ADEINOST]|N[CDEHJMVY]|O[HKR]|PA|RI|S[CD]|T[NX]|UT|V[AT]|W[AIVY]))\b|San Francisco|New York|"
                r"Bay Area|Boston|Austin|Los Angeles|Mountain View|Palo Alto|San Jose|San Diego|Chicago|Denver|Atlanta")
NON_US = re.compile(r"\b(?:Canada|Toronto|Vancouver|London|UK|United Kingdom|India|Bangalore|Bengaluru|Dublin|Ireland|"
                    r"Germany|Berlin|France|Paris|Singapore|Japan|Tokyo|Australia|Sydney|Mexico|Brazil|Poland|"
                    r"Netherlands|Amsterdam|Spain|Israel|Tel Aviv|Korea|Seoul|Switzerland|Zurich|EMEA|APAC|LATAM)\b", re.I)

PRIORITY_LABELS = {0: "Seattle area", 1: "Remote (US)", 2: "Other US", 3: "Outside the US"}


def location_priority(locations, remote=False):
    """0 Seattle/Redmond area, 1 remote US, 2 other US, 3 outside the US / unknown."""
    best = 3
    for name in locations or []:
        if LOCAL.search(name):
            return 0
        us = US.search(name) and not NON_US.search(name)
        if REMOTE.search(name) or remote:
            if us or not NON_US.search(name) and re.search(r"\bUS\b|United States|North America|Americas", name):
                best = min(best, 1)
            elif not NON_US.search(name) and name.strip().lower() in {"remote", "remote - us", "remote, us"}:
                best = min(best, 1)
        elif us:
            best = min(best, 2)
    return best


# --------------------------------------------------------------------------- normalization


def _iso(value):
    if value in (None, ""):
        return ""
    if isinstance(value, (int, float)):
        return dt.datetime.fromtimestamp(value / 1000, dt.timezone.utc).isoformat()
    try:
        parsed = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return ""
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)).isoformat()


def normalize_posting(row, source, slug, company):
    """One board posting -> a plain job dict (JSON-serializable, so it can live in graph state)."""
    salary = ""
    if source == "greenhouse":
        title, url = row.get("title"), row.get("absolute_url")
        description = html_to_text(row.get("content") or "")
        locations = [p.strip() for p in re.split(r";|\s+\|\s+", (row.get("location") or {}).get("name", "")) if p.strip()]
        posted, remote = _iso(row.get("updated_at") or row.get("first_published")), False
    elif source == "lever":
        title, url = row.get("text"), row.get("hostedUrl") or row.get("applyUrl")
        description = "\n\n".join(filter(None, [
            row.get("descriptionPlain") or "",
            *(f"{part.get('text') or ''}\n{html_to_text(part.get('content') or '')}" for part in row.get("lists") or []),
            row.get("additionalPlain") or "",
        ]))
        categories = row.get("categories") or {}
        locations = categories.get("allLocations") or [categories.get("location") or ""]
        posted, remote = _iso(row.get("createdAt")), (row.get("workplaceType") or "").lower() == "remote"
        pay = row.get("salaryRange") or {}
        if pay.get("min") and pay.get("max"):
            salary = f"${pay['min']:,} - ${pay['max']:,} {pay.get('currency', '')}".strip()
    elif source == "ashby":
        if row.get("isListed") is False:
            return None
        title, url = row.get("title"), row.get("jobUrl") or row.get("applyUrl")
        description = row.get("descriptionPlain") or html_to_text(row.get("descriptionHtml") or "")
        locations = [row.get("location") or ""] + [s.get("location") or "" for s in row.get("secondaryLocations") or []]
        posted = _iso(row.get("publishedAt"))
        remote = bool(row.get("isRemote")) or (row.get("workplaceType") or "").lower() == "remote"
        salary = ((row.get("compensation") or {}).get("compensationTierSummary") or "").strip()
    elif source == "adzuna":
        title, url = html_to_text(row.get("title") or ""), row.get("redirect_url")
        description = html_to_text(row.get("description") or "")
        company = (row.get("company") or {}).get("display_name") or company
        locations = [(row.get("location") or {}).get("display_name", "")]
        posted, remote = _iso(row.get("created")), False
    else:
        raise ValueError(f"unknown source {source}")
    identifier = str(row.get("id") or "")
    if isinstance(url, str) and url.startswith("http://"):
        url = "https://" + url[len("http://"):]
    if not (identifier and title and company and safe_url(url)):
        raise ValueError("posting is missing an id, title, company or https URL")
    locations = [l.strip() for l in locations if l and l.strip()]
    sponsorship, evidence = sponsorship_from_text(description)
    return {
        "key": f"{source}:{slug}:{identifier}",
        "source": source,
        "company": company.strip(),
        "role": title.strip(),
        "job_id": identifier,
        "location": "; ".join(dict.fromkeys(locations)) or ("Remote" if remote else ""),
        "locations": locations,
        "remote": remote,
        "url": url,
        "posted": posted,
        "salary": salary or salary_from_text(description),
        "sponsorship": sponsorship,
        "sponsorship_evidence": evidence,
        "description": description.strip(),
    }


def normalize_board(rows, board):
    jobs = []
    for row in rows or []:
        try:
            job = normalize_posting(row, board["source"], board["slug"], board.get("name") or board["slug"])
        except (KeyError, TypeError, AttributeError, ValueError, OverflowError):
            continue
        if job:
            jobs.append(job)
    return jobs


def fetch_board(board, get=http_get_json):
    source, slug = board["source"], board["slug"]
    if source not in BOARD_URLS or not re.fullmatch(r"[A-Za-z0-9_-]+", slug):
        raise SearchError("invalid board")
    data = get(BOARD_URLS[source].format(slug))
    return normalize_board(data if source == "lever" else (data or {}).get("jobs"), board)


def fetch_adzuna(app_id, app_key, days, get=http_get_json):
    jobs = []
    for where in ("Seattle, WA", None):
        for query in ("AI engineer", "generative AI engineer", "machine learning engineer", "software engineer AI"):
            params = dict(app_id=app_id, app_key=app_key, what=query, results_per_page=50, max_days_old=days, sort_by="date")
            if where:
                params.update(where=where, distance=40)
            data = get(f"https://api.adzuna.com/v1/api/jobs/us/search/1?{urlencode(params)}")
            jobs.extend(normalize_board((data or {}).get("results"), {"source": "adzuna", "slug": "us", "name": ""}))
    return jobs


def collect(config, *, get=http_get_json, adzuna=None, workers=6):
    """Fetch every configured board. Returns (jobs, failed board names)."""
    jobs, failures = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [(board, pool.submit(fetch_board, board, get)) for board in config["boards"]]
        for board, future in futures:
            try:
                jobs.extend(future.result())
            except (SearchError, KeyError, TypeError, ValueError, OSError):
                failures.append(board["name"])
    if adzuna and adzuna.get("app_id") and adzuna.get("app_key"):
        try:
            jobs.extend(fetch_adzuna(adzuna["app_id"], adzuna["app_key"], config.get("backfill_days", 30), get))
        except (SearchError, KeyError, TypeError, ValueError):
            failures.append("Adzuna")
    return jobs, failures


# --------------------------------------------------------------------------- screening


def norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


def dedupe_keys(job):
    """Every identity a job can have; two jobs sharing any key are the same application."""
    keys = set()
    if job.get("key"):
        keys.add(f"key:{job['key']}")
    if job.get("url"):
        parts = urlsplit(job["url"])
        keys.add(f"url:{parts.netloc.lower()}{re.sub(r'/apply/?$', '', parts.path).rstrip('/').lower()}")
    company = norm(job.get("company"))
    if company and job.get("job_id"):
        keys.add(f"id:{company}|{norm(str(job['job_id']))}")
    if company and job.get("role"):
        keys.add(f"role:{company}|{norm(job['role'])}")
    return {hashlib.sha256(k.encode()).hexdigest()[:24] for k in keys}


def title_allowed(title, config):
    """(allowed, reason) for a job title under the include/exclude rules."""
    if re.search(config["exclude_titles"], title or "", re.I):
        return False, "excluded title (senior, forward-deployed, customer-facing or similar)"
    if not any(re.search(p, title or "", re.I) for p in config["include_titles"]):
        return False, "not an AI/ML/GenAI engineering title"
    return True, ""


def screen(jobs, config, known_keys, *, now=None):
    """Filter and order jobs. Returns (kept, skipped) where skipped items carry a reason."""
    now = now or dt.datetime.now(dt.timezone.utc)
    cutoff = now - dt.timedelta(days=config.get("backfill_days", 30))
    known = set(known_keys)
    kept, skipped = [], []
    for job in jobs:
        ok, reason = title_allowed(job["role"], config)
        if ok and config.get("exclude_description") and re.search(config["exclude_description"], job.get("description", ""), re.I):
            ok, reason = False, "forward-deployed or customer-facing role (from the description)"
        if ok and job.get("posted"):
            posted = dt.datetime.fromisoformat(job["posted"])
            if not cutoff <= posted <= now + dt.timedelta(days=1):
                ok, reason = False, "posted too long ago"
        priority = location_priority(job.get("locations") or [job.get("location", "")], job.get("remote"))
        if ok and priority == 3:
            ok, reason = False, "not in the Seattle area, remote-US or elsewhere in the US"
        keys = dedupe_keys(job)
        if ok and known & keys:
            ok, reason = False, "already drafted, applied or tracked"
        if ok:
            known |= keys
            kept.append({**job, "location_priority": priority, "location_label": PRIORITY_LABELS[priority]})
        else:
            skipped.append({"company": job.get("company"), "role": job.get("role"), "url": job.get("url"), "reason": reason})
    kept.sort(key=lambda j: (j["location_priority"], -(dt.datetime.fromisoformat(j["posted"]).timestamp() if j.get("posted") else 0), j["key"]))
    return kept, skipped
