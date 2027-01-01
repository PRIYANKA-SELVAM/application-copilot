"""Long-term memory of applications, stored in a LangGraph SqliteStore.

One item per role (namespace ("applications",)), with status "drafted" or "applied".
The planner reads it to skip roles you've already handled and to give the writers
context about similar past applications. Items are written only after you approve.
"""

import hashlib
import sqlite3

from langgraph.store.sqlite import SqliteStore

from .resume import tokens
from .sources import dedupe_keys

NAMESPACE = ("applications",)


def record_id(job):
    return hashlib.sha256((job.get("key") or f"{job.get('company')}|{job.get('role')}|{job.get('job_id')}").encode()).hexdigest()[:16]


class ApplicationMemory:
    def __init__(self, store):
        self.store = store

    @classmethod
    def open(cls, path):
        conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        store = SqliteStore(conn)
        store.setup()
        return cls(store)

    def all(self):
        return [item.value for item in self.store.search(NAMESPACE, limit=100000)]

    def get(self, rid):
        item = self.store.get(NAMESPACE, rid)
        return item.value if item else None

    def put(self, record):
        self.store.put(NAMESPACE, record["id"], record)
        return record

    def update(self, rid, **fields):
        record = self.get(rid)
        if record is None:
            raise KeyError(rid)
        record.update(fields)
        return self.put(record)

    def known_keys(self):
        keys = set()
        for record in self.all():
            keys.update(record.get("dedupe_keys") or [])
        return keys

    def find(self, job):
        wanted = dedupe_keys(job)
        return [r for r in self.all() if wanted & set(r.get("dedupe_keys") or [])]

    def similar(self, job, limit=3):
        """Past applications at the same company or with overlapping role titles (context for the writers)."""
        company, role_tokens = (job.get("company") or "").lower(), tokens(job.get("role"))
        scored = []
        for record in self.all():
            score = 3 * (record.get("company", "").lower() == company) + len(role_tokens & tokens(record.get("role")))
            if score:
                scored.append((score, record.get("date", ""), record))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [r for _, _, r in scored[:limit]]


def summarize(records):
    lines = []
    for r in records:
        fit = r.get("fit") or {}
        lines.append(f"- {r.get('date', '?')}: {r.get('company')} - {r.get('role')} (status {r.get('status')}, "
                     f"fit {fit.get('verdict', '?')} {fit.get('score', '?')}); strengths used: "
                     f"{', '.join(s.get('point', '') for s in (fit.get('strengths') or [])[:3])}")
    return "\n".join(lines)
