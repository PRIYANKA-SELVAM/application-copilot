"""The LangGraph graphs.

Drafting graph (`python -m copilot hunt` / `draft`):

    planner --Send x N--> application_team --> review (interrupt) --> save
                           (subgraph, one per role, run in parallel)
                           fit_analyst -> letter_writer -> honesty_reviewer
                                              ^-------- rewrite --'  (max 2, then redact)

Applied graph (`python -m copilot applied`):

    tracker_updater --> confirm (interrupt) --> append_to_tracker

`interrupt()` pauses the graph and saves its state with the SQLite checkpointer, so nothing
is written until you answer, and an unanswered review survives closing the terminal
(`python -m copilot review` picks it up). Long-term memory is a LangGraph SqliteStore.
"""

import datetime as dt
import operator
from dataclasses import dataclass, field
from typing import Annotated, Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from . import agents, output, tracker
from .guardrails import check_letter, clean_jd, injection_flags, redact
from .memory import record_id, summarize
from .sources import dedupe_keys, screen

MAX_REWRITES = 2


@dataclass
class Deps:
    """Everything the nodes need that is not state (kept out of checkpoints)."""
    model: Any
    resume: Any
    memory: Any
    policy: Any
    settings: Any
    search_config: dict = field(default_factory=dict)
    today: Optional[dt.date] = None

    @property
    def date(self):
        return self.today or dt.date.today()


def known_keys(deps):
    """Everything already handled: memory, tracker rows and existing role folders."""
    keys = set(deps.memory.known_keys())
    keys |= tracker.known_keys(tracker.read_rows(deps.settings.tracker, deps.policy))
    for record in output.read_records(deps.policy):
        keys |= dedupe_keys({"company": record.get("company"), "role": record.get("role"),
                             "job_id": record.get("job_id"), "url": record.get("url")})
    return keys


# =========================================================================== per-role subgraph


class TeamState(TypedDict, total=False):
    job: dict
    brief: str
    memory_context: str
    fit: dict
    letter: str
    check: dict
    attempts: int
    history: list
    removed_sentences: list


def build_team(deps):
    def fit_analyst(state):
        fit = agents.analyze_fit(deps.model, state["job"], deps.resume, state.get("memory_context", ""))
        return {"fit": fit, "attempts": 0, "history": []}

    def letter_writer(state):
        feedback = state["check"]["issues"] if state.get("check") and not state["check"]["ok"] else None
        letter = agents.write_letter(deps.model, state["job"], deps.resume, state["fit"], state.get("brief", ""),
                                     state.get("memory_context", ""), feedback, state.get("letter"))
        return {"letter": letter, "attempts": state.get("attempts", 0) + 1}

    def honesty_reviewer(state):
        check = check_letter(state["letter"], deps.resume, state["job"], today=deps.date)
        return {"check": check, "history": state.get("history", []) + [{"letter": state["letter"], "issues": check["issues"]}]}

    def after_review(state):
        if state["check"]["ok"]:
            return END
        return "letter_writer" if state["attempts"] <= MAX_REWRITES else "redactor"

    def redactor(state):
        letter, removed = redact(state["letter"], state["check"])
        return {"letter": letter, "removed_sentences": removed,
                "check": check_letter(letter, deps.resume, state["job"], today=deps.date)}

    graph = StateGraph(TeamState)
    graph.add_node("fit_analyst", fit_analyst)
    graph.add_node("letter_writer", letter_writer)
    graph.add_node("honesty_reviewer", honesty_reviewer)
    graph.add_node("redactor", redactor)
    graph.add_edge(START, "fit_analyst")
    graph.add_edge("fit_analyst", "letter_writer")
    graph.add_edge("letter_writer", "honesty_reviewer")
    graph.add_conditional_edges("honesty_reviewer", after_review, ["letter_writer", "redactor", END])
    graph.add_edge("redactor", END)
    return graph.compile()


# =========================================================================== drafting graph


class DraftState(TypedDict, total=False):
    mode: str                 # "hunt" (board search results) or "draft" (a job you pasted)
    jobs: list                # candidate jobs going in
    max_drafts: int
    selected: list
    skipped: list
    plan_reasoning: str
    drafts: Annotated[list, operator.add]
    events: Annotated[list, operator.add]
    decision: dict
    saved: list
    declined: list


def build_draft_graph(deps, checkpointer=None):
    team = build_team(deps)

    def planner(state):
        known = known_keys(deps)
        jobs = [dict(job, description=clean_jd(job.get("description", ""))) for job in state.get("jobs", [])]
        if state.get("mode") == "draft":
            kept, skipped = [], []
            for job in jobs:
                previous = deps.memory.find(job)
                if known & dedupe_keys(job):
                    status = previous[0].get("status") if previous else "tracked"
                    skipped.append({"company": job["company"], "role": job["role"], "url": job.get("url", ""),
                                    "reason": f"already handled ({status})"})
                else:
                    kept.append(dict(job, location_priority=0, location_label=job.get("location", "")))
        else:
            kept, skipped = screen(jobs, deps.search_config, known)
        memory_context = summarize(deps.memory.all()[-8:])
        selected, reasoning = agents.plan(deps.model, kept, deps.resume, memory_context, state.get("max_drafts", 5))
        events = [f"planner: {len(jobs)} candidates, {len(skipped)} skipped, {len(selected)} handed to the team"]
        return {"selected": selected, "skipped": skipped, "plan_reasoning": reasoning, "events": events}

    def dispatch(state):
        if not state.get("selected"):
            return "save"
        return [Send("application_team", {"job": job}) for job in state["selected"]]

    def application_team(payload):
        job = payload["job"]
        context = summarize(deps.memory.similar(job))
        result = team.invoke({"job": job, "brief": job.get("brief", ""), "memory_context": context})
        draft = {
            "id": record_id(job),
            "job": job,
            "fit": result["fit"],
            "letter": result["letter"],
            "check": result["check"],
            "attempts": result["attempts"],
            "removed_sentences": result.get("removed_sentences", []),
            "history": result.get("history", []),
            "injection_flags": injection_flags(job.get("description", "")),
            "memory_context": context,
        }
        events = [f"application_team[{job['company']} - {job['role']}]: fit {draft['fit']['verdict']} "
                  f"{draft['fit']['score']}, letter attempts {draft['attempts']}, honesty "
                  f"{'passed' if draft['check']['ok'] else 'FAILED'}"]
        return {"drafts": [draft], "events": events}

    def review(state):
        drafts = state.get("drafts") or []
        if not drafts:
            return {"decision": {"approved": [], "declined": []}}
        answer = interrupt({
            "question": "Approve which drafts? Nothing is saved until you answer.",
            "drafts": [{"id": d["id"], "company": d["job"]["company"], "role": d["job"]["role"]} for d in drafts],
        })
        ids = {d["id"] for d in drafts}
        approved = [i for i in (answer or {}).get("approved", []) if i in ids]
        declined = [i for i in (answer or {}).get("declined", []) if i in ids and i not in approved]
        return {"decision": {"approved": approved, "declined": declined}}

    def save(state):
        decision = state.get("decision") or {}
        approved, declined = set(decision.get("approved", [])), set(decision.get("declined", []))
        saved, declined_records = [], []
        for draft in state.get("drafts") or []:
            job = draft["job"]
            base = {"id": draft["id"], "company": job["company"], "role": job["role"], "job_id": str(job.get("job_id") or ""),
                    "url": job.get("url", ""), "date": deps.date.isoformat(), "dedupe_keys": sorted(dedupe_keys(job)),
                    "fit": {k: draft["fit"][k] for k in ("verdict", "score", "strengths", "skills_missing")}}
            if draft["id"] in approved:
                record = output.write_application(deps.policy, draft, deps.resume.contact, date=deps.date)
                deps.memory.put({**base, "status": "Drafted", "folder": record["folder"]})
                saved.append(record)
            elif draft["id"] in declined:
                deps.memory.put({**base, "status": "Declined"})
                declined_records.append(base["id"])
        if saved:
            output.rebuild_index(deps.policy, deps.settings.attach_resume)
        return {"saved": saved, "declined": declined_records,
                "events": [f"save: {len(saved)} folders written, {len(declined_records)} declined"]}

    graph = StateGraph(DraftState)
    graph.add_node("planner", planner)
    graph.add_node("application_team", application_team)
    graph.add_node("review", review)
    graph.add_node("save", save)
    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", dispatch, ["application_team", "save"])
    graph.add_edge("application_team", "review")
    graph.add_edge("review", "save")
    graph.add_edge("save", END)
    return graph.compile(checkpointer=checkpointer)


# =========================================================================== applied graph


class AppliedState(TypedDict, total=False):
    record: dict
    row: dict
    confirmed: bool
    result: dict


def build_applied_graph(deps, checkpointer=None):
    def tracker_updater(state):
        record = state["record"]
        description = ""
        path = deps.policy.output / record["folder"] / "job_description.md"
        if path.is_file():
            description = deps.policy.read_text(path)
        fields = agents.tracker_row_fields(deps.model, record, description)
        row = tracker.make_row({**record, "location": fields["location"], "salary": fields["salary"]}, deps.date)
        row["Date Applied"] = row["Date Applied"].isoformat()
        return {"row": row}

    def confirm(state):
        answer = interrupt({"question": f"Append this row to {deps.settings.tracker}?", "row": state["row"]})
        return {"confirmed": answer is True}

    def append_to_tracker(state):
        row = dict(state["row"], **{"Date Applied": dt.date.fromisoformat(state["row"]["Date Applied"])})
        result = tracker.append_row(deps.settings.tracker, row, deps.policy)
        record = output.update_record(deps.policy, state["record"], status="Applied", applied_on=state["row"]["Date Applied"])
        if deps.memory.get(record["id"]):
            deps.memory.update(record["id"], status="Applied", applied_on=record["applied_on"])
        else:
            deps.memory.put({"id": record["id"], "company": record["company"], "role": record["role"],
                             "job_id": record.get("job_id", ""), "url": record.get("url", ""), "status": "Applied",
                             "date": record["drafted_on"], "applied_on": record["applied_on"],
                             "dedupe_keys": sorted(dedupe_keys(record))})
        output.rebuild_index(deps.policy, deps.settings.attach_resume)
        return {"result": result}

    graph = StateGraph(AppliedState)
    graph.add_node("tracker_updater", tracker_updater)
    graph.add_node("confirm", confirm)
    graph.add_node("append_to_tracker", append_to_tracker)
    graph.add_edge(START, "tracker_updater")
    graph.add_edge("tracker_updater", "confirm")
    graph.add_conditional_edges("confirm", lambda s: "append_to_tracker" if s.get("confirmed") else END,
                                ["append_to_tracker", END])
    graph.add_edge("append_to_tracker", END)
    return graph.compile(checkpointer=checkpointer)
