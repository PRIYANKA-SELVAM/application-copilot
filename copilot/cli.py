"""Command-line interface. Run `python -m copilot --help`.

    python -m copilot setup      remember where your resume, tracker and output folder are
    python -m copilot hunt       search job boards, draft the best new matches, ask you to approve
    python -m copilot draft      draft one role from a job description you saved to a file
    python -m copilot review     finish a review you left unanswered
    python -m copilot applied    after you apply: add the role to your tracker (asks first)
    python -m copilot list       what the copilot remembers
"""

import argparse
import datetime as dt
import json
import os
import shutil
import sqlite3
import sys
import textwrap
import uuid
from pathlib import Path

from .config import REPO_ROOT, SAMPLE_RESUME, SAMPLE_TRACKER, load_search_config, load_settings, save_config
from .fsguard import PathPolicy
from .graph import Deps, build_applied_graph, build_draft_graph
from .llm import GeminiModel, ModelError
from .memory import ApplicationMemory
from .offline import OfflineModel
from .resume import load_resume
from .sources import collect

DEMO_HOME = REPO_ROOT / "out" / "demo"


# --------------------------------------------------------------------------- wiring


def settings_for(args):
    if getattr(args, "demo", False):
        DEMO_HOME.mkdir(parents=True, exist_ok=True)
        tracker = DEMO_HOME / "tracker.csv"
        if not tracker.exists():
            shutil.copyfile(SAMPLE_TRACKER, tracker)
        return load_settings(home=DEMO_HOME / "home", resume=SAMPLE_RESUME, tracker=tracker,
                             output=DEMO_HOME / "Job Applications", attach_resume=DEMO_HOME / "resume.pdf", env={})
    return load_settings(resume=getattr(args, "resume", None), tracker=getattr(args, "tracker", None),
                         output=getattr(args, "output", None))


def model_for(args, env=os.environ):
    if getattr(args, "offline", False):
        return OfflineModel()
    key = env.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise SystemExit("GEMINI_API_KEY is not set. Get a free key at https://aistudio.google.com/apikey and run\n"
                         "  export GEMINI_API_KEY=...\nor try the pipeline without a model: add --offline.")
    return GeminiModel(key, min_interval=4.5)  # free tier: stay under 15 requests/minute


def open_deps(args, model=None):
    settings = settings_for(args)
    policy = PathPolicy(settings)
    if not settings.resume.exists():
        raise SystemExit(f"Resume not found: {settings.resume}\nRun `python -m copilot setup --resume PATH` "
                         "(a .docx, .pdf or .md file), or try `--demo`.")
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    memory = ApplicationMemory.open(policy.state_path("state", "memory.sqlite"))
    deps = Deps(model=model or model_for(args), resume=load_resume(settings.resume, policy), memory=memory,
                policy=policy, settings=settings, search_config=load_search_config())
    return deps


def checkpointer(deps):
    from langgraph.checkpoint.sqlite import SqliteSaver
    conn = sqlite3.connect(str(deps.policy.state_path("state", "checkpoints.sqlite")), check_same_thread=False)
    return SqliteSaver(conn)


def pending_file(deps):
    return deps.policy.state_path("state", "pending.json")


def set_pending(deps, kind, thread_id):
    path = pending_file(deps)
    data = json.loads(path.read_text()) if path.exists() else {}
    if thread_id:
        data[kind] = thread_id
    else:
        data.pop(kind, None)
    path.write_text(json.dumps(data))


def get_pending(deps, kind):
    path = pending_file(deps)
    return (json.loads(path.read_text()) if path.exists() else {}).get(kind)


# --------------------------------------------------------------------------- human review


def show_draft(number, total, draft, out=print):
    job, fit, check = draft["job"], draft["fit"], draft["check"]
    out("")
    out(f"=== [{number}/{total}] {job['company']} - {job['role']}" + (f" (Job ID {job['job_id']})" if job.get("job_id") else ""))
    out(f"    {job.get('location', '')} | salary: {job.get('salary') or 'not listed'} | sponsorship: "
        f"{job.get('sponsorship') or 'not mentioned'}")
    if job.get("url"):
        out(f"    {job['url']}")
    out(f"    Fit: {fit['verdict']} {fit['score']}/100 (skill coverage {fit['coverage_pct']}%)")
    if fit["strengths"]:
        out("    Strengths: " + "; ".join(s["point"] for s in fit["strengths"][:4]))
    if fit["gaps"]:
        out("    Gaps:      " + "; ".join(g["point"] for g in fit["gaps"][:6]))
    honesty = "passed" if check["ok"] else "FAILED: " + " ".join(check["issues"])
    out(f"    Honesty check: {honesty} (letter drafts: {draft['attempts']})")
    if draft.get("removed_sentences"):
        out(f"    Removed {len(draft['removed_sentences'])} sentence(s) that made unsupported claims.")
    if draft.get("injection_flags"):
        out("    WARNING: the posting contains text aimed at AI tools (ignored): " + "; ".join(draft["injection_flags"][:3]))


def review_drafts(drafts, ask=input, out=print):
    """Ask about each draft. Returns {"approved": [...], "declined": [...]} (undecided ones are neither)."""
    approved, declined = [], []
    for number, draft in enumerate(drafts, 1):
        show_draft(number, len(drafts), draft, out)
        while True:
            choice = ask("    [a]pprove and save / [v]iew letter / [d]ecline (remember, don't suggest again) / "
                         "[s]kip for now > ").strip().lower()[:1]
            if choice == "v":
                out("")
                out(textwrap.indent(draft["letter"], "      "))
                out("")
                continue
            if choice == "a":
                approved.append(draft["id"])
            elif choice == "d":
                declined.append(draft["id"])
            break
    return {"approved": approved, "declined": declined}


def finish_draft_run(deps, graph, config, result, ask=input, out=print):
    from langgraph.types import Command
    if "__interrupt__" in result:
        drafts = graph.get_state(config).values.get("drafts") or []
        out(f"\n{len(drafts)} draft(s) ready. Nothing has been saved yet.")
        decision = review_drafts(drafts, ask, out)
        result = graph.invoke(Command(resume=decision), config)
    set_pending(deps, "draft", None)
    for event in result.get("events") or []:
        out(f"  - {event}")
    for skipped in (result.get("skipped") or [])[:15]:
        out(f"  skipped: {skipped['company']} - {skipped['role']} ({skipped['reason']})")
    if result.get("saved"):
        out(f"\nSaved {len(result['saved'])} folder(s) in {deps.settings.output}:")
        for record in result["saved"]:
            out(f"  {record['folder']}")
        out(f"Open {deps.settings.output / 'index.md'} for apply links. Attach {deps.settings.attach_resume}.")
        out("After you apply, run `python -m copilot applied` to add it to your tracker.")
    else:
        out("\nNothing was saved.")
    return result


def run_draft_graph(deps, jobs, mode, max_drafts, ask=input, out=print):
    graph = build_draft_graph(deps, checkpointer(deps))
    thread = f"draft-{dt.datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    config = {"configurable": {"thread_id": thread}}
    set_pending(deps, "draft", thread)
    out(f"Planner and team are working on {len(jobs)} candidate role(s) with {getattr(deps.model, 'name', 'model')}...")
    result = graph.invoke({"mode": mode, "jobs": jobs, "max_drafts": max_drafts}, config)
    return finish_draft_run(deps, graph, config, result, ask, out)


# --------------------------------------------------------------------------- commands


def cmd_setup(args):
    home = Path(os.environ.get("COPILOT_HOME") or "~/.application-copilot").expanduser()
    path = save_config(home, resume=args.resume, tracker=args.tracker, output=args.output, attach_resume=args.attach_resume)
    settings = load_settings()
    print(f"Saved {path}")
    for label, value in [("Resume (read-only)", settings.resume), ("Resume to attach", settings.attach_resume),
                         ("Tracker (append after you confirm)", settings.tracker), ("Drafts folder", settings.output),
                         ("Memory and backups", settings.home)]:
        print(f"  {label:36} {value}{'' if Path(value).exists() or label.startswith(('Drafts', 'Memory')) else '  (not found)'}")
    print("The copilot reads and writes only these locations.")


def cmd_hunt(args, ask=input, out=print):
    deps = open_deps(args)
    config = deps.search_config
    if args.boards:
        wanted = {b.strip().lower() for b in args.boards.split(",")}
        config = dict(config, boards=[b for b in config["boards"] if b["name"].lower() in wanted])
    out(f"Searching {len(config['boards'])} job boards (read-only)...")
    adzuna = {"app_id": os.environ.get("ADZUNA_APP_ID"), "app_key": os.environ.get("ADZUNA_APP_KEY")}
    jobs, failed = collect(config, adzuna=adzuna)
    out(f"Found {len(jobs)} postings" + (f"; {len(failed)} board(s) failed: {', '.join(failed)}" if failed else ""))
    deps.search_config = config
    return run_draft_graph(deps, jobs, "hunt", args.max or config.get("max_drafts", 5), ask, out)


def cmd_draft(args, ask=input, out=print):
    deps = open_deps(args)
    text = sys.stdin.read() if args.jd == "-" else Path(args.jd).expanduser().read_text(encoding="utf-8")
    job = {"key": f"pasted:{args.company}|{args.role}|{args.job_id or ''}".lower(), "source": "pasted",
           "company": args.company, "role": args.role, "job_id": args.job_id or "", "location": args.location or "",
           "url": args.url or "", "salary": args.salary or "", "description": text, "posted": ""}
    from .sources import location_from_text, salary_from_text, sponsorship_from_text
    job["salary"] = job["salary"] or salary_from_text(text)
    job["location"] = job["location"] or location_from_text(text)
    job["sponsorship"], job["sponsorship_evidence"] = sponsorship_from_text(text)
    return run_draft_graph(deps, [job], "draft", 1, ask, out)


def cmd_review(args, ask=input, out=print):
    deps = open_deps(args)
    thread = get_pending(deps, "draft")
    if not thread:
        out("No review is waiting.")
        return None
    graph = build_draft_graph(deps, checkpointer(deps))
    config = {"configurable": {"thread_id": thread}}
    state = graph.get_state(config)
    if not state.next:
        set_pending(deps, "draft", None)
        out("No review is waiting.")
        return None
    if any(task.interrupts for task in state.tasks):
        return finish_draft_run(deps, graph, config, {"__interrupt__": True}, ask, out)
    out("The last run stopped before the review (e.g. a model error). Continuing from its checkpoint...")
    return finish_draft_run(deps, graph, config, graph.invoke(None, config), ask, out)


def cmd_applied(args, ask=input, out=print):
    from langgraph.types import Command

    from .output import read_records
    deps = open_deps(args, model=OfflineModel() if args.offline or not os.environ.get("GEMINI_API_KEY") else None)
    records = [r for r in read_records(deps.policy) if r.get("status") == "Drafted"]
    if args.folder:
        records = [r for r in records if args.folder.lower() in r["folder"].lower()]
    if not records:
        out("No drafted applications waiting to be marked as applied.")
        return None
    for number, record in enumerate(records, 1):
        out(f"  {number}. {record['folder']}")
    choice = ask("Which one did you apply to? (number, blank to cancel) > ").strip()
    if not choice.isdigit() or not 1 <= int(choice) <= len(records):
        out("Cancelled. Nothing changed.")
        return None
    record = records[int(choice) - 1]
    graph = build_applied_graph(deps, checkpointer(deps))
    config = {"configurable": {"thread_id": f"applied-{record['id']}-{uuid.uuid4().hex[:6]}"}}
    result = graph.invoke({"record": record}, config)
    row = result["__interrupt__"][0].value["row"]
    out("\nThe tracker_updater agent prepared this row:")
    for key, value in row.items():
        out(f"  {key:13} {value}")
    answer = ask(f"Append it to {deps.settings.tracker}? [y/N] > ").strip().lower()
    result = graph.invoke(Command(resume=answer in ("y", "yes")), config)
    if result.get("result"):
        out(f"Added row {result['result']['row_number']} to {result['result']['path']}"
            + (f" (backup: {result['result']['backup']})" if result["result"].get("backup") else ""))
    else:
        out("Not added. Your tracker was not changed.")
    return result


def cmd_list(args, out=print):
    deps = open_deps(args, model=OfflineModel())
    records = sorted(deps.memory.all(), key=lambda r: r.get("date", ""))
    if not records:
        out("Memory is empty.")
    for r in records:
        out(f"{r.get('date', '?')}  {r.get('status', '?'):9} {r.get('company')} - {r.get('role')}"
            f"  (fit {(r.get('fit') or {}).get('verdict', '-')})")


def parser():
    top = argparse.ArgumentParser(prog="python -m copilot", description="Multi-agent job application copilot (LangGraph).")
    sub = top.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--offline", action="store_true", help="use the built-in template model instead of Gemini")
        p.add_argument("--demo", action="store_true", help="use the synthetic sample resume and a demo folder in out/demo")
        p.add_argument("--resume", help="resume file for this run (.docx, .pdf or .md)")
        p.add_argument("--tracker", help="tracker file for this run (.xlsx or .csv)")
        p.add_argument("--output", help="folder for drafts for this run")
        return p

    setup = sub.add_parser("setup", help="remember your file locations")
    for name in ("resume", "tracker", "output", "attach-resume"):
        setup.add_argument(f"--{name}")
    hunt = common(sub.add_parser("hunt", help="search job boards and draft the best new matches"))
    hunt.add_argument("--max", type=int, help="most roles to draft (default 5)")
    hunt.add_argument("--boards", help="comma-separated board names to search (default: all in data/boards.json)")
    draft = common(sub.add_parser("draft", help="draft one role from a job description file"))
    draft.add_argument("--jd", required=True, help="text file with the job description ('-' reads stdin)")
    draft.add_argument("--company", required=True)
    draft.add_argument("--role", required=True)
    draft.add_argument("--job-id")
    draft.add_argument("--location")
    draft.add_argument("--salary")
    draft.add_argument("--url", help="the posting's link (recorded for you; never opened or submitted)")
    common(sub.add_parser("review", help="finish an unanswered review"))
    applied = common(sub.add_parser("applied", help="record an application you submitted in your tracker"))
    applied.add_argument("--folder", help="part of the role folder name")
    common(sub.add_parser("list", help="show remembered applications"))
    return top


def main(argv=None):
    args = parser().parse_args(argv)
    handlers = {"setup": cmd_setup, "hunt": cmd_hunt, "draft": cmd_draft, "review": cmd_review,
                "applied": cmd_applied, "list": cmd_list}
    try:
        handlers[args.command](args)
    except ModelError as error:
        raise SystemExit(f"Model error: {error}. Nothing was saved; run `python -m copilot review` if a review is waiting.")
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Nothing unapproved was saved. `python -m copilot review` resumes a pending review.")
