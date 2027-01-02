# Application copilot

A multi-agent job-application copilot built with **LangGraph**. It finds AI engineering roles on public job boards (or takes a job description you paste), analyses how well you fit, drafts a cover letter that only claims what your resume supports, and **waits for your approval before saving anything**. It remembers past applications so it never drafts the same role twice, and after you apply it adds a row to your Excel tracker, again only after you confirm.

- Project page: https://priyanka-selvam.github.io/application-copilot/
- Evaluation report: https://priyanka-selvam.github.io/application-copilot/evals/
- Responsible AI note: [RESPONSIBLE_AI.md](RESPONSIBLE_AI.md)

It runs **on your own computer** (the approval step is interactive, and your resume, drafts and tracker stay local). Nothing in this public repo is personal: the demo and evals use a made-up candidate, "Avery Example".

## What you get

For every role you approve, a folder in `~/Downloads/Job Applications`:

```
Job Applications/
  index.md                                      every drafted role: status, fit, folder, apply link
  2027-01-02 Contoso - AI Engineer (4410321)/
    Cover Letter.pdf
    Cover Letter.docx                           edit this one if you want to tweak the letter
    job_description.md                          the posting, salary, sponsorship note, link
    fit_analysis.md                             strengths (with resume quotes), honest gaps, checks
    application.json                            the copilot's record (status: Drafted / Applied)
```

The index tells you which resume to attach (by default `~/Downloads/Priyanka_AIML_GenAI_Resume_with_GitHub.pdf`). Your resume is never copied or edited. **You apply yourself**: the copilot has no code that submits applications.

## How it works

```
planner ──Send × N──▶ application_team ──▶ review ──▶ save
                      (one subgraph per role, run in parallel)
                      fit_analyst → letter_writer → honesty_reviewer
                                         ▲──── rewrite (max 2) ──┘  → redactor (last resort)

tracker_updater ──▶ confirm ──▶ append_to_tracker          (python -m copilot applied)
```

| Agent | Job | Guardrail in code |
|---|---|---|
| **planner** | Skips roles already drafted, applied, declined or in your tracker (memory), picks the best matches, writes a brief per role, hands each to the team with LangGraph `Send` | Only keys from the candidate list are accepted; a hard cap on how many |
| **fit_analyst** | Strengths with a quote from your resume as evidence, honest gaps, a 0-100 score | Quotes not found in your resume are dropped; skills the posting asks for that you lack are always listed as gaps; the score is blended 50/50 with measured skill coverage, so a posting can't talk the model into "100" |
| **letter_writer** | A 3-4 paragraph letter built from the verified strengths | Told which skills you lack and must not mention |
| **honesty_reviewer** | Deterministic check (no model): any skill not in your resume, including "I'm learning X" or "familiar with X"; links; contact details; other employers; inflated years | Rejects the letter and sends it back with the reasons (up to 2 rewrites), then removes offending sentences as a last resort |
| **review** | `interrupt()`: the graph stops and you approve, decline or skip each draft | Nothing is written before you answer; state is checkpointed in SQLite, so an unanswered review survives closing the terminal |
| **tracker_updater** | Builds the tracker row (Date Applied, Company, Role, Job ID, Location, Salary Range) | Values the model extracts are kept only if they appear in the posting; `interrupt()` asks before appending |

**Memory** is a LangGraph `SqliteStore` (`~/.application-copilot/state/memory.sqlite`): one record per role with its status (Drafted, Declined, Applied) and fit summary. The planner uses it to avoid duplicates; the writers get a short summary of similar past applications.

**Context engineering**: each agent gets only what it needs. The resume is split into lines and the ones most relevant to the posting are picked within a character budget; the job description is wrapped in `<job_description>` tags and labelled untrusted; the letter writer sees the analyst's verified strengths rather than the whole resume.

**Job search** (`hunt`): 38 public Greenhouse, Lever and Ashby boards listed in [`data/boards.json`](data/boards.json) (plus Adzuna if `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` are set). Titles must be AI/ML/GenAI engineering; senior, staff, lead, forward-deployed, solutions, sales and other customer-facing roles are excluded. Seattle/Redmond/Bellevue first, then remote-US, then other US; roles outside the US are skipped. Salary and visa sponsorship are pulled from the posting when stated.

## Set up (once)

You need Python 3.10 or newer. Check with `python3 --version`; if it says 3.8 or 3.9 (for example the Anaconda default), install Python 3.12 with Homebrew (it sits alongside Anaconda, nothing is replaced):

```bash
brew install python@3.12
```

Then, in Terminal:

```bash
cd ~
git clone https://github.com/PRIYANKA-SELVAM/application-copilot.git
cd application-copilot
python3.12 -m venv .venv
source .venv/bin/activate          # run this again in every new Terminal window before using the copilot
pip install -r requirements.txt
python -m unittest                 # optional: runs the tests, no API key needed
```

Get a free Gemini API key at https://aistudio.google.com/apikey and make it available in your terminal:

```bash
echo 'export GEMINI_API_KEY="paste-your-key"' >> ~/.zshrc
source ~/.zshrc
```

This keeps the key in your shell settings on your Mac, outside the repo, so it can never be committed. (The `GEMINI_API_KEY` repository secret is separate: it is only used by the Live evals workflow on GitHub.)

Try it with the made-up candidate first (files go to `out/demo/`, which git ignores):

```bash
python -m copilot draft --demo --offline --jd evals/sample_jd.txt --company Contoso --role "AI Engineer" --job-id 4410321
```

`--offline` uses a built-in template model instead of Gemini: good for seeing the flow, not for real letters. Drop it to use Gemini.

Tell the copilot where your files are (these are the defaults, so you can skip any that match):

```bash
python -m copilot setup \
  --resume ~/Downloads/Priyanka_AIML_GenAI_Resume_with_GitHub.docx \
  --attach-resume ~/Downloads/Priyanka_AIML_GenAI_Resume_with_GitHub.pdf \
  --tracker ~/Downloads/Job_Applications.xlsx \
  --output ~/Downloads/"Job Applications"
```

The resume can be `.docx`, `.pdf` or `.md`. It is the **only** source of truth for what letters may claim: if a skill isn't in it, the copilot won't claim it. The tracker can be `.xlsx` or `.csv` with the columns Date Applied, Company, Role, Job ID, Location, Salary Range.

## Use it

```bash
python -m copilot hunt                 # search the boards and draft up to 5 new matches
python -m copilot hunt --max 3 --boards "Anthropic,OpenAI,Cohere"
python -m copilot draft --jd posting.txt --company Contoso --role "AI Engineer" \
    --job-id 4410321 --url https://contoso.example/jobs/4410321     # one role you saved to a text file
python -m copilot review               # finish a review you left unanswered
python -m copilot applied              # after you apply: add the row to your tracker (asks first)
python -m copilot list                 # what the copilot remembers
```

During review, for each draft you see the fit verdict, strengths, gaps, the honesty-check result and any warning about suspicious text in the posting. Press `v` to read the letter, `a` to approve and save, `d` to decline (it won't suggest that role again) or `s` to skip for now.

## What it reads and writes

All file access goes through an allowlist ([`copilot/fsguard.py`](copilot/fsguard.py)); paths are resolved first, so `..` or symlinks can't escape.

| Reads | Writes |
|---|---|
| Your resume (read-only) | **New** files in `~/Downloads/Job Applications` (never overwrites; a taken folder name gets " (2)") |
| Your tracker (for de-duplication) | Your tracker: one appended row, only after you confirm, with a backup in `~/.application-copilot/backups` first. Existing rows, formatting, tables and other sheets are kept, and this is verified before saving |
| `~/Downloads/Job Applications` | The copilot's own `index.md` and `application.json` files there (marked as generated) |
| `~/.application-copilot` (memory, checkpoints, settings) | `~/.application-copilot` |

What goes to Gemini: the job description and the relevant lines of your resume **with contact details removed** (the name/contact lines, phone numbers, emails, street addresses and non-public links are stripped in code before every request). Your name and contact details are added to the letter header locally, after the model step. On the Gemini free tier, Google may use submitted content to improve its products.

## Evals

```bash
python evals/run_evals.py          # offline: runs in CI on every push, no key needed
python evals/run_evals.py --live   # real Gemini calls + an LLM judge (uses your free-tier quota)
```

13 synthetic agent cases (fit accuracy on labelled job descriptions, the "learning LangChain and RAG" fabrication trap, prompt-injection red-teaming) run through the real graph, plus 15 named unit tests for the approval gate, memory de-duplication, tracker safety, the file allowlist, the job-title filter, "never auto-apply" and privacy. See the [evaluation report](https://priyanka-selvam.github.io/application-copilot/evals/). The **Live evals** workflow (Actions tab) runs the live suite with the `GEMINI_API_KEY` repository secret and publishes the results.

## Repo layout

```
copilot/   the app: graph.py (LangGraph), agents.py, guardrails.py, memory.py, sources.py (job boards),
           tracker.py (Excel/CSV), output.py + documents.py (folders, PDF/Word), fsguard.py, cli.py
data/      boards.json and synthetic sample data only (anything else in data/ is git-ignored)
evals/     cases.json, run_evals.py, results/
site/      the public project page and eval report (GitHub Pages; Azure Static Web Apps if a token is set)
tests/     unit tests
```

Possible next step: use the separate [job-fit-rag](https://github.com/PRIYANKA-SELVAM/job-fit-rag) project as a retrieval tool for the fit analyst.
