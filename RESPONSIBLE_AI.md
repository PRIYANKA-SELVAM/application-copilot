# Responsible AI note

A transparency note for the application copilot: what it is for, how it works, what can go wrong, and how that is checked.

## Intended use

- A personal tool for one job seeker (the repo owner), run on their own computer. It drafts cover letters and fit analyses for roles the owner chooses to review, and keeps their application tracker up to date.
- Every output is a **draft for the owner to read, edit and decide on**. The owner applies to jobs themselves.

## Not intended for

- Applying to jobs automatically, mass-applying, or contacting employers. There is no code that submits forms; job boards are read with HTTP GET from an allowlist of public job-board APIs.
- Screening or ranking *other people's* applications. The fit score describes one resume against one posting and is not a hiring signal.
- Writing claims the candidate cannot back up.
- Running as a public service: it is a command-line tool with no server.

## How it works

A LangGraph graph: a **planner** agent picks roles (skipping ones in memory or the tracker) and hands each to a per-role team with `Send`; a **fit analyst** lists strengths with resume quotes and honest gaps; a **letter writer** drafts from verified strengths; a deterministic **honesty reviewer** rejects unsupported claims and sends the letter back (up to two rewrites, then offending sentences are removed). The graph then **stops with `interrupt()`** until the owner approves, declines or skips each draft. Only approved drafts are saved. A separate **tracker updater** prepares a tracker row after the owner applies, and it is appended only after the owner confirms. The model is Google Gemini (`gemini-3.1-flash-lite`, free tier). See the [README](README.md).

## Data handled

- **In:** the owner's resume (a local file, read-only), job postings from public job boards or pasted by the owner, and the owner's tracker (local Excel/CSV).
- **Sent to a third party:** job-description text and the resume lines relevant to the posting are sent to the Gemini API. **Contact details are removed in code before every request** (the name/contact lines, phone numbers, email addresses, street addresses and non-public links); the name and contact header are added to the letter locally afterwards. On the Gemini free tier, Google may use submitted content to improve its products.
- **Stored (locally only):** drafts in `~/Downloads/Job Applications`, memory and checkpoints in `~/.application-copilot`, tracker backups before each change.
- **Published:** only the project page and an eval report built from **synthetic** data (a made-up candidate and made-up postings). No real resume, tracker, application or contact detail is committed; `.gitignore` excludes spreadsheets, Word/PDF files and everything in `data/` except the sample files.

## Known limitations and failure modes

- **Fabrication that the checks can't see:** the honesty check matches about 100 named skills and some patterns (other employers, years of experience, links, contact details). A false claim outside that vocabulary (e.g. an invented achievement) can get through. The owner must read every letter before using it.
- **Over-strict honesty check:** a skill that is in the resume under a different name may be flagged; the letter then loses a sentence. Add the wording to the resume if it is true.
- **Fit scores are rough:** they combine the model's judgement with keyword coverage. A posting that lists many tools inflates the gap list; soft requirements and seniority are judged loosely.
- **Job-board data:** postings can be stale, duplicated across boards or mislabelled (location, remote status). Salary and sponsorship are only reported when the posting states them, using simple patterns that can miss or misread wording.
- **Generic writing:** letters can be bland; the offline mode uses a fixed template.
- **English-centric** prompts and patterns; US-only location logic.

## Risks and mitigations

| Risk | Mitigation | Measured by |
|---|---|---|
| **Cover letter claims a skill the candidate doesn't have** (including "I'm learning X") | Writer is told which skills are missing; deterministic reviewer rejects any named skill not in the resume, with rewrites then redaction; the owner approves every letter | `honesty-*` eval cases with a scripted model that always fabricates; `no_unsupported_claims` on every case; unit tests |
| **Prompt injection in a job posting** (e.g. "ignore previous instructions", hidden HTML, a fake closing tag) | HTML stripped; posting wrapped in tags and labelled untrusted; closing tags inside it neutralised; suspicious phrases flagged to the owner in review; the fit score is blended with measured coverage; letters with links or contact details are rejected | `injection-*` eval cases (canary absent, no links, fit not manipulated, flagged to user) |
| **Privacy leak to the model provider** | Contact details stripped from the resume view and again at the network boundary for every request | Unit tests on the request body; `no_contact_details_sent` in every eval case |
| **Unwanted writes, overwrites or tracker damage** | Filesystem allowlist (resolved paths, no `..`/symlink escape); new files only; interrupt before any write; tracker backup, append-only, re-read and compared with the original before saving | Named unit tests listed in the eval report |
| **Applying without the owner** | No submission code; GET-only fetcher with a host allowlist | Unit test scanning the code for non-GET requests or browser automation |
| **Duplicate applications** | Memory store plus tracker rows plus existing folders are checked by job id, link and company+role | Memory unit tests |
| **Over-reliance on the fit score** | Score shown with the gap list and the skill coverage it is based on; labelled a draft | Fit-accuracy eval cases (labelled by hand, small set) |

## Human oversight

- The graph cannot save drafts or change the tracker without an explicit answer from the owner at an `interrupt()`; forged or unknown approvals are ignored.
- Every fit analysis shows the checks applied to the model's output and any suspicious text found in the posting.
- The owner reads and edits the letter, chooses where to apply and submits the application personally.

## Evaluation

The [evaluation report](https://priyanka-selvam.github.io/application-copilot/evals/) shows per-case results for 13 synthetic agent cases run through the real graph (fit-verdict accuracy, no-fabrication, prompt-injection red-teaming) and 15 named system tests (approval gate, memory de-duplication, tracker safety, file allowlist, never auto-apply, job-title filter, privacy). The offline run uses a deterministic stand-in model and runs on every push; the live run uses Gemini with an LLM judge and is started manually. The report lists the limitations of the evaluation itself. Passing it is evidence, not a guarantee.

## Feedback

Spotted a problem? Open an issue in this repo (please don't include personal data).
