"""Paths and settings.

Nothing personal lives in this (public) repo. At runtime on your Mac the copilot reads
your resume and tracker from ~/Downloads and writes drafts to ~/Downloads/Job Applications.
Its own memory lives in ~/.application-copilot. Every path can be changed with
`python -m copilot setup`, environment variables or command-line flags.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

OWNER = "PRIYANKA-SELVAM"
REPO = "application-copilot"
MODEL = os.environ.get("COPILOT_MODEL", "gemini-3.1-flash-lite")
PUBLIC_RESUME_URL = "https://priyanka-selvam.github.io/portfolio/resume.pdf"
PAGES_URL = "https://priyanka-selvam.github.io/application-copilot/"

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_RESUME = REPO_ROOT / "data" / "sample_resume.md"  # synthetic candidate for demos, tests and evals
SAMPLE_TRACKER = REPO_ROOT / "data" / "demo_tracker.csv"
BOARDS_FILE = REPO_ROOT / "data" / "boards.json"

DOWNLOADS = Path("~/Downloads").expanduser()
DEFAULT_RESUME = DOWNLOADS / "Priyanka_AIML_GenAI_Resume_with_GitHub.docx"
DEFAULT_ATTACH = DOWNLOADS / "Priyanka_AIML_GenAI_Resume_with_GitHub.pdf"
DEFAULT_TRACKER = DOWNLOADS / "Job_Applications.xlsx"
DEFAULT_OUTPUT = DOWNLOADS / "Job Applications"

TRACKER_COLUMNS = ["Date Applied", "Company", "Role", "Job ID", "Location", "Salary Range"]


@dataclass
class Settings:
    home: Path          # the copilot's own state (memory, checkpoints, backups)
    resume: Path        # read-only source of truth for claims
    tracker: Path       # your Excel (or CSV) tracker; only changed by `applied`
    output: Path        # where role folders are created
    attach_resume: Path  # the resume file the index tells you to attach

    @property
    def state_dir(self):
        return self.home / "state"

    @property
    def checkpoints_db(self):
        return self.state_dir / "checkpoints.sqlite"

    @property
    def memory_db(self):
        return self.state_dir / "memory.sqlite"

    @property
    def backups_dir(self):
        return self.home / "backups"


def _config(home):
    config_file = home / "config.json"
    if config_file.exists():
        try:
            return json.loads(config_file.read_text())
        except ValueError:
            raise SystemExit(f"{config_file} is not valid JSON; fix or delete it, then run `python -m copilot setup`.")
    return {}


def load_settings(*, home=None, resume=None, tracker=None, output=None, attach_resume=None, env=None):
    """Precedence: explicit argument > environment variable > ~/.application-copilot/config.json > default."""
    env = os.environ if env is None else env
    home = Path(home or env.get("COPILOT_HOME") or "~/.application-copilot").expanduser()
    saved = _config(home)

    def pick(value, var, key, default):
        return Path(value or env.get(var) or saved.get(key) or default).expanduser()

    return Settings(
        home=home,
        resume=pick(resume, "COPILOT_RESUME", "resume", DEFAULT_RESUME),
        tracker=pick(tracker, "COPILOT_TRACKER", "tracker", DEFAULT_TRACKER),
        output=pick(output, "COPILOT_OUTPUT", "output", DEFAULT_OUTPUT),
        attach_resume=pick(attach_resume, "COPILOT_ATTACH_RESUME", "attach_resume", DEFAULT_ATTACH),
    )


def save_config(home, **values):
    home = Path(home).expanduser()
    home.mkdir(parents=True, exist_ok=True)
    config_file = home / "config.json"
    current = _config(home)
    current.update({k: str(v) for k, v in values.items() if v})
    config_file.write_text(json.dumps(current, indent=2) + "\n")
    return config_file


def load_search_config(path=BOARDS_FILE):
    return json.loads(Path(path).read_text())
