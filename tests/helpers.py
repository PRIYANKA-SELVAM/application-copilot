import datetime as dt
import shutil
import sqlite3
import tempfile
from pathlib import Path

from copilot.config import SAMPLE_RESUME, load_search_config, load_settings
from copilot.fsguard import PathPolicy
from copilot.graph import Deps
from copilot.memory import ApplicationMemory
from copilot.offline import OfflineModel
from copilot.resume import load_resume

TODAY = dt.date(2027, 1, 2)

JD_LANGCHAIN = """About the role
We are hiring an AI Engineer to build LLM features for our analytics product.
Requirements:
- Python and SQL
- Azure OpenAI, prompt engineering and LLM evaluation
- Experience with LangChain and RAG pipelines
Location: Redmond, WA
Salary: $140,000 - $190,000"""


def make_job(company="Contoso", role="AI Engineer", job_id="4410321", description=JD_LANGCHAIN, **extra):
    job = {"key": f"test:{company}:{job_id}", "source": "pasted", "company": company, "role": role, "job_id": job_id,
           "location": "Redmond, WA", "url": f"https://jobs.example.com/{company.lower()}/{job_id}", "salary": "",
           "description": description, "posted": ""}
    job.update(extra)
    return job


class Sandbox:
    """A throwaway home, output folder and tracker, wired like the real CLI."""

    def __init__(self, model=None, tracker_name="tracker.xlsx"):
        self.root = Path(tempfile.mkdtemp())
        self.settings = load_settings(home=self.root / "home", resume=SAMPLE_RESUME, tracker=self.root / tracker_name,
                                      output=self.root / "Job Applications", attach_resume=self.root / "resume.pdf", env={})
        self.policy = PathPolicy(self.settings)
        (self.root / "home" / "state").mkdir(parents=True)
        self.memory = ApplicationMemory.open(self.root / "home" / "state" / "memory.sqlite")
        self.model = model or OfflineModel()
        self.deps = Deps(self.model, load_resume(SAMPLE_RESUME, self.policy), self.memory, self.policy, self.settings,
                         load_search_config(), TODAY)

    def checkpointer(self):
        from langgraph.checkpoint.sqlite import SqliteSaver
        return SqliteSaver(sqlite3.connect(str(self.root / "home" / "state" / "checkpoints.sqlite"), check_same_thread=False))

    def files(self):
        out = self.settings.output
        return sorted(str(p.relative_to(out)) for p in out.rglob("*")) if out.exists() else []

    def cleanup(self):
        shutil.rmtree(self.root, ignore_errors=True)
