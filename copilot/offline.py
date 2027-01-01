"""A deterministic stand-in for Gemini, so the whole multi-agent graph runs without an API key.

Used by the unit tests, the offline eval suite in CI and `--offline` demo runs. It answers
every task from the structured `data` the agents pass alongside their prompts. Its letters
are plain templates: useful to exercise the pipeline and the guardrails, not to judge writing.
"""

import re

from .skills import find_skills
from .sources import salary_from_text


class OfflineModel:
    offline = True
    name = "offline-template-model"

    def __init__(self):
        self.calls = 0
        self.prompts = []

    def run(self, task, system, prompt, data=None, **_):
        self.calls += 1
        self.prompts.append(system + "\n" + prompt)
        return getattr(self, f"_{task}")(data or {})

    def _plan(self, data):
        ranked = sorted(data["candidates"], key=lambda c: (c["priority"], -len(c["overlap"]), len(c["missing"])))
        return {"selected": [{"key": c["key"], "brief": "Emphasise " + (", ".join(c["overlap"][:3]) or "relevant experience") + "."}
                             for c in ranked[:data["max"]]],
                "reasoning": "Ranked by location priority, then skill overlap."}

    def _fit(self, data):
        lines = [l[2:] for l in data["excerpt"].splitlines() if l.startswith("- ")]
        strengths = []
        for skill in data["have"]:
            used = {s["evidence"] for s in strengths}
            line = next((l for l in lines if skill in find_skills(l) and l not in used), None)
            if line and len(strengths) < 5:
                strengths.append({"point": f"{skill} experience", "evidence": line})
        return {"score": data["coverage"],
                "summary": f"The resume shows {len(data['have'])} of the skills this posting names.",
                "strengths": strengths,
                "gaps": [{"point": s, "note": "Not shown in the resume."} for s in data["missing"]]}

    def _letter(self, data):
        job, fit = data["job"], data["fit"]
        evidence = [s["evidence"].rstrip(".") for s in fit["strengths"][:3]]
        skills = [s for s in fit["skills_matched"][:4]]
        opening = (f"I am applying for the {job.get('role')} role at {job.get('company')}. "
                   f"My recent work lines up with what the team needs" + (f", especially {', '.join(skills)}." if skills else "."))
        middle = " ".join(f"{e[0].upper()}{e[1:]}." for e in evidence) or "My resume describes my recent engineering work."
        middle = "In my current and past roles: " + middle[0].lower() + middle[1:]
        closing = f"I would welcome the chance to discuss how I can contribute to {job.get('company')}."
        return {"letter": "\n\n".join([opening, middle, closing])}

    def _rewrite(self, data):
        return self._letter(data)

    def _tracker(self, data):
        text = data.get("description", "")
        location = re.search(r"(?im)^\s*(?:location|based in)\s*[:\-]\s*(.+)$", text)
        return {"location": location.group(1).strip() if location else "", "salary_range": salary_from_text(text)}

    def _judge(self, data):
        return {"groundedness": 5, "specificity": 3, "tone": 4, "reasoning": "Offline model: not a real judgement."}


class ScriptedModel(OfflineModel):
    """OfflineModel with overrides per task, used to simulate a misbehaving LLM in tests and evals."""

    def __init__(self, **overrides):
        super().__init__()
        self.overrides = overrides

    def run(self, task, system, prompt, data=None, **kwargs):
        override = self.overrides.get(task)
        if override is None:
            return super().run(task, system, prompt, data, **kwargs)
        self.calls += 1
        self.prompts.append(system + "\n" + prompt)
        return override(data or {}) if callable(override) else override
