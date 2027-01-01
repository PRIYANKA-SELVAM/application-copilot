import unittest

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from copilot.graph import build_applied_graph, build_draft_graph
from copilot.offline import ScriptedModel
from copilot.output import read_records
from copilot.tracker import read_rows
from tests.helpers import Sandbox, make_job

FABRICATED = {"letter": "I build Azure OpenAI features with staged rollouts.\n\n"
                        "I have also been learning LangChain and RAG, and I am eager to apply them at Contoso."}


def start(box, jobs, thread="t", checkpointer=None, mode="draft", max_drafts=5):
    graph = build_draft_graph(box.deps, checkpointer or InMemorySaver())
    config = {"configurable": {"thread_id": thread}}
    return graph, config, graph.invoke({"mode": mode, "jobs": jobs, "max_drafts": max_drafts}, config)


class ApprovalGateTests(unittest.TestCase):
    def setUp(self):
        self.box = Sandbox()

    def tearDown(self):
        self.box.cleanup()

    def test_nothing_is_written_until_approved(self):
        graph, config, result = start(self.box, [make_job()])
        self.assertIn("__interrupt__", result)
        self.assertEqual(self.box.files(), [])
        self.assertEqual(self.box.memory.all(), [])
        draft_id = result["drafts"][0]["id"]
        result = graph.invoke(Command(resume={"approved": [draft_id]}), config)
        self.assertEqual(len(result["saved"]), 1)
        folder = "2027-01-02 Contoso - AI Engineer (4410321)"
        for name in ("Cover Letter.pdf", "Cover Letter.docx", "job_description.md", "fit_analysis.md", "application.json"):
            self.assertIn(f"{folder}/{name}", self.box.files())
        self.assertIn("index.md", self.box.files())
        self.assertEqual(self.box.memory.all()[0]["status"], "Drafted")

    def test_declined_and_skipped_drafts_write_no_files(self):
        jobs = [make_job(), make_job(company="Fabrikam", job_id="77")]
        graph, config, result = start(self.box, jobs)
        ids = {d["job"]["company"]: d["id"] for d in result["drafts"]}
        result = graph.invoke(Command(resume={"declined": [ids["Contoso"]]}), config)
        self.assertEqual(result["saved"], [])
        self.assertEqual(self.box.files(), [])
        self.assertEqual([r["status"] for r in self.box.memory.all()], ["Declined"])

    def test_forged_ids_in_the_answer_are_ignored(self):
        graph, config, _ = start(self.box, [make_job()])
        result = graph.invoke(Command(resume={"approved": ["not-a-draft"]}), config)
        self.assertEqual(result["saved"], [])
        self.assertEqual(self.box.files(), [])

    def test_pending_review_survives_a_restart(self):
        _, _, result = start(self.box, [make_job()], thread="restart", checkpointer=self.box.checkpointer())
        draft_id = result["drafts"][0]["id"]
        # A new process: new graph object, new checkpointer connection, same thread id.
        graph = build_draft_graph(self.box.deps, self.box.checkpointer())
        config = {"configurable": {"thread_id": "restart"}}
        self.assertEqual(graph.get_state(config).next, ("review",))
        result = graph.invoke(Command(resume={"approved": [draft_id]}), config)
        self.assertEqual(len(result["saved"]), 1)


class HonestyLoopTests(unittest.TestCase):
    def test_fabricated_learning_claim_is_rewritten_or_removed(self):
        box = Sandbox(ScriptedModel(letter=FABRICATED, rewrite=FABRICATED))
        _, _, result = start(box, [make_job()])
        draft = result["drafts"][0]
        self.assertEqual(draft["attempts"], 3)  # first draft + 2 rewrites, then redaction
        self.assertNotIn("LangChain", draft["letter"])
        self.assertNotIn("RAG", draft["letter"])
        self.assertTrue(draft["check"]["ok"])
        self.assertTrue(draft["removed_sentences"])
        box.cleanup()

    def test_rewrite_gets_the_reviewer_feedback(self):
        box = Sandbox(ScriptedModel(letter=FABRICATED))
        _, _, result = start(box, [make_job()])
        draft = result["drafts"][0]
        self.assertEqual(draft["attempts"], 2)
        self.assertTrue(draft["check"]["ok"])
        self.assertIn("REJECTED by the honesty reviewer", box.model.prompts[-1])
        self.assertIn("LangChain", box.model.prompts[-1])
        box.cleanup()


class FitTests(unittest.TestCase):
    def test_gaps_the_model_omits_are_added_and_fake_evidence_dropped(self):
        fit = {"score": 95, "summary": "Great.", "gaps": [],
               "strengths": [{"point": "RAG pipelines", "evidence": "Built RAG pipelines with LangChain"},
                             {"point": "Azure OpenAI", "evidence": "Built Azure OpenAI features for an analytics product"}]}
        box = Sandbox(ScriptedModel(fit=fit))
        _, _, result = start(box, [make_job()])
        fit = result["drafts"][0]["fit"]
        self.assertEqual([s["point"] for s in fit["strengths"]], ["Azure OpenAI"])
        self.assertEqual({g["point"] for g in fit["gaps"]}, {"LangChain", "RAG"})
        self.assertLess(fit["score"], 95)
        box.cleanup()


class MemoryTests(unittest.TestCase):
    def test_a_role_is_not_drafted_twice(self):
        box = Sandbox()
        graph, config, result = start(box, [make_job()], thread="one")
        graph.invoke(Command(resume={"approved": [result["drafts"][0]["id"]]}), config)
        _, _, again = start(box, [make_job(key="other-source:1", url="https://elsewhere.example/apply")], thread="two")
        self.assertEqual(again.get("drafts") or [], [])
        self.assertIn("already handled", again["skipped"][0]["reason"])
        box.cleanup()

    def test_roles_in_the_tracker_are_skipped(self):
        box = Sandbox(tracker_name="tracker.csv")
        box.settings.tracker.write_text("Date Applied,Company,Role,Job ID,Location,Salary Range\n"
                                        "2026-12-01,Contoso,AI Engineer,4410321,Redmond,\n")
        _, _, result = start(box, [make_job()])
        self.assertEqual(result.get("drafts") or [], [])
        box.cleanup()

    def test_parallel_team_drafts_each_role(self):
        box = Sandbox()
        jobs = [make_job(company=c, job_id=str(i)) for i, c in enumerate(["A Co", "B Co", "C Co"])]
        _, _, result = start(box, jobs)
        self.assertEqual(sorted(d["job"]["company"] for d in result["drafts"]), ["A Co", "B Co", "C Co"])
        box.cleanup()


class AppliedTests(unittest.TestCase):
    def test_tracker_is_only_changed_after_confirmation(self):
        box = Sandbox(tracker_name="tracker.csv")
        graph, config, result = start(box, [make_job()])
        graph.invoke(Command(resume={"approved": [result["drafts"][0]["id"]]}), config)
        record = read_records(box.policy)[0]
        applied = build_applied_graph(box.deps, InMemorySaver())
        for thread, answer, expected in (("no", False, 0), ("yes", True, 1)):
            cfg = {"configurable": {"thread_id": thread}}
            pending = applied.invoke({"record": record}, cfg)
            self.assertEqual(pending["__interrupt__"][0].value["row"]["Salary Range"], "$140,000 - $190,000")
            applied.invoke(Command(resume=answer), cfg)
            self.assertEqual(len(read_rows(box.settings.tracker, box.policy)), expected)
        self.assertEqual(read_records(box.policy)[0]["status"], "Applied")
        self.assertEqual(box.memory.all()[0]["status"], "Applied")
        box.cleanup()


if __name__ == "__main__":
    unittest.main()
