import datetime as dt
import io
import os
import re
import unittest
from pathlib import Path

from copilot import sources, tracker
from copilot.config import load_search_config
from copilot.fsguard import PathNotAllowed
from copilot.output import folder_name, unique_folder
from tests.helpers import Sandbox

CONFIG = load_search_config()
NOW = dt.datetime(2027, 1, 2, tzinfo=dt.timezone.utc)


class FileAllowlistTests(unittest.TestCase):
    def setUp(self):
        self.box = Sandbox()
        self.policy = self.box.policy

    def tearDown(self):
        self.box.cleanup()

    def test_reads_outside_the_allowlist_are_refused(self):
        for path in (Path.home() / ".ssh" / "id_rsa", Path.home() / "Downloads" / "anything.pdf", "/etc/passwd"):
            with self.assertRaises(PathNotAllowed):
                self.policy.check_read(path)

    def test_existing_files_are_never_overwritten(self):
        self.policy.make_output_root()
        target = self.box.settings.output / "note.md"
        self.policy.write_new_text(target, "first")
        with self.assertRaises(PathNotAllowed):
            self.policy.write_new_text(target, "second")
        self.assertEqual(target.read_text(), "first")

    def test_paths_cannot_escape_the_output_folder(self):
        self.policy.make_output_root()
        with self.assertRaises(PathNotAllowed):
            self.policy.write_new_text(self.box.settings.output / ".." / "escape.md", "x")
        os.symlink(self.box.root, self.box.settings.output / "link")
        with self.assertRaises(PathNotAllowed):
            self.policy.write_new_text(self.box.settings.output / "link" / "escape.md", "x")

    def test_user_files_in_the_output_folder_are_not_rewritten(self):
        self.policy.make_output_root()
        (self.box.settings.output / "index.md").write_text("my own notes")
        with self.assertRaises(PathNotAllowed):
            self.policy.write_own_text(self.box.settings.output / "index.md", "generated-by: application-copilot")

    def test_only_the_configured_tracker_can_be_written(self):
        with self.assertRaises(PathNotAllowed):
            self.policy.check_tracker_write(self.box.root / "other.xlsx")

    def test_folder_names_are_safe_and_unique(self):
        name = folder_name({"company": "Acme/AI", "role": 'ML: "Engineer"?', "job_id": "12"}, dt.date(2027, 1, 2))
        self.assertEqual(name, "2027-01-02 Acme-AI - ML Engineer (12)")
        self.policy.make_output_root()
        (self.box.settings.output / name).mkdir()
        self.assertEqual(unique_folder(self.policy, name).name, name + " (2)")


class TrackerTests(unittest.TestCase):
    def make_workbook(self, path):
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill
        from openpyxl.worksheet.table import Table
        wb = Workbook()
        ws = wb.active
        ws.title = "Applications"
        ws.append(tracker.TRACKER_COLUMNS)
        ws.append([dt.datetime(2026, 12, 1), "Northwind", "ML Engineer", "N-1", "Seattle, WA", "$150k - $180k"])
        ws.append([dt.datetime(2026, 12, 5), "Tailspin", "AI Engineer", "T-9", "Remote", ""])
        for cell in ws[3]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill("solid", fgColor="FFEEAA")
        ws.add_table(Table(displayName="Apps", ref="A1:F3"))
        notes = wb.create_sheet("Notes")
        notes["A1"] = "keep me"
        wb.save(path)

    def test_append_keeps_rows_format_table_and_other_sheets(self):
        from openpyxl import load_workbook
        box = Sandbox()
        self.make_workbook(box.settings.tracker)
        row = tracker.make_row({"company": "Contoso", "role": "AI Engineer", "job_id": "4410321",
                                "location": "Redmond, WA", "salary": "$140,000 - $190,000"}, dt.date(2027, 1, 2))
        result = tracker.append_row(box.settings.tracker, row, box.policy)
        self.assertEqual(result["row_number"], 4)
        self.assertTrue(Path(result["backup"]).exists())
        wb = load_workbook(box.settings.tracker)
        ws = wb["Applications"]
        self.assertEqual([c.value for c in ws[2]][1:], ["Northwind", "ML Engineer", "N-1", "Seattle, WA", "$150k - $180k"])
        self.assertEqual(ws["B4"].value, "Contoso")
        self.assertEqual(ws["A4"].value, dt.datetime(2027, 1, 2))
        self.assertTrue(ws["B4"].font.bold)
        self.assertEqual(ws.tables["Apps"].ref, "A1:F4")
        self.assertEqual(wb["Notes"]["A1"].value, "keep me")
        with self.assertRaises(tracker.TrackerError):
            tracker.append_row(box.settings.tracker, row, box.policy)
        box.cleanup()


GREENHOUSE_ROW = {"id": 11, "title": "AI Engineer", "absolute_url": "https://boards.greenhouse.io/x/jobs/11",
                  "location": {"name": "Seattle, WA"}, "updated_at": "2026-12-30T10:00:00Z",
                  "content": "&lt;p&gt;Build LLM apps. $150,000 - $200,000. We are unable to sponsor visas.&lt;/p&gt;"}


class SearchTests(unittest.TestCase):
    def test_greenhouse_posting_is_normalized(self):
        job = sources.normalize_posting(GREENHOUSE_ROW, "greenhouse", "x", "X Corp")
        self.assertEqual((job["company"], job["role"], job["job_id"]), ("X Corp", "AI Engineer", "11"))
        self.assertEqual(job["salary"], "$150,000 - $200,000")
        self.assertEqual(job["sponsorship"], "No sponsorship")
        self.assertNotIn("<p>", job["description"])

    def test_titles_filter_out_senior_forward_deployed_and_solutions_roles(self):
        for title in ("Senior AI Engineer", "Forward Deployed Engineer, AI", "AI Solutions Engineer", "Staff ML Engineer"):
            self.assertFalse(sources.title_allowed(title, CONFIG)[0], title)
        for title in ("AI Engineer", "Machine Learning Engineer", "Software Engineer, Generative AI"):
            self.assertTrue(sources.title_allowed(title, CONFIG)[0], title)

    def test_screen_orders_by_location_and_drops_known_and_non_us_roles(self):
        def job(i, location, title="AI Engineer", remote=False):
            return {"key": f"k{i}", "company": f"C{i}", "role": title, "job_id": str(i), "url": f"https://x.example/{i}",
                    "locations": [location], "location": location, "remote": remote,
                    "posted": "2026-12-30T00:00:00+00:00", "description": ""}
        jobs = [job(1, "New York, NY"), job(2, "Redmond, WA"), job(3, "Remote - US", remote=True), job(4, "London, UK"),
                job(5, "Seattle, WA"), job(6, "Bellevue, WA", title="Forward Deployed AI Engineer")]
        known = sources.dedupe_keys(jobs[4])
        kept, skipped = sources.screen(jobs, CONFIG, known, now=NOW)
        self.assertEqual([j["company"] for j in kept], ["C2", "C3", "C1"])
        reasons = {s["company"]: s["reason"] for s in skipped}
        self.assertIn("already", reasons["C5"])
        self.assertIn("excluded", reasons["C6"])
        self.assertIn("not in the Seattle", reasons["C4"])

    def test_the_fetcher_is_read_only_and_allowlisted(self):
        with self.assertRaises(sources.SearchError):
            sources.http_get_json("https://jobs.example.com/apply")
        with self.assertRaises(sources.SearchError):
            sources.http_get_json("http://boards-api.greenhouse.io/v1/boards/x/jobs")
        code = "\n".join(p.read_text() for p in Path("copilot").glob("*.py"))
        self.assertIsNone(re.search(r"method\s*=\s*[\"'](?:POST|PUT|PATCH|DELETE)", code))
        self.assertIsNone(re.search(r"\b(?:selenium|playwright|mechanize|webbrowser)\b", code))


if __name__ == "__main__":
    unittest.main()
