import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from bridge.runner import run
from evaluation import dashboard, metrics
from evaluation.analytics import effective
from experiments.demo import decide
from models import vlm_agent
from solvers.search import shortest_path
from solvers.sliding import SlidingPuzzle
from tests.fake_game import FakeGame


class DashboardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_review_and_export(self):
        with patch.dict("os.environ", TRICKY_EVIDENCE="1", TRICKY_DASHBOARD_OPEN="0"):
            with metrics.measure("live",self.root,version="0.1.4",mock=True,apply=True) as s:
                run(FakeGame(),lambda:None,[("demo",decide)],2,1,"probe",io.StringIO(),delay=0,simulated=True)
        self.assertTrue((s.folder/"heatmap.png").exists())
        self.assertEqual(len(list((s.folder/"screenshots").glob("*.jpg"))),6)
        self.assertTrue((self.root/"dashboard.html").is_file())
        review = self.root/"sample.json"
        review.write_text(json.dumps(dict(id=s.folder.name,start=0,end=5,
            actions={"1":dict(puzzle="test",result="success",note="</script><script>bad()"),
                     "2":dict(puzzle="test",result="wrong_object")},
            puzzles={"1":dict(solved=True,optimal=1,attempts=2)})))
        dashboard.rebuild(self.root,review=review)
        row=dashboard.read_csv(self.root/"puzzle_comparison.csv")[0]
        self.assertEqual(float(row["optimality_pct"]),50)
        self.assertEqual(float(row["success_pct"]),50)
        self.assertEqual(row["wrong_object"],"1")
        self.assertNotIn("<script>bad()", (s.folder/"dashboard.html").read_text(encoding="utf8"))
        with zipfile.ZipFile(self.root/"all_sessions.xlsx") as book:
            self.assertIsNone(book.testzip())

    def test_search(self):
        with metrics.measure("solve",persist=False) as s:
            shortest_path(0,lambda x:[("next",x+1),("self",x)],lambda x:x==3)
            solver=SlidingPuzzle(2,2)
            for fn in (solver.solve_astar,solver.solve_idastar):
                self.assertEqual(len(fn([[1,2],[0,3]])),1)
        bfs=s.tables["BFS"][0]
        self.assertEqual((bfs["generated"],bfs["expanded"],bfs["pruned"]),(7,3,3))
        self.assertEqual(effective(7,2),2)
        self.assertEqual([r["solution_depth"] for r in s.tables["Sliding"]],[1,1])

    def test_failures_without_network(self):
        for exc in (HTTPError("test",429,"rate",{},None), TimeoutError()):
            with metrics.measure("live",persist=False) as s:
                with patch("urllib.request.urlopen",side_effect=exc),self.assertRaises(type(exc)):
                    vlm_agent._gemini_request("dummy","test",None,["sample"],"sample")
                event=s.tables["Gemini"][0]
                self.assertFalse(event["response_received"])
                self.assertNotIn("dummy",str(event))
                self.assertTrue(event["http_status"]==429 or event["error"]=="timeout")

    def test_legacy(self):
        path=self.root/"old.jsonl"
        a=dict(id="a",timestamp=0,size=[200,100])
        b=dict(id="b",timestamp=3,size=[200,100],
               previous=dict(action=dict(id="a",op="tap",xy=[3,4]),change=.5))
        path.write_text("\n".join(json.dumps(dict(observation=x)) for x in (a,b)))
        dashboard.rebuild(self.root,legacy=path)
        dashboard.rebuild(self.root,legacy=path)
        rows=dashboard.read_csv(self.root/"episode_comparison.csv")
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["applied"],"1")
        self.assertEqual(rows[0]["success_pct"],"")

    def test_error_only_archive(self):
        path=self.root/"failed.jsonl"
        path.write_text(json.dumps(dict(error="No two consistent captures")))
        dashboard.rebuild(self.root,legacy=path)
        row=dashboard.read_csv(self.root/"episode_comparison.csv")[0]
        self.assertEqual(row["errors"],"1")
        self.assertEqual(row["elapsed_s"],"")
        self.assertEqual(row["api_wait_s"],"")

    def test_invalid_review(self):
        for row in (dict(start=-1), dict(completion_s=12),dict(interventions=1.2),
                    dict(puzzles={"1":dict(solved="yes")})):
            with self.assertRaises(ValueError):
                dashboard.validate(row,10)
