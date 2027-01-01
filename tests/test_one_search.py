"""Regression tests for the native search boundary, without network or Codex access."""

import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from dramatist.simulation.browsing import SEARCH_URL, Search, SearchUnavailable
from experiments.one.run import main, start
from experiments.one.search import native_results, results_page, search
from tests.test_one import SEARCH, A, B, act, simulator


def hit(url, title="A title", snippet="Native snippet"):
    return {"type": "text_result", "url": url, "title": title, "snippet": snippet}


def log(query, results, count=1):
    tool = {
        "type": "web_search",
        "query": query,
        "action": {"type": "search", "query": query},
        "results": results,
    }
    events = [{"type": "item.completed", "item": tool}] * count + [
        {"type": "item.completed", "item": {"type": "agent_message", "text": "fabricated result"}},
        {"type": "turn.completed"},
    ]
    return b"\n".join(json.dumps(e).encode() for e in events)


class TestNativeSearch(unittest.TestCase):
    def test_live_search_only_sees_query_and_archives_raw_list(self):
        hits = [hit(B), hit(A)]
        decision = {"thought": "secret thought", "action": SEARCH}
        query = SEARCH["query"]
        self.assertEqual(start().settings.search_url, SEARCH_URL)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("sys.argv", ["run", "--output", directory, "--web"]),
            patch("sys.stdin", io.StringIO(json.dumps(decision) + "\n")),
            patch("sys.stdout", io.StringIO()),
            patch(
                "dramatist.simulation.exploration.Subconscious",
                return_value=simulator().subconscious,
            ),
            patch("experiments.one.run.BrowserGym", side_effect=AssertionError),
            patch(
                "subprocess.run", return_value=Mock(returncode=0, stdout=log(query, hits))
            ) as worker,
        ):
            main()
            args = worker.call_args.args[0]
            self.assertIn("--json", args)
            self.assertIn('web_search="live"', args)
            self.assertIn("shell_tool", args)
            prompt = worker.call_args.kwargs["input"].decode()
            self.assertNotIn("secret thought", prompt)
            self.assertEqual(json.loads(prompt.splitlines()[-1]), query)
            raw = json.loads((Path(directory) / "searches/001.json").read_text())
            self.assertEqual(raw["results"], hits)
            event = json.loads((Path(directory) / "trace.json").read_text())["events"][0]
            self.assertEqual([x["url"] for x in event["result"]["links"]], [B, A])
            self.assertEqual(
                event["result"]["text"], "1. A title\nNative snippet\n\n2. A title\nNative snippet"
            )

    def test_no_synthetic_fallback(self):
        for data in (
            log("rewritten", []),
            log("q", []).replace(b'"results": []', b'"results": [], "status": "failed"'),
            log("q", []).replace(b'"type": "search"', b'"type": "open_page"'),
            log("q", []).replace(b'"type": "search"', b'"type": "search", "queries": ["q","new"]'),
            log("q", [], 0),
            log("q", [], 2),
            log("q", None),
            b"bad log",
            b"",
        ):
            with self.subTest(data=data), self.assertRaises(SearchUnavailable):
                native_results(data, "q")
        self.assertEqual(native_results(log("q", []), "q"), [])

    def test_back_restores_search_and_revisit_refreshes_it(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "searches"
            first = {"thought": "Look.", "action": SEARCH}
            url = start().resolve(Search(**SEARCH))
            decisions = [
                first,
                {"thought": "Read.", "action": {"op": "open", "link": 1}},
                {"thought": "Return.", "action": {"op": "back"}},
                {"thought": "Again.", "action": {"op": "revisit", "url": url}},
            ]
            with (
                patch("sys.argv", ["run", "--output", directory, "--web"]),
                patch("sys.stdin", io.StringIO("\n".join(map(json.dumps, decisions)))),
                patch("sys.stdout", io.StringIO()),
                patch(
                    "dramatist.simulation.exploration.Subconscious",
                    return_value=simulator().subconscious,
                ),
                patch("experiments.one.run.BrowserGym") as browser,
                patch(
                    "subprocess.run",
                    side_effect=[
                        Mock(returncode=0, stdout=log(SEARCH["query"], [hit(u)])) for u in [A, B]
                    ],
                ) as worker,
            ):
                browser.return_value.visit.return_value = results_page(A, [hit(B)])
                main()
            browser.return_value.visit.assert_called_once_with(A)
            self.assertEqual(worker.call_count, 2)
            self.assertEqual(sorted(p.name for p in path.iterdir()), ["001.json", "004.json"])
            events = json.loads((Path(directory) / "trace.json").read_text())["events"]
            self.assertEqual(events[0]["result"], events[2]["result"])
            self.assertEqual(events[3]["result"]["links"][0]["url"], B)

    def test_order_filters_and_limits(self):
        hits = [hit(B), hit(B), hit("file:///tmp"), hit(SEARCH_URL + "?q=spoof"), hit(A)]
        page = results_page(SEARCH_URL, hits)
        self.assertEqual([link.url for link in page.links], [B, A])
        huge = results_page(SEARCH_URL, [hit(B, snippet="a" * 5000), hit(A)])
        self.assertEqual(len(huge.text), 4000)
        self.assertEqual(len(huge.links), 1)
        self.assertFalse(results_page(SEARCH_URL, []).links)
        with self.assertRaises(SearchUnavailable):
            results_page(SEARCH_URL, [hit("http://bad.example/")])

    def test_timeout_stops_before_committing_or_recalling(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("subprocess.run", side_effect=subprocess.TimeoutExpired("codex", 180)),
        ):
            path = Path(directory) / "results.json"
            session = simulator(visit=lambda url: search(url, path))
            before = session.trace
            with self.assertRaises(SearchUnavailable):
                act(session, SEARCH)
            self.assertIs(session.trace, before)
            self.assertFalse(path.exists())
