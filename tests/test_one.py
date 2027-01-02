"""Offline tests of the decision boundary, memory dynamics and replay."""

import io
import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from dramatist.simulation.browsing import (
    BrowserGym,
    Failure,
    Link,
    Page,
    SearchUnavailable,
    check_url,
    fetch,
    public_address,
    read_page,
    render_page,
)
from dramatist.simulation.episodic import Experience, Graph, Mood, Subconscious, spread
from dramatist.simulation.exploration import Decision, Exploration, Trace
from experiments.one.run import instructions, main, start

A = "https://a.example.org/"
B = "https://b.example.org/"
C = "https://c.example.org/"
PAGES = [
    Page(url=A, text="It can fly.", links=[Link(label="more", url=B)]),
    Page(url=B, text="It cannot fly.", links=[Link(label="more", url=C)]),
]
SEARCH = {"op": "search", "query": "red & blue? #1"}
VISIT = {"op": "visit", "id": 1}
RETURN = {"op": "visit", "id": 2}


def simulator(*, visit=None, trace=None, embed=None):
    trace = trace or start()
    mind = Subconscious(
        trace.settings,
        embed=embed or (lambda _: [1, 0]),
        sentiment=lambda text: -0.7 if "sad" in text else 0.5,
    )
    return Exploration(trace, subconscious=mind, visit=visit)


def act(session, action, thought="What could it be?"):
    return session.step(Decision(thought=thought, action=action))


class TestExploration(unittest.TestCase):
    def test_runner_saves_only_accepted_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            args = ["run", "--stdin", "--output", directory]
            lines = '{"thought":"I wonder."}\n{"thought":"Again.","action":{"op":"back"}}\n'
            with (
                patch("sys.argv", args),
                patch("sys.stdin", io.StringIO(lines)),
                patch("sys.stdout", new_callable=io.StringIO) as output,
                patch("sys.stderr", new_callable=io.StringIO),
                patch(
                    "dramatist.simulation.exploration.Subconscious",
                    return_value=simulator().subconscious,
                ),
                self.assertRaises(SystemExit) as caught,
            ):
                main()
            self.assertEqual(caught.exception.code, 2)
            saved = Trace.model_validate_json(path.read_text())
            self.assertEqual(len(saved.events), 1)
            self.assertEqual(saved.visible(), json.loads(output.getvalue().splitlines()[-1]))
            with (
                patch("sys.argv", [*args, "--resume"]),
                patch("sys.stdin", io.StringIO()),
                patch("sys.stdout", new_callable=io.StringIO) as resumed,
            ):
                main()
            self.assertEqual(json.loads(resumed.getvalue()), saved.visible())

    def test_empty_start_then_idle(self):
        visit = Mock()
        session = simulator(visit=visit)
        self.assertEqual(
            session.trace.visible(),
            {"recent": [], "recalled": [], "mood": {"valence": 0.3, "arousal": 0.2}},
        )
        self.assertNotRegex(instructions(), r"\bOne\b")
        for i in range(3):
            event = session.step(Decision(thought="I wonder."))
            self.assertFalse(event.result)
            self.assertEqual(len(event.changes), 1)
            self.assertTrue(event.recalled)
            self.assertEqual(event.changes[0].created, i == 0)
        self.assertEqual(len(session.trace.events), 3)
        self.assertEqual(session.trace.graph.nodes[0].origin, "thought")
        self.assertNotEqual(event.mood, session.trace.settings.rest)
        state = session.trace.visible()
        self.assertEqual(state["recent"], [{"thought": "I wonder."}] * 3)
        self.assertEqual(set(state["recalled"][0]), {"text", "origin", "sources"})
        self.assertEqual(set(state), {"recent", "recalled", "mood"})
        visit.assert_not_called()

    def test_reject_malformed_decisions(self):
        for line in [
            "{}",
            '{"thought":" "}',
            '{"thought":"x","action":null}',
            '{"action":{"op":"back"},"thought":"x"}',
            '{"thought":"x","action":{"op":"think"}}',
            '{"thought":"x","action":{"op":"back","url":"x"}}',
            '{"thought":"x","action":{"op":"back"},"action":{"op":"back"}}',
            '{"thought":"x","action":{"op":"back"}}',
            '{"thought":"x","action":{"op":"open","link":1}}',
            '{"thought":"x","action":{"op":"revisit","url":"https://a.example.org/"}}',
            '{"thought":"x","action":{"op":"visit","id":true}}',
            '{"thought":"x","action":{"op":"visit","id":0}}',
            '{"thought":"x","action":{"op":"visit","id":"1"}}',
            '{"thought":"x","action":{"op":"visit","id":1,"url":"x"}}',
            '{"thought":"x","action":{"op":"search","query":" "}}',
            '{"thought":"x","action":{"op":"search","query":42}}',
            '{"thought":"x","action":[{"op":"back"}]}',
            '{"thought":"x","origin":"observation"}',
            '{"thought":"x","recall":1}',
            '{"action":{"op":"back"}}',
        ]:
            with self.subTest(line=line), self.assertRaises(ValueError):
                Decision.parse(line)

    def test_available_actions_and_errors(self):
        visit = Mock(side_effect=[*PAGES, Failure(url=C, error="HTTP 404")])
        session = simulator(visit=visit)
        original = session.trace
        for action in [VISIT, RETURN]:
            with self.assertRaises(ValueError):
                act(session, action)
        self.assertIs(session.trace, original)
        visit.assert_not_called()
        act(session, SEARCH)
        query = urlsplit(visit.call_args.args[0]).query
        self.assertEqual(parse_qs(query), {"q": [SEARCH["query"]]})
        with self.assertRaises(ValueError):
            act(session, RETURN)
        session.step(Decision(thought="It has a secret."))
        self.assertEqual(len(session.trace.events[-1].changes), 1)
        self.assertEqual(session.trace.current, PAGES[0])
        act(session, VISIT)
        visit.assert_called_with(B)
        state = session.trace.visible()
        self.assertNotIn("can_back", state)
        self.assertNotIn("links", state["page"])
        self.assertEqual(
            state["destinations"],
            [
                {"id": 1, "label": "more", "url": C},
                {"id": 2, "url": A},
            ],
        )
        self.assertEqual(state["recent"][-1]["action"], {"op": "visit"})
        restored = simulator(
            visit=visit, trace=Trace.model_validate_json(session.trace.model_dump_json())
        )
        act(restored, RETURN)
        self.assertEqual(restored.trace.current, PAGES[0])
        self.assertEqual(visit.call_count, 2)
        # The same URL is both a link and a recent destination. It has just one ID.
        self.assertEqual(
            restored.trace.visible()["destinations"], [{"id": 1, "label": "more", "url": B}]
        )
        with self.assertRaisesRegex(ValueError, "unavailable"):
            act(restored, RETURN)
        self.assertEqual(act(restored, VISIT).result, PAGES[1])
        self.assertEqual(visit.call_count, 2)
        event = act(restored, VISIT)
        visit.assert_called_with(C)
        self.assertEqual(event.result.error, "HTTP 404")
        self.assertEqual(restored.trace.current, PAGES[1])
        self.assertEqual(restored.trace.visible()["recent"][-1]["error"], "HTTP 404")
        self.assertEqual(len(event.changes), 2)

    def test_visit_retries_failure_and_ids_follow_the_current_view(self):
        visit = Mock(side_effect=[PAGES[0], Failure(url=B, error="Unavailable"), PAGES[1]])
        session = simulator(visit=visit)
        act(session, SEARCH)
        act(session, VISIT)
        self.assertEqual(
            session.trace.visible()["destinations"],
            [{"id": 1, "label": "more", "url": B, "failure_count": 1, "last_error": "Unavailable"}],
        )
        self.assertEqual(act(session, VISIT).result, PAGES[1])
        self.assertEqual(visit.call_count, 3)
        self.assertEqual(session.trace.visible()["destinations"][0]["url"], C)
        self.assertEqual(session.trace.failures, {})

    def test_failed_link_survives_recent_window_and_restart_without_granting_access(self):
        visit = Mock(
            side_effect=[
                PAGES[0],
                Failure(url=B, error="HTTP 403"),
                Failure(url=B, error="Network error"),
                Page(url=C, text="Elsewhere"),
                PAGES[0],
            ]
        )
        session = simulator(visit=visit)
        act(session, SEARCH)
        act(session, VISIT)
        for i in range(4):
            session.step(Decision(thought=f"Another thought {i}"))
        archive = Trace.model_validate_json(session.trace.model_dump_json())
        session = simulator(visit=visit, trace=archive)
        self.assertNotIn(B, json.dumps(session.trace.visible()["recent"]))
        self.assertEqual(session.trace.destinations()[0]["last_error"], "HTTP 403")
        act(session, VISIT)
        self.assertEqual(session.trace.failures, {B: (2, "Network error")})
        self.assertEqual(archive.failures, {B: (1, "HTTP 403")})
        act(session, SEARCH)
        # B now appears through recent experience, without a link on C.
        self.assertEqual(
            session.trace.destinations()[0],
            {
                "id": 1,
                "url": B,
                "failure_count": 2,
                "last_error": "Network error",
            },
        )
        for i in range(4):
            session.step(Decision(thought=f"Thinking elsewhere {i}"))
        hidden = session.trace.model_copy(
            update={"graph": session.trace.graph.model_copy(update={"recalled": ()})}
        )
        self.assertNotIn(B, json.dumps(hidden.visible()))
        self.assertNotIn("destinations", hidden.visible())
        with self.assertRaisesRegex(ValueError, "unavailable"):
            hidden.resolve(Decision(thought="Try again", action=VISIT).action)
        act(session, SEARCH)
        self.assertEqual(session.trace.destinations()[0]["failure_count"], 2)
        self.assertEqual(session.trace.destinations()[0]["last_error"], "Network error")

    def test_hidden_archive_does_not_grant_revisit(self):
        visit = Mock(side_effect=PAGES)
        session = simulator(visit=visit)
        act(session, SEARCH)
        act(session, VISIT)
        for _ in range(5):
            session.step(Decision(thought="I wonder."))
        self.assertNotIn(A, json.dumps(session.trace.visible()["recent"]))
        self.assertIn(A, json.dumps(session.trace.visible()["recalled"]))
        with self.assertRaisesRegex(ValueError, "disabled"):
            simulator(trace=session.trace).step(Decision(thought="Again.", action=RETURN))
        self.assertEqual(session.trace.visible()["destinations"][1], {"id": 2, "url": A})
        self.assertEqual(act(simulator(trace=session.trace, visit=visit), RETURN).result, PAGES[0])
        hidden = session.trace.graph.model_copy(update={"recalled": ()})
        session.trace = session.trace.model_copy(update={"graph": hidden})
        self.assertNotIn(A, json.dumps(session.trace.visible()))
        with self.assertRaisesRegex(ValueError, "unavailable"):
            act(session, RETURN)
        self.assertEqual(visit.call_count, 2)

    def test_restart_reproduces_uninterrupted_sampling(self):
        trace = start(123)
        session = simulator(trace=trace, embed=lambda s: [1, float(s), 0.5])
        for i in range(8):
            session.step(Decision(thought=str(i)))
        restored = simulator(
            trace=Trace.model_validate_json(session.trace.model_dump_json()),
            embed=session.subconscious.embed,
        )
        self.assertEqual(restored.trace.visible(), session.trace.visible())
        for text in ["8", "9", "10"]:
            decision = Decision(thought=text, origin="inference")
            self.assertEqual(restored.step(decision), session.step(decision))
        self.assertEqual(restored.trace, session.trace)
        self.assertEqual(trace.graph.nodes, ())


class TestSubconscious(unittest.TestCase):
    def test_repeats_sources_origin_conflict_and_fixed_mood(self):
        session = simulator()
        mind = session.subconscious
        graph = session.trace.graph

        def add(text, url=None, origin="observation"):
            nonlocal graph
            item = Experience(text=text, origin=origin, url=url)
            graph, (change,) = mind.advance(graph, [item], step=len(graph.nodes) + 1, seed=7)
            return change

        self.assertEqual(add("It can fly.", A).novelty, 1)
        first = graph.nodes[0]
        self.assertFalse(add("It can fly. I am sad.", B).created)
        self.assertFalse(add("It can fly.", B).created)
        self.assertEqual(graph.nodes[0].mood, first.mood)
        self.assertEqual(graph.nodes[0].sources, (A, B))
        self.assertEqual(graph.nodes[0].text, "It can fly.")
        self.assertTrue(add("It can fly.", origin="invention").created)
        self.assertTrue(add("It can fly.", origin="inference").created)
        changed = add("It cannot fly.", C)
        self.assertEqual(changed.conflicts, (0,))
        self.assertTrue(changed.created)
        self.assertIn(0, graph.recalled)
        self.assertEqual(graph.nodes[changed.index].sources, (C,))
        self.assertEqual(graph.nodes[changed.index].links[0], 1)
        self.assertEqual(add("It can't fly.", C).index, changed.index)
        for text in [
            "It has 4 wings.",
            "It has 5 wings.",
            "It has two wings.",
            "It has six wings.",
        ]:
            self.assertTrue(add(text, C).created)

    def test_links_decay_and_weighted_spread(self):
        vectors = {"a": [1, 0, 0], "b": [0, 1, 0], "c": [0.6, 0.8, 0], "d": [0, 0, 1]}
        session = simulator(embed=vectors.get)
        for key in vectors:
            session.step(Decision(thought=key))
        graph = session.trace.graph
        self.assertEqual(graph.nodes[2].links, {0: 0.6, 1: 0.8})
        self.assertEqual(graph.nodes[3].links, {})
        self.assertLessEqual(graph.activation[0], session.trace.settings.retention)
        import numpy as np

        result = spread(graph.nodes, np.array([0.0, 0.0, 1.0, 0.5]), 0.5)
        self.assertGreater(result[1], result[0])
        self.assertAlmostEqual(result[3], 0.5)
        self.assertAlmostEqual(sum(result), 1.5)
        self.assertEqual(len(set(graph.recalled)), 3)

    def test_drift_even_when_idle_and_on_activation(self):
        session = simulator()
        mind = session.subconscious
        graph = Graph(mood=Mood(valence=-1, arousal=1))
        graph, _ = mind.advance(graph, [], seed=7, step=1)
        self.assertFalse(graph.recalled)
        self.assertAlmostEqual(graph.mood.valence, -0.935)
        self.assertAlmostEqual(graph.mood.arousal, 0.96)
        event = session.step(Decision(thought="I am sad."))
        self.assertAlmostEqual(event.mood.valence, (0.75 * 0.3 - 0.25 * 0.7) * 0.95 + 0.05 * 0.3)

    def test_bad_embeddings_leave_trace_intact(self):
        for vector in ([0, 0], [float("nan")], [[1, 0]]):
            session = simulator(embed=Mock(return_value=vector))
            with self.assertRaises(ValueError):
                session.step(Decision(thought="I wonder."))
            self.assertFalse(session.trace.events)


class TestReadOnly(unittest.TestCase):
    @unittest.skipUnless(find_spec("urllib3"), "requires One extra")
    def test_challenge_stops_before_memory_or_history_change(self):
        with (
            patch("dramatist.simulation.browsing.public_address", return_value="8.8.8.8"),
            patch("urllib3.HTTPSConnectionPool") as pool,
        ):
            send = pool.return_value.__enter__.return_value.urlopen
            response = send.return_value.__enter__.return_value
            response.headers = {"Content-Type": "text/html"}
            response.read.return_value = b'<form id="challenge-form">Verification</form>'
            # Saved live traces can still contain the old search provider.
            trace = start()
            settings = trace.settings.model_copy(
                update={"search_url": "https://lite.duckduckgo.com/lite/"}
            )
            session = simulator(
                visit=BrowserGym.__new__(BrowserGym).visit,
                trace=trace.model_copy(update={"settings": settings}),
            )
            original = session.trace
            for status in (202, 200):
                response.status = status
                with self.assertRaisesRegex(SearchUnavailable, "human verification"):
                    act(session, SEARCH)
                self.assertIs(session.trace, original)
            response.status = 202
            response.read.return_value = b""
            with self.assertRaisesRegex(SearchUnavailable, "search unavailable"):
                act(session, SEARCH)
            self.assertEqual(send.call_count, 3)
            with self.assertRaisesRegex(ValueError, "HTTP 202"):
                fetch(A)

    def test_addresses(self):
        for url in [
            "file:///x",
            "javascript:alert(1)",
            "http://example.org",
            "https://localhost",
            "https://127.0.0.1/",
            "https://example.org:22",
            "https://a@b.com/",
            "https://a.com\\@b.com/",
            "https://a.com/\n",
        ]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                check_url(url)
        for address in ("127.0.0.1", "10.0.0.1", "169.254.169.254", "::1", "fc00::1", "224.0.0.1"):
            with (
                patch("socket.getaddrinfo", return_value=[(0, 0, 0, "", (address, 443))]),
                self.assertRaises(ValueError),
            ):
                public_address("example.org")

    @unittest.skipUnless(find_spec("urllib3"), "requires One extra")
    def test_redirect_to_private_address_is_not_fetched(self):
        with (
            patch("urllib3.HTTPSConnectionPool") as pool,
            patch(
                "socket.getaddrinfo",
                side_effect=[[(0, 0, 0, "", ("8.8.8.8", 443))], [(0, 0, 0, "", ("10.0.0.1", 443))]],
            ),
        ):
            send = pool.return_value.__enter__.return_value.urlopen
            response = send.return_value.__enter__.return_value
            response.status = 302
            response.headers = {"Location": B}
            with self.assertRaisesRegex(ValueError, "Non-public"):
                fetch(A)
            pool.assert_called_once()
            self.assertEqual(pool.call_args.args[0], "8.8.8.8")
            self.assertEqual(send.call_args.args[0], "GET")
            self.assertFalse(send.call_args.kwargs["redirect"])

    @unittest.skipUnless(find_spec("urllib3"), "requires One extra")
    def test_media_responses_rejected_before_reading_body(self):
        with (
            patch("dramatist.simulation.browsing.public_address", return_value="8.8.8.8"),
            patch("urllib3.HTTPSConnectionPool") as pool,
        ):
            send = pool.return_value.__enter__.return_value.urlopen
            response = send.return_value.__enter__.return_value
            response.status = 200
            for kind in ("image/png", "audio/mpeg", "video/mp4"):
                response.headers = {"Content-Type": kind}
                with (
                    self.subTest(kind=kind),
                    self.assertRaisesRegex(ValueError, "Unsupported content"),
                ):
                    fetch(A)
            response.read.assert_not_called()

    @unittest.skipUnless(find_spec("bs4"), "requires One extra")
    def test_reader_strips_active_content(self):
        from tests.test_one_sft import byte_codec

        page = read_page(
            A,
            b"""
        <script>evil()</script><iframe src="/nested"></iframe><form method="post">
        <input name="text"><button>Send</button></form><img src="/img">
        <a href="javascript:bad()">Bad</a><a href="/safe" onclick="bad()">Good</a>
        <p>&lt;script&gt;surprise&lt;/script&gt;</p>""",
            byte_codec().tokenizer,
        )
        html = render_page(page)
        self.assertNotRegex(html, "evil|<script|<iframe|<form|<img|javascript|onclick|<input")
        self.assertIn("&lt;script&gt;", html)
        self.assertIn(f'<a href="{A}safe">Good</a>', html)

    @unittest.skipUnless(os.getenv("ONE_BROWSER_TEST") == "1", "opt-in Chromium integration")
    def test_offline_browsergym(self):
        browser = BrowserGym()
        self.addCleanup(browser.close)
        with patch(
            "dramatist.simulation.browsing.fetch",
            return_value=(
                A,
                b"""
            <p>Clouds.</p><a href="/rain">Rain</a><script>document.body.innerText='bad'</script>
            <figure><img src="/cloud.png"><figcaption>A cloud.</figcaption></figure>
            <audio src="/rain.mp3">Audio fallback</audio>
            <video><a href="/rain.mp4">Video fallback</a></video>
            <form action="https://example.org"><input type="submit"></form>""",
            ),
        ):
            page = browser.visit(A)
            self.assertEqual(page.text, "Clouds.\nRain\nA cloud.")
            self.assertEqual(page.links, (Link(label="Rain", url=A + "rain"),))
            self.assertEqual(browser.visit(A), page)
            self.assertEqual(browser.env.unwrapped.page.locator("form").count(), 0)
            with self.assertRaises(ValueError):
                browser._navigation("page.goto('https://example.org')")
        body = b"<main><p>" + b"x" * 5000 + b'</p><h2 id="note">Footnote</h2>Source</main>'
        with patch("dramatist.simulation.browsing.fetch", side_effect=lambda url: (url, body)):
            first = browser.visit(A)
            self.assertGreater(first.passages, 1)
            self.assertLess(len(first.text), 5000)
            self.assertEqual(first.links[0].url, A + "#note")
            note = browser.visit(A + "#note")
            self.assertEqual(note.url, A + "#note")
            self.assertEqual(note.text, "Footnote\nSource")
