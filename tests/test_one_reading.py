"""One sees only selected passages. Navigation replays without a browser or tokenizer."""

import json
import unittest
from unittest.mock import Mock, patch

from dramatist.simulation.browsing import Failure, read_page
from dramatist.simulation.experience import Window
from dramatist.simulation.exploration import Decision, Trace, snapshots
from experiments.one.filter import repetitions
from experiments.one.publish import stats
from tests.test_one import PAGES, SEARCH, VISIT, A, B, act, simulator
from tests.test_one_sft import byte_codec

DOWN = {"op": "scroll", "direction": "down"}
UP = {"op": "scroll", "direction": "up"}
FIND = {"op": "find", "text": "secret phrase"}
HTML = (
    '<main><p>Opening <a href="/related">Related</a></p>'
    + "<p>Something about clouds.</p>" * 40
    + "<h2>Weather</h2><p>SECRET phrase. Rain is falling.</p>"
    + '<a href="/unseen">Hidden link</a>'
    + "<p>More about the weather.</p>" * 45
    + '<h2 id="last">Last heading</h2><p>Secret phrase. Ending.</p></main>'
)


class ReadingTests(unittest.TestCase):
    def setUp(self):
        self.codec = byte_codec()
        self.page = read_page(B, HTML, self.codec.tokenizer)
        self.visit = Mock(side_effect=[PAGES[0], self.page])
        self.session = simulator(visit=self.visit)
        act(self.session, SEARCH, "Clouds?")
        act(self.session, VISIT, "Let's read.")

    def test_only_the_visible_passage_reaches_one(self):
        trace = self.session.trace
        state = trace.visible()
        self.assertEqual(state["page"]["passage"], 1)
        self.assertGreater(state["page"]["passages"], 4)
        self.assertEqual(
            [d["label"] for d in state["destinations"] if "label" in d],
            ["Related", "Weather", "Last heading"],
        )
        window = Window(self.codec)
        window.prepare(trace)
        for unseen in ("SECRET", "/unseen", "Ending.", '"document"', '"ranges"'):
            self.assertNotIn(unseen, window.request())
            self.assertNotIn(unseen, trace.graph.model_dump_json())
        self.assertIn("SECRET", trace.model_dump_json())
        self.assertEqual(self.visit.call_count, 2)

    def test_scroll_and_find_wrap_miss_and_boundaries(self):
        session = self.session
        before = session.trace
        with self.assertRaisesRegex(ValueError, "boundary"):
            act(session, UP)
        self.assertIs(session.trace, before)
        second = act(session, DOWN, "More.").result
        self.assertEqual(second.passage, 2)
        self.assertEqual(act(session, UP, "Back.").result.text, self.page.text)
        hit = act(session, FIND, "Where?").result
        self.assertIn("SECRET phrase", hit.text)
        self.assertIn(B + "unseen", [link.url for link in hit.links])
        end = act(session, FIND, "Elsewhere?").result
        self.assertIn("Ending.", end.text)
        with self.assertRaisesRegex(ValueError, "boundary"):
            act(session, DOWN)
        self.assertEqual(act(session, FIND, "Again.").result, hit)
        for i in range(4):
            miss = act(session, dict(FIND, text=f"missing {i}"), str(i))
            self.assertIsInstance(miss.result, Failure)
            self.assertEqual(session.trace.current, hit)
            self.assertFalse(session.trace.failures)
        self.assertFalse(any(repetitions(session.trace)))
        report = stats(session.trace, 0)
        self.assertEqual((report["scrolls"], report["finds"], report["find_misses"]), (2, 7, 4))
        self.assertEqual((report["failures"], report["page_returns"]), (0, 0))
        self.assertEqual(self.visit.call_count, 2)

    def test_heading_without_id_cache_return_and_replay(self):
        session = self.session
        weather = act(session, dict(VISIT, id=2), "Weather?").result
        self.assertTrue(weather.text.startswith("Weather\nSECRET"))
        self.assertIsNone(weather.document)
        self.assertEqual(weather.source, 1)
        last = act(session, dict(VISIT, id=2), "Last?").result
        self.assertEqual(last.text, "Last heading\nSecret phrase. Ending.")
        self.assertEqual(last.url, B + "#last")
        act(session, UP, "Go up.")
        event = act(session, FIND, "Find it.")
        recent = session.trace.visible()["recent"]
        self.assertEqual([v["action"] for v in recent[-2:]], [UP, FIND])
        restored = Trace.model_validate_json(session.trace.model_dump_json())
        self.assertEqual(list(snapshots(restored))[-1], restored)
        self.assertEqual(restored.current, event.result)
        resumed = simulator(trace=restored, visit=Mock(side_effect=AssertionError))
        act(resumed, UP, "Previous")
        self.assertEqual(resumed.trace.current.passage, event.result.passage - 1)
        self.assertEqual(self.visit.call_count, 2)
        data = json.loads(restored.model_dump_json())
        data["events"][-1]["result"]["text"] = "not the archived passage"
        with self.assertRaisesRegex(ValueError, "saved page"):
            list(snapshots(Trace.model_validate(data)))

    def test_cache_can_restore_the_initial_passage(self):
        session = self.session

        def revisit(url):
            entry = next(d for d in session.trace.destinations() if d["url"] == url)
            return act(session, dict(VISIT, id=entry["id"]), url).result

        self.assertEqual(revisit(A), PAGES[0])
        saved = revisit(B)
        self.assertEqual(saved.source, 1)
        self.assertIsNone(saved.document)
        self.assertEqual(act(session, DOWN).result.passage, 2)
        self.assertEqual(self.visit.call_count, 2)
        self.assertEqual(list(snapshots(session.trace))[-1], session.trace)

    def test_validation_with_no_document_and_no_jump(self):
        for invalid in (
            {"op": "jump", "passage": 1},
            {"op": "scroll", "direction": "sideways"},
            {"op": "scroll", "direction": "down", "count": 2},
            {"op": "find", "text": "  "},
            {"op": "find", "text": "x" * 257},
        ):
            with self.assertRaises(ValueError):
                Decision(thought="Read.", action=invalid)
        session = simulator(visit=Mock(return_value=PAGES[0]))
        for action in (FIND, DOWN):
            with self.assertRaisesRegex(ValueError, "document"):
                act(session, action)
        act(session, SEARCH)
        with self.assertRaisesRegex(ValueError, "document"):
            act(session, FIND)

    def test_unstructured_unicode_and_short_page(self):
        tokenizer = self.codec.tokenizer
        short = read_page(A, "A little text", tokenizer)
        self.assertEqual(short.passage, short.passages)
        text = "একটি বই। " * 150
        page = read_page(A, text, tokenizer)
        self.assertGreater(page.passages, 1)
        doc = page.document
        self.assertEqual(doc.text, text.strip())
        self.assertEqual(doc.ranges[0][0], 0)
        self.assertEqual(doc.ranges[-1][1], len(doc.text))
        for (_, end), (next_start, next_end) in zip(doc.ranges, doc.ranges[1:]):
            self.assertLess(next_start, end)
            self.assertGreater(next_end, end)
        self.assertIsInstance(read_page(A, "<script>no</script>", tokenizer), Failure)

    def test_find_across_boundary_and_literal_punctuation(self):
        phrase = "(.+)" * 20
        page = read_page(A, "x" * 400 + phrase + "y" * 500, self.codec.tokenizer)
        self.assertNotIn(phrase, page.text)
        found = page.document.find(page, phrase, 0)
        self.assertIn(phrase, found.text)
        self.assertIsInstance(page.document.find(page, "x.*y", 0), Failure)

    def test_rollover_without_room_for_an_intact_historical_view(self):
        session = self.session
        window = Window(self.codec)
        window.prepare(session.trace)
        event = act(session, DOWN, "More.")
        window.commit(event.decision, "1")
        window.capacity = window.length + 1100
        with patch("dramatist.simulation.experience.RECENT", 1):
            self.assertIsNotNone(window.prepare(session.trace))
        self.assertEqual(window.state["page"], session.trace.visible()["page"])
        self.assertIn('"omitted":true', window.request())
        self.assertFalse(window.pack()["positions"])

    def test_selective_rollover_preserves_targets_and_live_state(self):
        window = Window(self.codec, capacity=5200, overlap=3000)
        session = self.session
        window.prepare(session.trace)
        owners = []
        omitted = False
        with patch("dramatist.simulation.experience.RECENT", 1800):
            for i in range(18):
                request = window.request()
                event = act(session, DOWN if i % 2 == 0 else UP, f"thought {i}")
                window.commit(event.decision, str(i))
                packed = window.pack()
                start = packed["spans"][-1]["start"] + 1
                self.assertEqual(
                    self.codec.tokenizer.decode(packed["ids"][:start], skip_special_tokens=False),
                    request,
                )
                closed = window.prepare(session.trace)
                if not closed:
                    continue
                self.assertEqual(closed, packed)
                owners.extend(s["id"] for s in closed["spans"])
                self.assertFalse(window.pack()["positions"])
                self.assertLessEqual(window.length, window.overlap)
                self.assertEqual(window.state["page"], session.trace.visible()["page"])
                self.assertEqual(window.state["destinations"], session.trace.destinations())
                if '{"omitted":true}' in window.request():
                    if not omitted:
                        self.assertIn("thought 0", window.request())
                    omitted = True
                    keys = [int(p.key) for p in window.pairs]
                    self.assertEqual(keys, list(range(keys[0], i + 1)))
                    for pair in window.pairs:
                        if pair.opening is None:
                            self.assertNotIn("clouds", pair.prompt.text)
                            self.assertIn(f"thought {pair.key}", pair.answer.text)
        owners.extend(s["id"] for s in window.pack()["spans"])
        self.assertTrue(omitted)
        self.assertEqual(owners, list(map(str, range(18))))
