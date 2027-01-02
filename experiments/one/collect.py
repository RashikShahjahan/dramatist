"""Interleaved, restartable continuous Sol lives. Only committed decisions enter replay."""

import json
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from dramatist.common.codex import SOL, worker_command
from dramatist.simulation.browsing import SEARCH_URL, BrowserGym, Failure, Page
from dramatist.simulation.episodic import Subconscious
from dramatist.simulation.experience import compact
from dramatist.simulation.exploration import Decision, Exploration

from .filter import read_json
from .journal import Life, instructions, sha
from .search import results_page, search


def sol(prompt):
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "decision.json"
        args = worker_command(SOL, output)
        args.insert(2, "--json")
        try:
            result = subprocess.run(
                args, cwd=tmp, input=prompt.encode(), capture_output=True, timeout=300, check=False
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Teacher timed out") from exc
        if result.returncode or not output.is_file():
            raise RuntimeError(f"Sol failed ({result.returncode}): {result.stderr[-500:]!r}")
        usage = None
        for line in result.stdout.splitlines():
            event = json.loads(line)
            kind = event["type"]
            if event.get("truncated") or event.get("incomplete_details"):
                raise RuntimeError("Incomplete Sol context or response")
            if kind in ("item.started", "item.completed", "item.updated"):
                if event["item"]["type"] not in ("agent_message", "reasoning"):
                    raise RuntimeError("Unexpected teacher tool or context change")
            elif kind == "turn.completed":
                usage = event.get("usage")
            elif kind not in ("thread.started", "turn.started"):
                raise RuntimeError(f"Unexpected Sol event: {kind}")
        if not usage or not usage.get("input_tokens") or b"truncat" in result.stderr.lower():
            raise RuntimeError("Cannot verify teacher input usage or truncation")
        return output.read_text(), usage


class Requests:
    """Write ahead of every remote call. A saved observation survives a failed graph update."""

    def __init__(self, folder, db, life, plan):
        self.folder, self.db, self.life, self.plan = folder, db, life, plan
        self.cursor = (life.branch, life.step)
        self.log = [
            (k, json.loads(v))
            for k, v in db.execute(
                "SELECT kind,data FROM log WHERE branch=? AND step=? ORDER BY rowid", self.cursor
            )
        ]

    def record(self, kind, **data):
        with self.db:
            self.db.execute("INSERT INTO log VALUES (?,?,?,?)", (*self.cursor, kind, compact(data)))
        self.log.append((kind, data))

    def request(self, kind, identifier, call):
        for name, data in self.log:
            if name == kind:
                if data["request"] != identifier:
                    raise ValueError("Pending request changed")
                return data["response"]
        retry = sum(k == kind + "_pending" for k, _ in self.log)
        self.record(kind + "_pending", request=identifier, retry=retry)
        then = time.monotonic()
        response = call()
        self.record(kind, request=identifier, response=response, seconds=time.monotonic() - then)
        return response

    def decide(self, retry_invalid):
        transcript = self.life.window.request()
        wrapper = instructions(self.plan["web"])
        if sha(wrapper) != self.plan["prompt_sha256"]:
            raise ValueError("Teacher instructions changed")
        prompt = wrapper + transcript
        return self.sample_decision(prompt, lambda attempt: sol(prompt), retry_invalid)

    def sample_decision(self, prompt, sample, retry_invalid):
        """Log attempts and validate before any browser or memory changes."""
        if len(prompt.encode()) > self.plan["teacher_input_bytes"]:
            raise ValueError("Teacher input exceeds configured byte budget")
        invalid = sum(k == "invalid" for k, _ in self.log)
        if (
            invalid
            and invalid % 3 == 0
            and not any(k == "retry" and v["after"] == invalid for k, v in self.log)
        ):
            if not retry_invalid:
                raise RuntimeError("Invalid attempts exhausted. Use --retry-invalid to resume")
            self.record("retry", after=invalid)

        def ask(attempt):
            text, usage = sample(attempt)
            return {"text": text, "usage": usage}

        for i in range(invalid, invalid + 3 - invalid % 3):
            response = self.request(f"teacher-{i}", sha(prompt), lambda i=i: ask(i))
            try:
                decision = Decision.parse(response["text"])
                self.life.window.codec.answer(decision)
                if decision.action:
                    if not self.plan["web"]:
                        raise ValueError("Browsing disabled")
                    self.life.trace.resolve(decision.action)
                return decision
            except ValueError as exc:
                self.record("invalid", attempt=i, error=str(exc)[:500])
        raise RuntimeError("Invalid attempts exhausted. Use --retry-invalid to resume")

    def observe(self, url, browser):
        def fetch():
            if url.startswith(SEARCH_URL + "?"):
                path = self.folder / "searches" / str(self.life.branch) / f"{self.life.step}.json"
                if path.exists():
                    archive = read_json(path)
                    if archive["query"] != parse_qs(urlsplit(url).query)["q"][0]:
                        raise ValueError("Search archive does not match request")
                    result = results_page(url, archive["results"])
                else:
                    result = search(url, path)
            else:
                result = browser(url)
            return result.model_dump(mode="json")

        data = self.request("observe", url, fetch)
        return (Failure if "error" in data else Page).model_validate(data)

    def step(self, mind, browser, *, retry_invalid=False, teacher=None):
        decision = (
            self.decide(retry_invalid) if teacher is None else teacher.decide(self, retry_invalid)
        )
        session = Exploration(
            self.life.trace, subconscious=mind, visit=lambda url: self.observe(url, browser)
        )
        session.step(decision)
        self.life.commit(self.db, session.trace)


def collect(folder, db, plan, codec, *, limit=None, retry_invalid=False, extra_windows=0):
    browser = None

    def visit(url):
        nonlocal browser
        if browser is None:
            browser = BrowserGym(codec.tokenizer)
        return browser.visit(url)

    active = []
    paused = {}
    count = 0
    mind = None
    for root in plan["roots"]:
        life = Life.restore(db, root, codec)
        if life.window.number <= root["depth"] + extra_windows:
            active.append(life)
    active.sort(key=lambda life: life.step)
    try:
        while active and (limit is None or count < limit):
            life = active.pop(0)
            requests = Requests(folder, db, life, plan)
            if mind is None:
                mind = Subconscious(life.trace.settings)
            try:
                before = time.monotonic()
                requests.step(mind, visit, retry_invalid=retry_invalid)
            except (OSError, RuntimeError, ValueError) as exc:
                paused[life.root["root"]] = str(exc)
                requests.record("pause", error=str(exc))
                continue
            count += 1
            print(
                compact(
                    {
                        "root": life.root["root"],
                        "step": len(life.keys),
                        "closed": life.window.number - 1,
                        "seconds": time.monotonic() - before,
                    }
                ),
                flush=True,
            )
            if life.window.number <= life.root["depth"] + extra_windows:
                active.append(life)
    finally:
        if browser is not None:
            browser.close()
    return {"committed": count, "paused": paused, "remaining": len(active)}
