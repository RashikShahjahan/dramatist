"""Generate seed options with Sol and run selected openings with Inkling-2-Mini."""

import argparse
import asyncio
import hashlib
import json
import multiprocessing
import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from dramatist.common.codex import EFFORT, SOL
from dramatist.common.profiles import read_json
from dramatist.common.records import save
from dramatist.rl.inkling import MODEL, _Renderer
from dramatist.simulation.browsing import SEARCH_URL, BrowserGym, SearchUnavailable
from dramatist.simulation.episodic import Subconscious
from dramatist.simulation.exploration import Decision, Exploration, Trace

from .generate import sol, teacher_prompt
from .run import DEFAULT_STEPS, instructions, start
from .search import results_page, search

FAMILIES = [
    "Discovery",
    "Surprise",
    "Stories",
    "Language",
    "Aesthetics",
    "Other minds",
    "Mystery",
    "Contradiction",
    "Creativity",
    "Understanding",
]
REQUEST = (
    "Generate three alternative first-person inner thoughts for EACH of ten families, as "
    "short opening seeds for a curious, language-capable mind. It knows no facts, has no "
    "previous memories or physical experiences, and can read the web. All seeds should "
    "make it natural to look outward for something to READ, LEARN or FIND, then to think "
    "about what it finds. Mention something written or unknown. The speaker should choose "
    "what to read on its own. Do not tell it to use a tool, search or reflect. Do not "
    "presume a body, personal history, named things, a concrete topic, an existing text in "
    "front of it or any fact. Short everyday language, 4 to 16 words per thought. Avoid "
    "similes, symbolism or poetic language. Within each family use three forms: a simple "
    "wish, a direct question, and a short casual thought. Use varied openings. Return a "
    "single JSON object mapping each exact supplied family name to an array of three "
    "strings. No other text." + "\n\n" + json.dumps(FAMILIES)
)
SAMPLING = {
    "model": MODEL,
    "effort": 0.0,
    "temperature": 0.8,
    "max_tokens": 320,
    "prefix": '{"thought":',
}
FORMAT = " Use exactly the specified JSON fields in order. Omit unused fields."
ACTION = " Use only an available action or omit it entirely."


def pin(path, value):
    if not path.exists():
        save(path, value)
    elif read_json(path) != value:
        raise ValueError(f"{path} differs from this configuration. Use a fresh directory.")


def options(root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "sol.json"
    text = read_json(path)["text"] if path.exists() else sol(REQUEST)
    batch = json.loads(text)
    if not isinstance(batch, dict) or set(batch) != set(FAMILIES):
        raise ValueError("Expected all ten seed families")
    for choices in batch.values():
        if (
            not isinstance(choices, list)
            or len(choices) != 3
            or not all(isinstance(s, str) and s.strip() for s in choices)
        ):
            raise ValueError("Expected three thoughts per family")
    pin(path, {"model": SOL, "effort": EFFORT, "request": REQUEST, "text": text})
    return batch


def select(root, batch, picks):
    seeds = [[f, batch[f][n - 1]] for f, n in zip(FAMILIES, picks, strict=True)]
    if len({s for _, s in seeds}) != len(seeds):
        raise ValueError("Choose distinct seed thoughts")
    pin(root / "seeds.json", seeds)
    return seeds


class Inkling:
    def __init__(self, client):
        import tinker

        self.client = client
        self.types = tinker.types
        self.renderer = _Renderer()
        self.slots = asyncio.Semaphore(12)

    async def sample(self, messages, seed):
        ids = self.renderer.encode(messages, SAMPLING["prefix"])
        params = self.types.SamplingParams(
            max_tokens=SAMPLING["max_tokens"],
            temperature=SAMPLING["temperature"],
            seed=seed,
            stop=self.renderer.stop,
        )
        async with self.slots, asyncio.timeout(360):
            result = await self.client.sample(
                prompt=self.types.ModelInput.from_ints(ids), num_samples=1, sampling_params=params
            )
        seq = result.sequences[0]
        try:
            raw = SAMPLING["prefix"] + self.renderer.decode(seq)
        except ValueError:
            raw = ""
        return {"raw": raw, "stop": seq.stop_reason}


async def propose(teacher, trace, prompt, folder, candidate, run):
    """Replay saved samples on resume, including retries before a pending navigation."""
    state = json.dumps(trace.visible(), ensure_ascii=False)
    step = len(trace.events) + 1
    hint = ""
    for attempt in range(9):
        seed = 60700000 + candidate * 100000 + run * 10000 + step * 100 + attempt
        messages = [
            {"role": "system", "content": prompt + hint},
            {"role": "user", "content": "State JSON\n" + state},
        ]
        fingerprint = hashlib.sha256(json.dumps(messages).encode()).hexdigest()
        path = folder / "samples" / f"{step:03d}-{attempt}.json"
        if path.exists():
            sample = read_json(path)
            if sample["input_hash"] != fingerprint or sample["seed"] != seed:
                raise ValueError(f"Changed input for {path}")
        else:
            sample = await teacher.sample(messages, seed)
            save(path, dict(seed=seed, input_hash=fingerprint, **sample))
        try:
            decision = Decision.parse(sample["raw"])
        except ValueError:
            hint = FORMAT
            continue
        if decision.action:
            try:
                trace.resolve(decision.action)
            except ValueError:
                hint = ACTION
                continue
        return decision
    raise RuntimeError(f"No valid Inkling decision at step {step} in {folder}")


def open_page(url):
    browser = BrowserGym()
    try:
        return browser.visit(url)
    finally:
        browser.close()


async def trajectory(root, i, j, opening, teacher, mind, browsers, searches, steps=DEFAULT_STEPS):
    folder = root / f"candidate-{i:02d}" / f"run-{j}"
    (folder / "samples").mkdir(parents=True, exist_ok=True)
    prompt = teacher_prompt(instructions(), True)
    pin(folder / "teacher.json", dict(**SAMPLING, prompt=prompt, web=True))
    snapshot = folder / "trace.json"
    trace = start(60703 + j)
    first = Decision(thought=opening)
    if snapshot.exists():
        prev = Trace.model_validate_json(snapshot.read_text())
        if (
            prev.seed != trace.seed
            or prev.settings != trace.settings
            or not prev.events
            or prev.events[0].decision != first
        ):
            raise ValueError(f"Changed trajectory settings in {folder}")
        trace = prev

    def visit(url):
        if url.startswith(SEARCH_URL + "?"):
            step = len(session.trace.events) + 1
            archive = folder / "searches" / f"{step:03d}.json"
            if archive.exists():
                saved = read_json(archive)
                if saved["model"] != SOL or [saved["query"]] != parse_qs(urlsplit(url).query)["q"]:
                    raise ValueError(f"Search mismatch at {archive}")
                return results_page(url, saved["results"])
            return searches.submit(search, url, archive).result()
        return browsers.submit(open_page, url).result()

    session = Exploration(trace, subconscious=mind, visit=visit)
    for step in range(len(trace.events) + 1, steps + 1):
        if shutil.disk_usage(root).free < 180 * 1024**2:
            raise RuntimeError("Insufficient disk space for trajectory checkpoints")
        decision = (
            first if step == 1 else await propose(teacher, session.trace, prompt, folder, i, j)
        )
        for attempt in range(4):
            try:
                await asyncio.to_thread(session.step, decision)
                break
            except SearchUnavailable:
                if attempt == 3:
                    raise
                await asyncio.sleep(5 + 10 * attempt)
        save(snapshot, session.trace.model_dump(mode="json", exclude_none=True))
        if decision.action or step % 5 == 0:
            print(i, j, step, decision.action.op if decision.action else "-", flush=True)
    print(folder, flush=True)


async def pilot(root, seeds, steps=DEFAULT_STEPS):
    import tinker

    service = tinker.ServiceClient()
    teacher = Inkling(await service.create_sampling_client(base_model=MODEL))
    mind = Subconscious(start().settings)
    # BrowserGym holds a global Playwright instance. Isolate it across concurrent visits.
    with (
        ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as browsers,
        ThreadPoolExecutor(5) as searches,
    ):
        results = await asyncio.gather(
            *(
                trajectory(root, i, j, seed, teacher, mind, browsers, searches, steps)
                for j in range(1, 6)
                for i, (_, seed) in enumerate(seeds, 1)
            ),
            return_exceptions=True,
        )
    errors = [e for e in results if isinstance(e, Exception)]
    if errors:
        raise ExceptionGroup("Interrupted trajectories. Repeat the command to resume.", errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--select",
        type=int,
        choices=(1, 2, 3),
        nargs=len(FAMILIES),
        help="One option number per family in the printed order. Starts 50 live runs.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help="Total thoughts per trajectory including the seed (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    batch = options(args.output)
    if args.select:
        asyncio.run(pilot(args.output, select(args.output, batch, args.select), args.steps))
    else:
        for family in FAMILIES:
            print(family)
            for n, text in enumerate(batch[family], 1):
                print(f"  {n}. {text}")


if __name__ == "__main__":
    main()
