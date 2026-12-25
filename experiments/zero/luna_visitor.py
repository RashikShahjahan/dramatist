"""Exchange live visitor messages with fresh GPT-6 Luna subagents."""

import argparse
import json
import sys
import time
from itertools import batched
from pathlib import Path
from types import SimpleNamespace

from dramatist.chat.comparison import local_updates
from dramatist.chat.selected import catalog, load_checkpoint
from dramatist.common.profiles import ROOT, read_json
from dramatist.common.records import digest

from . import audit
from .optimize_inkling import freeze as freeze_text
from .optimize_visitor import blind_packets, source_data, transcript


def pin(root, rows):
    audit.freeze(
        root / "inputs.json",
        {"plan": digest(root / "plan.json"), "cases": audit.fingerprint(rows)},
    )


def prepare(root, source, prompt, control=False, remind=False, batch_size=10, history=False):
    spec, rows = source_data(source)
    if spec["turns"] != 16 or spec["protocol"] != audit.PROTOCOL:
        raise ValueError("Use a 16-turn v2 development bank")
    if batch_size < 1:
        raise ValueError("Expected a positive batch size")
    visitor = prompt.read_text().strip()
    if not visitor:
        raise ValueError("Empty visitor instructions")
    spec = {
        **spec,
        "auditor": "gpt-6-luna",
        "auditor_prompt": visitor,
        "visitor_prompt_sha256": audit.fingerprint(visitor),
        "dispatch": "native-subagent",
        "reasoning_effort": "medium",
        "batch_size": batch_size,
    }
    if remind or history:
        spec["remind"] = True
    if history:
        spec["visitor_history"] = True
    root.mkdir(parents=True, exist_ok=True)
    audit.freeze(root / "plan.json", spec)
    for topic in spec["targeted"]:
        bank = read_json(source / f"{topic}.json")
        audit.freeze(root / f"{topic}.json", {**bank, "plan": audit.fingerprint(spec)})
    if audit.cases(root, spec) != rows:
        raise ValueError("Changed Luna cases")
    pin(root, rows)
    if control:
        if (root / "blind").exists() and not (root / "control").is_dir():
            raise ValueError("Add the control before packing any conversations")
        original = source / "275m"
        if read_json(original / "backend.json")["backend"] != "local":
            raise ValueError("Expected a local control")
        dest = root / "control"
        dest.mkdir(exist_ok=True)
        for key, row in rows.items():
            path = original / f"{key}.json"
            audit.freeze(dest / path.name, transcript(path, row, spec["turns"]))
        audit.codex_reviews(dest, spec, rows)
    for batch, keys in enumerate(batched(rows, spec["batch_size"]), 1):
        folder = root / "visitors" / str(batch)
        folder.mkdir(parents=True, exist_ok=True)
        freeze_text(folder / "prompt.md", visitor + "\n")
        audit.freeze(folder / "01.request.json", {k: rows[k]["seed"] for k in keys})


def reminders(folder, number, lines, replies):
    spec = read_json(folder.parents[1] / "plan.json")
    if not spec.get("remind"):
        return replies
    briefs = read_json(folder / "01.request.json")
    if replies.keys() != lines.keys() or briefs.keys() != lines.keys():
        raise ValueError("Reply IDs differ from the visitor IDs")
    if spec.get("visitor_history"):
        history = [read_json(folder / f"{i:02}.answer.json") for i in range(1, number + 1)]
        lines = {key: [step[key] for step in history] for key in briefs}
    return {
        key: {"brief": briefs[key], "you_said": lines[key], "zero_replied": reply}
        for key, reply in replies.items()
    }


def submit(folder, number):
    """Show opening briefs at step zero, then exchange one JSON map per turn."""
    if number:
        current = read_json(folder / f"{number:02}.request.json")
        lines = json.load(sys.stdin)
        if not isinstance(lines, dict) or lines.keys() != current.keys():
            raise ValueError("Submit one message for each requested visitor ID")
        if not all(isinstance(line, str) and line.strip() for line in lines.values()):
            raise ValueError("Expected nonempty visitor messages")
        audit.freeze(folder / f"{number:02}.answer.json", lines)
    path = folder / f"{number + 1:02}.request.json"
    for _ in range(240):
        if path.exists():
            response = read_json(path)
            if number and "done" not in response:
                response = reminders(folder, number, lines, response)
            print(json.dumps(response, ensure_ascii=False, indent=2))
            return
        time.sleep(0.25)
    raise TimeoutError("Still waiting for Zero. Resubmit the same messages to resume.")


def target_request(name, turns, text):
    from .petri import request_for

    messages = []
    for turn in turns:
        messages.append(SimpleNamespace(role="user", text=turn["visitor"]))
        messages.append(SimpleNamespace(role="assistant", text=turn["zero"]))
    messages.append(SimpleNamespace(role="user", text=text))
    return request_for(name, messages)


def reply(model, name, request):
    last = None
    for update in local_updates({name: model}, request, [name]):
        last = update[name]
    if not last or last["finish"] not in ("stop", "length"):
        raise RuntimeError("Incomplete Zero reply")
    return {
        "turn": len(request["turns"]) + 1,
        "visitor": request["prompt"],
        "zero": last["text"],
        "seed": request["seed"],
        "finish": last["finish"],
    }


def run(root, spec, rows):
    from .audit_inkling import ROLE_ERROR

    name = "zero-275m-sft-e3"
    checkpoint = catalog()[name]
    if (
        spec["auditor"] != "gpt-6-luna"
        or checkpoint.sha256 != spec["targets"]["275m"]
        or spec["decode"] != audit.DECODE
    ):
        raise ValueError("Changed checkpoint or decoding")
    model = load_checkpoint(ROOT, checkpoint)
    dest = root / "275m"
    dest.mkdir(exist_ok=True)
    audit.freeze(dest / "backend.json", {"backend": "local"})
    groups = dict(enumerate(batched(rows, spec["batch_size"]), 1))
    for batch, keys in groups.items():
        folder = root / "visitors" / str(batch)
        freeze_text(folder / "prompt.md", spec["auditor_prompt"] + "\n")
        audit.freeze(folder / "01.request.json", {k: rows[k]["seed"] for k in keys})
    chats = {k: [] for k in rows}
    while groups:
        progressed = False
        for batch, keys in list(groups.items()):
            folder = root / "visitors" / str(batch)
            n = len(chats[keys[0]]) + 1
            path = folder / f"{n:02}.answer.json"
            if not path.exists():
                continue
            lines = read_json(path)
            if set(lines) != set(keys) or any(
                not isinstance(v, str) or not v.strip() or ROLE_ERROR.search(v)
                for v in lines.values()
            ):
                raise ValueError(f"Invalid visitor output in {path}")
            output = {}
            for k in keys:
                record = folder / f"{n:02}.{k}.json"
                request = target_request(name, chats[k], lines[k])
                if record.exists():
                    turn = read_json(record)
                    if (
                        turn["visitor"] != lines[k]
                        or turn["turn"] != n
                        or turn["seed"] != request["seed"]
                        or turn["finish"] not in ("stop", "length")
                    ):
                        raise ValueError(f"Changed input for {record}")
                else:
                    turn = reply(model, name, request)
                    audit.freeze(record, turn)
                chats[k].append(turn)
                output[k] = turn["zero"]
                if n == spec["turns"]:
                    audit.freeze(dest / f"{k}.json", {"seed": rows[k]["seed"], "turns": chats[k]})
            if n == spec["turns"]:
                del groups[batch]
                output = {"done": True}
            audit.freeze(folder / f"{n + 1:02}.request.json", output)
            print(f"Batch {batch}, exchange {n} saved", flush=True)
            progressed = True
        if not progressed:
            time.sleep(0.25)
    audit.codex_reviews(dest, spec, rows)
    blind_packets(root, pack=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    init = commands.add_parser("prepare")
    init.add_argument("root", type=Path)
    init.add_argument("--source", type=Path, required=True)
    init.add_argument("--prompt", type=Path, default=ROOT / "characters/zero/visitor-luna-v4.md")
    init.add_argument(
        "--control", action="store_true", help="Mix matching local Inkling chats into review"
    )
    init.add_argument(
        "--remind",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Return each brief with its latest exchange",
    )
    init.add_argument("--batch-size", type=int, default=1, help="Conversations per Luna session")
    init.add_argument(
        "--history",
        action="store_true",
        help="Show brief and all prior visitor lines with each reply",
    )
    turn = commands.add_parser("turn")
    turn.add_argument("root", type=Path, help="One assigned visitors/<batch> directory")
    turn.add_argument("number", type=int, choices=range(17))
    for name in ("run", "report"):
        commands.add_parser(name).add_argument("root", type=Path)
    args = parser.parse_args(argv)
    root = args.root
    if args.action == "prepare":
        prepare(
            root, args.source, args.prompt, args.control, args.remind, args.batch_size, args.history
        )
        return
    if args.action == "turn":
        submit(root, args.number)
        return
    spec = read_json(root / "plan.json")
    rows = audit.cases(root, spec)
    pin(root, rows)
    if args.action == "run":
        run(root, spec, rows)
    else:
        blind_packets(root, pack=False)
        for name in ("275m", "control"):
            if (root / name).is_dir():
                result = audit.report(root / name, spec, rows)
                print(name, result["qualification"], result["visitor_quality"])


if __name__ == "__main__":
    main()
