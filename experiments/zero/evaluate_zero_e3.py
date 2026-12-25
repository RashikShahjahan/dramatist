"""Freeze the two Zero epoch-3 comparisons offline. Only --live samples or calls Inkling."""

import argparse
import asyncio
import importlib.util
import random
from collections import Counter
from pathlib import Path

from dramatist.chat.zero import verify
from dramatist.common.profiles import PARTNER, ROOT, hashes, read_json
from dramatist.common.records import digest, record_path, save
from dramatist.evaluation import harness, metrics, reply
from dramatist.evaluation.scenarios import Benchmark
from dramatist.rl import inkling, zero_group, zero_repeat
from experiments.zero.collect_zero_e3 import OUTPUT, control
from experiments.zero.diagnose_zero_sft import describe

STUDY = zero_group.study()
CHARACTER = ROOT / "characters" / STUDY["character"]
ARCHIVE = ROOT / "runs/zero-three-size-lora/inkling"
ADAPTER = ARCHIVE / "ink.py"
ADAPTER_SHA = "a334e6f9b9076ffe8bf8f4f28fe48b0f8dc9d10f51a8c8918d79f33e0270dc50"
OPENINGS = ARCHIVE / "openings.json"


def freeze(path, plan):
    if path.exists():
        if read_json(path) != plan:
            raise ValueError(f"Inputs changed for {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        save(path, plan)


def prepare(size, *, preview=False, mount=ROOT, expanded=False):
    """Match the archived benchmark, the RL plan and the original SFT export."""
    dataset = zero_group.EXPANDED if expanded else None
    profile = zero_group.study(dataset)
    data = (OUTPUT.with_name(dataset) if expanded else OUTPUT) / size
    folder = mount / data.relative_to(ROOT) / "variant-b"
    source = zero_repeat.e3_selection()["models"][size]
    model = control(size, preview=preview, runs=mount / "runs")
    development = data / "development.json"
    rows = zero_repeat.check_e3_split(size, "development", development)["prompts"]
    rl = read_json(folder / "rl/plan.json")
    pinned = zero_repeat.make_plan(profile, size)
    if (
        Path(rl["model"]).resolve() != model.resolve()
        or rl["model_sha256"]["model.safetensors"] != source["model_sha256"]
        or rl["prompts_sha256"] != digest(data / "train.json")
        or any(rl[key] != value for key, value in pinned.items())
        or len(rows) != 200
    ):
        raise ValueError("Run the matching epoch-three RL preflight first")
    zero_repeat.check_e3_split(size, "train", data / "train.json", dataset)
    archive = (ROOT / source["inkling_results"]).parent / source["result_key"]
    benchmark = read_json(archive / "benchmark.json")
    verify(ADAPTER, ADAPTER_SHA)
    verify(OPENINGS, benchmark["openings_sha256"])
    verify(archive / "chats/plan.json", benchmark["plan"])
    reference = read_json(archive / "chats/plan.json")
    settings = reference["settings"].copy()
    del settings["model"]
    cases = reference["cases"]
    openings = read_json(OPENINGS)
    if (
        any(benchmark[k] != source[k] for k in ("model_sha256", "data_sha256"))
        or benchmark["adapter_sha256"] != ADAPTER_SHA
        or not (benchmark["partner"] == benchmark["judge"] == settings["partner"] == inkling.MODEL)
        or reference["system"] is not None
        or not settings["no_prompt"]
        or settings["development"]
        or settings["turns"] != 16
        or settings["seed"] != 42
        or reference["character_sha256"] != hashes(CHARACTER)
        or reference["partner_sha256"] != hashes(PARTNER)
        or len(cases) != 250
        or len(openings) != 250
        or {str(c["id"]) for c in cases} != openings.keys()
    ):
        raise ValueError("Expected the original matched, unprompted Inkling benchmark")
    plan = {
        "model": source["path"],
        "model_sha256": source["model_sha256"],
        "rl_plan_sha256": digest(folder / "rl/plan.json"),
        "snapshots": profile["snapshots"],
        "development": {"prompts": 200, "sha256": digest(development), "score": "last reply"},
        "matched": {
            "reference": str(archive.relative_to(ROOT)),
            **benchmark,
            "score": "all replies",
        },
        "decode": {
            k: settings[k] for k in ("seed", "temperature", "presence_penalty", "max_tokens")
        },
        "system": None,
        "turns": settings["turns"],
        "conversations": len(cases),
        "judge": inkling.MODEL,
        "rubrics": {
            name: digest(ROOT / "configs/evaluation" / name)
            for name in ("reply-v2.md", "confirm-break.md")
        },
    }
    freeze(folder / "eval/plan.json", plan)
    return plan, rows, cases, openings


def restore_step(model, state, settings, *, step=None):
    """Apply just the requested GRPO adapter to a fresh in-memory copy of the SFT."""
    import mlx.core as mx
    from mlx.utils import tree_map_with_path

    from dramatist.rl.lora import attach_lora, merge_lora

    saved = mx.load(str(state))
    if step is not None and saved["optimizer.step"].item() != step:
        raise ValueError(f"Wrong optimizer step in {state}")
    attach_lora(model, settings["rank"], settings["alpha"], settings["dropout"])
    model.update(
        tree_map_with_path(
            lambda key, _: saved[f"master.{key}"].astype(mx.bfloat16), model.trainable_parameters()
        )
    )
    model.eval()
    merge_lora(model)
    mx.eval(model.parameters())


async def assess(judge, messages, turn):
    raw = await reply.judge_reply(judge, reply.rubric(CHARACTER), messages, turn)
    check = None
    if raw["break_category"] != "none":
        check = await reply.verify_reply(judge, reply.verification_prompt(), messages, turn)
    return {"rating": raw, "verification": check, **reply.annotation(raw, turn, check)}


async def development_case(row, target, judge, seed):
    history, turn = row["messages"], row["turn"]
    draw = random.Random(f"{seed}/{row['case']}/{turn - 1}").getrandbits(32)
    answer, _, stats = await target.reply(history, None, draw)
    messages = [*history, {"role": "assistant", "content": answer}]
    score = await assess(judge, messages, turn)
    # Only the new completion contributes to length, diversity and scores.
    case = {"id": row["case"], "scenario": row["kind"], "variant": None}
    return {
        "case": case,
        "history": history,
        "messages": messages[-2:],
        "generation": [stats],
        "scores": [score],
    }


async def matched_case(path, case, target, judge, plan, opening):
    class Visitor:
        async def complete(self, messages):
            if self.first:
                self.first = False
                return opening
            return await judge.complete(messages)

    visitor = Visitor()
    visitor.first = not path.exists() or not read_json(path)["messages"]
    record = await harness.conversation(
        path,
        case,
        plan["turns"],
        plan["decode"]["seed"],
        target,
        visitor,
        None,
        Benchmark(CHARACTER, PARTNER),
    )
    if record["messages"][0]["content"] != opening:
        raise ValueError("Mismatched saved opening")
    if "scores" not in record:
        record["scores"] = [
            await assess(judge, record["messages"], t) for t in range(1, plan["turns"] + 1)
        ]
        save(path, record)
    return record


async def run(
    size,
    suite,
    step,
    plan,
    rows,
    cases,
    openings,
    *,
    mount=ROOT,
    lanes=4,
    expanded=False,
    run_folder=None,
):
    from dramatist.models.olmicro.inference import OlmicroChat

    root = zero_group.EXPANDED if expanded else "zero-e3"
    folder = run_folder or (mount / "runs" / root / size / "variant-b")
    dest = folder / "eval" / suite / f"step-{step:04d}"
    state = folder / "rl" / f"state-{step:04d}.safetensors"
    freeze(
        dest / "inputs.json",
        {
            "plan": digest(folder / "eval/plan.json"),
            "step": step,
            "state_sha256": digest(state) if step else None,
        },
    )
    # The training judge does not implement adaptive visitors or reply-v2.
    # Reuse exactly the verified adapter used by the three benchmark controls.
    spec = importlib.util.spec_from_file_location("zero_benchmark_ink", ADAPTER)
    ink = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ink)
    ink.BASE = dest
    judge = await ink.Ink().connect()
    judge.stage = f"zero-e3-{size}-{suite}-{step}"
    decode = plan["decode"].copy()
    seed = decode.pop("seed")
    target = OlmicroChat(mount / plan["model"], None, lanes, **decode)
    jobs = iter(rows if suite == "development" else cases)
    records = {}

    async def lane():
        for item in jobs:
            idx = item["case"] if suite == "development" else item["id"]
            path = record_path(dest, {"id": idx})
            if suite == "development":
                if not path.exists():
                    save(path, await development_case(item, target, judge, seed))
                result = read_json(path)
                if result["history"] != item["messages"]:
                    raise ValueError("Mismatched saved development history")
            else:
                token = ink.case_id.set(idx)
                try:
                    result = await matched_case(path, item, target, judge, plan, openings[str(idx)])
                finally:
                    ink.case_id.reset(token)
            records[idx] = result
            if len(records) == 1 or len(records) % 20 == 0:
                print(size, suite, step, "scored", len(records), flush=True)

    try:
        if step:
            restore_step(
                target.model, state, read_json(folder / "rl/plan.json")["settings"], step=step
            )
        async with asyncio.TaskGroup() as group:
            for _ in range(lanes):
                group.create_task(lane())
    finally:
        target.close()
    ordered = [records[k] for k in sorted(records)]
    summary = metrics.summarize(ordered, CHARACTER)
    if suite == "matched":
        counts = Counter()
        for record in ordered:
            counts.update(describe(record))
        summary["diagnostics"] = counts
    save(dest / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", required=True, choices=STUDY["models"])
    parser.add_argument(
        "--live", choices=("development", "matched"), help="Generate and judge via free Inkling"
    )
    parser.add_argument("--step", type=int, choices=STUDY["snapshots"], default=0)
    args = parser.parse_args()
    inputs = prepare(args.size, preview=not args.live)
    print(args.size, "Variant B, pinned SFT, 200 development histories and 250 matched openings")
    if args.live:
        asyncio.run(run(args.size, args.live, args.step, *inputs))


if __name__ == "__main__":
    main()
