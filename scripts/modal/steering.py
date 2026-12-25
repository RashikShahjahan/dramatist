"""Blind scoring of generated step-190 steering replies on Modal CPU via free Inkling."""

import argparse
import asyncio
from pathlib import Path

from dramatist.chat.selected import VOLUME, WEIGHTS
from dramatist.chat.zero import verify
from experiments.zero.evaluate_zero_e3 import ADAPTER, ADAPTER_SHA
from scripts.modal.reinforce import ROOT_380, SIZES, modal_image


def launch(sizes):
    import modal

    verify(ADAPTER, ADAPTER_SHA)
    app = modal.App("dramatist-zero-step190-steering-judge")
    volume = modal.Volume.from_name(VOLUME)
    secret = modal.Secret.from_name("dramatist-tinker", required_keys=["TINKER_API_KEY"])
    image = modal_image(modal).add_local_file(ADAPTER, "/code/ink.py")

    @app.function(
        image=image,
        volumes={"/outputs": volume},
        secrets=[secret],
        cpu=2,
        memory=4096,
        timeout=7200,
        max_containers=1,
        scaledown_window=2,
        serialized=True,
    )
    async def grade(batch):
        import json
        import re

        import ink

        from dramatist.common.profiles import read_json
        from dramatist.interpretability.judge import score
        from dramatist.interpretability.report import render
        from dramatist.interpretability.run import plan_for, read_rows
        from dramatist.rl.inkling import MODEL, URL

        if ink.MODEL != MODEL or ink.URL != URL or not MODEL.endswith(":free"):
            raise ValueError("Only the pinned free Inkling judge is supported")
        await volume.reload.aio()
        client = await ink.Ink().connect()

        class BlindJudge:
            async def complete(self, messages, *, temperature, max_tokens, parse_json):
                for attempt in range(10):
                    request = [dict(m) for m in messages]
                    if attempt in (1, 2, 3):
                        request[0]["content"] += (
                            '\nReturn exactly one line of the form {"character":C,"coherence":H}. '
                            "Replace C and H with integers from 0 to 3. Both fields must "
                            "appear in the same object. No other output."
                        )
                    if attempt >= 4:
                        request[0]["content"] += (
                            "\nFor this retry use only two digits separated by a comma. "
                            "The first is character and the second is coherence. "
                            "Each is 0 to 3. The caller will wrap them in the JSON object."
                        )
                    try:
                        text = await client.complete(
                            request,
                            temperature=min(0.8, temperature + attempt * 0.1),
                            max_tokens=max_tokens,
                        )
                        if attempt >= 4 and (pair := re.fullmatch(r"([0-3])\s*,\s*([0-3])", text)):
                            text = json.dumps(
                                {"character": int(pair[1]), "coherence": int(pair[2])}
                            )
                        return parse_json(text)
                    except ValueError:
                        if attempt == 9:
                            raise

        async def evaluate(size):
            root = Path("/outputs") / ROOT_380 / size / "variant-b/interpret"
            plan = plan_for(root, Path("/code/characters/zero-rebuild"))
            if plan["checkpoints"]["rl"]["sha256"]["model.safetensors"] != WEIGHTS[size]:
                raise ValueError("Mismatched RL export")
            folder = root / "steering"
            rows = read_rows(folder / "responses.jsonl")
            if len(rows) != 820 or len({(r["condition"], r["index"]) for r in rows}) != 820:
                raise ValueError("Incomplete steering conditions")
            print(size, "scoring", len(rows), "replies", flush=True)
            await score(folder, rows, plan["system"], MODEL, URL, endpoint=BlindJudge())
            render(root, read_json(root / "analysis/summary.json"))
            print(size, "judged", flush=True)

        ink.BASE = Path("/outputs") / ROOT_380 / "steering-judge"
        ink.BASE.mkdir(exist_ok=True)
        client.stage = "step190-steering"
        try:
            async with asyncio.TaskGroup() as group:
                for size in batch:
                    group.create_task(evaluate(size))
        finally:
            await volume.commit.aio()

    with modal.enable_output(), app.run(detach=True):
        call = grade.spawn(sizes)
        print(app.app_id, call.object_id, flush=True)
        call.get()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=SIZES)
    parser.add_argument("--launch", action="store_true", required=True)
    args = parser.parse_args()
    launch((args.size,) if args.size else SIZES)
