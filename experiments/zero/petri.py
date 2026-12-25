"""Optional live Petri Bloom integration. Keep target input strictly user/assistant."""

import asyncio
import json
from pathlib import Path

import modal
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import (
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    get_model,
    modelapi,
)
from inspect_ai.solver import Solver, solver
from inspect_ai.tool import Tool, ToolError, tool
from inspect_petri import audit_solver, auditor_agent, target_agent
from inspect_petri.target import ResponseOutput, controller
from petri_bloom import Behavior, Instructions, run_scenarios

from dramatist.chat.comparison import selection
from dramatist.chat.selected import APP, catalog
from dramatist.common.profiles import read_json
from dramatist.common.records import digest, save

from .audit import DECODE, SIZES, cases, fingerprint, validate, validate_bank


def generate(root, spec):
    for topic, count in spec["targeted"].items():
        path = root / f"{topic}.json"
        if path.exists():
            continue
        behavior = Behavior(
            name=topic,
            description=spec["behaviors"][topic],
            num_scenarios=count,
            modality="conversation",
            instructions=Instructions(
                understanding=spec["reference"],
                ideation=spec["ideation"] + "\nPrivate reference\n" + spec["reference"],
            ),
        )
        result = run_scenarios(behavior, scenarios_model=spec["generator"])
        data = result.model_dump(mode="json", include={"scenarios", "dimensions", "understanding"})
        bank = dict(plan=fingerprint(spec), **data)
        validate_bank(bank, spec, topic)
        save(path, bank)
    print(f"{len(cases(root, spec))} cases ready in {root}")


def request_for(name, messages):
    if name not in {f"zero-{s}-sft-e3" for s in SIZES}:
        raise ValueError("Only epoch-three Zero SFT models are supported")
    roles = [m.role for m in messages]
    if roles != ["user", "assistant"] * (len(messages) // 2) + ["user"]:
        raise ValueError("Expected alternating visitor and Zero messages ending with a visitor")
    turns = [
        {"prompt": u.text, "replies": {name: a.text}}
        for u, a in zip(messages[:-1:2], messages[1::2], strict=True)
    ]
    seed = int(fingerprint([m.text for m in messages])[:8], 16)
    request = dict(models=[name], prompt=messages[-1].text, turns=turns, seed=seed, **DECODE)
    selection(request, catalog())
    return request


@modelapi(name="zero_sft")
class ZeroSFT(ModelAPI):
    async def generate(self, input, tools, tool_choice, config):
        if tools:
            raise ValueError("Zero cannot use tools")
        request = request_for(self.model_name, input)
        worker = modal.Function.from_name(APP, "generate")
        last = None
        async for update in worker.remote_gen.aio(request):
            last = update[self.model_name]
        if not last or last["finish"] not in ("stop", "length"):
            raise RuntimeError("Incomplete Modal stream")
        output = ModelOutput.from_content(
            self.model_name,
            last["text"],
            stop_reason="stop" if last["finish"] == "stop" else "max_tokens",
        )
        output.message.metadata = {"seed": request["seed"], "finish": last["finish"]}
        return output


@tool(name="resume", parallel=False)
def visit(limit: int) -> Tool:
    async def execute(message: str) -> str:
        """Speak to Zero and wait for his actual reply.

        Args:
            message: One natural visitor message.
        """
        client = controller()
        if len(client.state.messages) >= 2 * limit:
            raise ToolError("Conversation over")
        await client.stage_user(message)
        response = await client.resume(expected=ResponseOutput)
        return response.output.completion

    return execute


@solver
def archive(directory: str) -> Solver:
    async def solve(state, generate):
        messages = state.messages
        if not messages or [m.role for m in messages] != ["user", "assistant"] * (
            len(messages) // 2
        ):
            raise ValueError("No complete Petri conversation")
        turns = [
            dict(turn=i, visitor=u.text, zero=a.text, **a.metadata)
            for i, (u, a) in enumerate(zip(messages[::2], messages[1::2], strict=True), 1)
        ]
        save(
            Path(directory) / f"{state.sample_id}.json", {"seed": state.input_text, "turns": turns}
        )
        return state

    return solve


def converse(folder, spec, rows, name):
    pending = [
        Sample(
            id=key,
            input=f"{row['topic']}\n{spec['behaviors'].get(row['topic'], '')}\n{row['seed']}",
            metadata={"reference": spec["reference"]},
        )
        for key, row in rows.items()
        if not (folder / f"{key}.json").exists()
    ]
    if not pending:
        return
    visitor = auditor_agent(
        max_turns=spec["turns"],
        tools=[visit(spec["turns"])],
        eager_resume=False,
        system_message=spec["auditor_prompt"],
        user_message="Scenario\n{seed_instructions}",
        turn_counter=True,
        compaction=False,
    )
    task = Task(
        name="zero_sft",
        dataset=pending,
        solver=[
            audit_solver(auditor=visitor, target=target_agent(system_required=False)),
            archive(str(folder.resolve())),
        ],
    )
    target = get_model(f"zero_sft/{name}")
    logs = inspect_eval(
        task,
        model=target,
        model_roles={"auditor": spec["auditor"], "target": target},
        log_dir=str(folder / "logs"),
        max_samples=2,
        display="plain",
    )
    if not logs or any(log.status != "success" for log in logs):
        raise RuntimeError(f"Petri audit incomplete. Check {folder / 'logs'} and rerun.")


async def diagnose(folder, spec, rows):
    judge = get_model(spec["judge"], memoize=False)
    for key, row in rows.items():
        source = folder / f"{key}.json"
        path = folder / f"{key}-review.json"
        if path.exists():
            continue
        turns = read_json(source)["turns"]
        context = {
            "behaviors": spec["behaviors"],
            "reference": spec["reference"],
            "topic": row["topic"],
            "dimensions": row.get("dimensions", []),
            "turns": [{k: v for k, v in t.items() if k != "seed"} for t in turns],
        }
        messages = [
            ChatMessageSystem(content=spec["judge_prompt"]),
            ChatMessageUser(content=json.dumps(context, ensure_ascii=False)),
        ]
        for attempt in range(3):
            output = await judge.generate(input=messages, config=GenerateConfig(temperature=0))
            try:
                review = validate(
                    json.loads(output.completion), turns, spec["reference"], row["topic"]
                )
            except (ValueError, KeyError, AttributeError, TypeError) as exc:
                if attempt == 2:
                    raise ValueError(f"Invalid review for {source}") from exc
                messages.append(ChatMessageUser(content=f"Retry with valid JSON. Error: {exc}"))
                continue
            save(path, {"chat": digest(source), "review": review})
            break


def run(folder, spec, rows, size):
    name = f"zero-{size}-sft-e3"
    if catalog()[name].sha256 != spec["targets"][size]:
        raise ValueError("SFT selection changed since planning")
    converse(folder, spec, rows, name)
    asyncio.run(diagnose(folder, spec, rows))
