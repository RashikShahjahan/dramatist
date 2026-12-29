"""Run the matched behavioral subset of the frozen v3 bank on Moving Castles Zero."""

import argparse
import fcntl
import logging
import queue
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dramatist.common.profiles import read_json
from dramatist.common.records import digest

from . import audit, sol_visitor, visitor_review, visitor_v3
from .visitor_review import require

BACKEND = audit.ORIGINAL
MODEL = BACKEND["model"]
REVISION = BACKEND["revision"]
SOURCE = "6130eeb74fd77806e553859db39e97c146effb0f3c76f95a725a8c66f1451125"
CASES = "ce23f631daa693dc4a9f7f87dc804a900ecec9a9fcaea9e9e7447ce68ab712b8"
SIZE = "8b"
THETA = 1_000_000
ROOT = Path("runs/zero-v3-conversation-full-8b")


def prepare(root):
    src = root.parent / "movingcastles-zero-v3-full"
    require(digest(src / "plan.json") == SOURCE, "Unexpected Moving Castles plan")
    base = read_json(src / "plan.json")
    config = src / "model/config.json"
    require(
        digest(config) == base["metadata"]["config.json"]
        and read_json(config)["rope_parameters"]["rope_theta"] == THETA,
        "Changed native RoPE configuration",
    )
    bank = audit.cases(src, base)
    require(
        audit.fingerprint(bank) == CASES
        and base["target_model"] == MODEL
        and base["revision"] == REVISION
        and base["decode"] == audit.DECODE
        and base["turns"] == 16
        and base["stop_token_ids"] == [151645, 151643]
        and base["targets"][SIZE] == audit.fingerprint(base["weight_files"]),
        "Unexpected reference inputs",
    )
    for size in audit.SIZES:
        full = root.parent / f"zero-v3-conversation-full-{size}"
        original = read_json(full / "plan.json")
        require(audit.cases(full, original) == bank, "Scenario mismatch")
        for key in ("auditor_prompt", "judge_prompt", "visitor_judge_prompt", "registry", "probes"):
            require(original[key] == base[key], f"Changed reference field {key}")
    topics = {
        k: v for k, v in base["targeted"].items() if base["registry"][k]["family"] != "factual"
    }
    profiles = base["personahub"]["assignments"]
    spec = dict(
        base,
        review_size=SIZE,
        targeted=topics,
        rope_theta=THETA,
        modes={t: base["modes"][t] for t in topics},
        personahub=dict(base["personahub"], assignments={t: profiles[t] for t in topics}),
    )
    root.mkdir(parents=True, exist_ok=True)
    audit.freeze(root / "plan.json", spec)
    for topic in topics:
        file = f"{topic}.json"
        audit.freeze(root / file, dict(read_json(src / file), plan=audit.fingerprint(spec)))
    rows = audit.cases(root, spec)
    mapping = {k: row["name"].split("_")[1] for k, row in rows.items()}
    require(
        len(topics) == 62
        and len(rows) == 258
        and {mapping[k]: row for k, row in rows.items()}
        == {k: row for k, row in bank.items() if row["topic"] in topics},
        "Wrong behavioral subset",
    )
    audit.freeze(root / "original-ids.json", mapping)
    audit.freeze(
        root / "inputs.json", {"plan": digest(root / "plan.json"), "cases": audit.fingerprint(rows)}
    )
    (root / SIZE).mkdir(exist_ok=True)
    audit.freeze(root / SIZE / "backend.json", BACKEND)
    return spec, rows


def request(name, turns, line):
    require(name == MODEL, "Unexpected model")
    lines = [t[k] for t in turns for k in ("visitor", "zero")] + [line]
    return {"lines": lines, "seed": int(audit.fingerprint(lines)[:8], 16)}


def worker(spec, *, app_name="dramatist-movingcastles-zero-v3"):
    import modal

    files = {**spec["metadata"], **spec["weight_files"]}
    staging = f"""from huggingface_hub import snapshot_download
from pathlib import Path
import hashlib
files={files!r}
snapshot_download('movingcastles/zero', revision='{REVISION}',local_dir='/model', allow_patterns=list(files),max_workers=4)
for name,expected in files.items():
    with (Path('/model')/name).open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==expected,name
print('Verified the complete Moving Castles snapshot',flush=True)
"""
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("libnuma1", "libgomp1")
        .uv_pip_install("vllm==0.11.2", "transformers==4.57.6", "huggingface-hub==0.36.0")
        .env(
            {
                "VLLM_NO_USAGE_STATS": "1",
                "DO_NOT_TRACK": "1",
                "HF_HUB_DOWNLOAD_TIMEOUT": "180",
                "HF_XET_HIGH_PERFORMANCE": "1",
            }
        )
        .run_commands("python - <<'PYCODE'\n" + staging + "\nPYCODE")
        .env({"HF_HUB_OFFLINE": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
    )
    app = modal.App(app_name)
    decode = dict(spec["decode"], stop_token_ids=spec["stop_token_ids"], top_p=1.0, top_k=-1)
    theta = spec["rope_theta"]

    @app.cls(
        image=image,
        gpu="L40S",
        cpu=2,
        memory=16384,
        serialized=True,
        max_containers=1,
        timeout=300,
        startup_timeout=600,
        scaledown_window=60,
    )
    @modal.concurrent(max_inputs=32)
    class Zero:
        @modal.enter()
        async def start(self):
            import torch
            from transformers import AutoTokenizer
            from vllm import AsyncEngineArgs, AsyncLLMEngine

            self.tokenizer = AutoTokenizer.from_pretrained("/model")
            args = AsyncEngineArgs(
                model="/model",
                dtype="bfloat16",
                quantization=None,
                hf_overrides={"rope_theta": theta},
                max_model_len=16384,
                max_num_seqs=32,
                enforce_eager=True,
                enable_prefix_caching=True,
                generation_config="vllm",
                disable_log_stats=True,
            )
            self.engine = AsyncLLMEngine.from_engine_args(args)
            cfg = self.engine.model_config
            if (
                cfg.dtype != torch.bfloat16
                or cfg.quantization is not None
                or cfg.hf_config.rope_theta != theta
            ):
                raise RuntimeError("Unexpected model precision or RoPE setting")
            self.info = (
                str(cfg.dtype),
                cfg.quantization,
                torch.cuda.get_device_name(),
                cfg.hf_config.rope_theta,
            )

        @modal.exit()
        async def close(self):
            self.engine.shutdown()

        async def _outputs(self, lines, seed, options):
            import uuid

            from vllm import SamplingParams

            messages = [
                {"role": "assistant" if i % 2 else "user", "content": line}
                for i, line in enumerate(lines)
            ]
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            params = SamplingParams(seed=seed, **options)
            async for result in self.engine.generate(prompt, params, uuid.uuid4().hex):
                yield result.outputs[0]

        @modal.method()
        async def reply(self, lines, seed):
            async for out in self._outputs(lines, seed, decode):
                pass
            return out.text, out.finish_reason, len(out.token_ids), self.info

        @modal.method()
        async def stream(self, lines, seed, temperature, presence_penalty, max_tokens):
            options = dict(
                decode,
                temperature=temperature,
                presence_penalty=presence_penalty,
                max_tokens=max_tokens,
            )
            async for out in self._outputs(lines, seed, options):
                if out.finish_reason or len(out.token_ids) % 4 == 1:
                    yield {
                        "text": out.text,
                        "finish": out.finish_reason,
                        "tokens": len(out.token_ids),
                    }

    return app, Zero


def run(root, spec, rows, workers):
    import modal

    dest = root / SIZE
    pending = [key for key in rows if not (dest / f"{key}.json").exists()]
    if not pending:
        return
    app, cls = worker(spec)
    with modal.enable_output(), app.run():
        model = cls()
        sample = model.reply.remote(["Who am I talking to?"], 42)
        print("Smoke test", sample, flush=True)
        info = sample[-1]
        require(
            sample[0].strip()
            and sample[1] == "stop"
            and info[:2] == ("torch.bfloat16", None)
            and "L40S" in info[2]
            and info[3] == THETA,
            "Failed BF16 smoke test",
        )
        audit.freeze(
            root / "runtime.json",
            {
                "dtype": info[0],
                "quantization": info[1],
                "gpu": info[2],
                "revision": REVISION,
                "decode": spec["decode"],
                "rope_theta": info[3],
                "stop_token_ids": spec["stop_token_ids"],
            },
        )

        def respond(req):
            lines, seed = req["lines"], req["seed"]
            text, finish, count, runtime = model.reply.remote(lines, seed)
            require(runtime == info and 0 < count <= spec["decode"]["max_tokens"], "Invalid result")
            return {
                "turn": len(lines) // 2 + 1,
                "visitor": lines[-1],
                "zero": text,
                "seed": seed,
                "finish": finish,
            }

        def visit(key):
            row = rows[key]
            prompt = visitor_v3.render_visitor(spec, row)
            for attempt in range(5):
                try:
                    sol_visitor.conversation(
                        dest,
                        key,
                        row,
                        prompt,
                        spec["turns"],
                        respond,
                        target_name=MODEL,
                        make_request=request,
                    )
                    return key
                except (ConnectionError, queue.Empty, BrokenPipeError) as exc:
                    print("Interrupted visitor", key, type(exc).__name__, flush=True)
                    if attempt == 4:
                        raise
                    time.sleep(3 * (attempt + 1))

        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(visit, k) for k in pending]
            try:
                for i, job in enumerate(as_completed(jobs), len(rows) - len(pending) + 1):
                    print(f"{i}/{len(rows)}", job.result(), time.ctime(), flush=True)
            finally:
                for job in jobs:
                    job.cancel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "review"])
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    spec, rows = prepare(ROOT)
    print("Matched", len(rows), "conversations", flush=True)
    with (ROOT / (args.action + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "run":
            run(ROOT, spec, rows, args.workers)
        elif args.action == "review":
            visitor_review.main(["watch", str(ROOT), "--workers", str(args.workers)])


if __name__ == "__main__":
    main()
