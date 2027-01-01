"""Shared invocation for isolated, single-turn generation."""

SOL = "gpt-6.2-sol"
EFFORT = "low"


def worker_command(model, output, *, schema=None, live_search=False):
    args = [
        "codex",
        "exec",
        "--model",
        model,
        "--ephemeral",
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
        "--ignore-user-config",
        "--disable",
        "apps",
        "--disable",
        "shell_tool",
        "-c",
        'web_search="live"' if live_search else 'web_search="disabled"',
        "-c",
        f'model_reasoning_effort="{EFFORT}"',
    ]
    if live_search:
        args.append("--json")
    if schema is not None:
        args.extend(["--output-schema", str(schema)])
    return [*args, "--output-last-message", str(output), "-"]
