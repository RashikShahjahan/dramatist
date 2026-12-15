"""Inspect the character simulator one turn at a time."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from dramatist.common.profiles import profile_args, resolve
from dramatist.simulation.character import CharacterSimulator, Config


def exchanges(args, transcript):
    if transcript is not None:
        messages = transcript["messages"]
        for i in range(0, len(messages), 2):
            user, *rest = messages[i : i + 2]
            if user["role"] != "user" or (rest and rest[0]["role"] != "assistant"):
                raise ValueError("Expected alternating user and assistant messages")
            yield user["content"], rest[0]["content"] if rest else None
    else:
        for message in args.messages or sys.stdin:
            if message.strip():
                yield message.strip(), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("messages", nargs="*", help="Partner turns, or one per line on stdin")
    profile_args(parser, partner=False)
    parser.add_argument(
        "--seed", type=int, help="Use the transcript's character seed or 60704 by default"
    )
    parser.add_argument("--config", type=Path, help="JSON object overriding Config defaults")
    parser.add_argument(
        "--show-config", action="store_true", help="Print resolved settings and exit"
    )
    parser.add_argument(
        "--keywords-only", action="store_true", help="Disable embeddings for a diagnostic run"
    )
    parser.add_argument(
        "--transcript", type=Path, help="Replay a JSON messages record and measure uptake"
    )
    parser.add_argument("--json", action="store_true", help="Write full traces as JSON lines")
    args = parser.parse_args()
    if args.messages and args.transcript:
        parser.error("Supply partner messages or --transcript")
    try:
        args.character = resolve("characters", args.character)
        config = Config.load(
            args.config, character=args.character, keywords_only=args.keywords_only
        )
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    if args.show_config:
        print(json.dumps(asdict(config), indent=2))
        return
    transcript = json.loads(args.transcript.read_text()) if args.transcript else None
    seed = args.seed
    if seed is None:
        seed = (transcript or {}).get("case", {}).get("character_seed", 60704)
    sim = CharacterSimulator(args.character, config)
    state = sim.initialize(seed)
    if args.json:
        print(json.dumps({"config": asdict(config), "initial_state": asdict(state)}))
    for message, reply in exchanges(args, transcript):
        turn = sim.step(state, message)
        state = turn.state
        uptake = sim.uptake(turn, reply) if reply is not None else None
        if args.json:
            print(json.dumps(dict(asdict(turn), uptake=uptake)), flush=True)
            continue
        print(f"\nTurn {state.turn}    {message}")
        print(
            f"Valence {state.valence:+.2f}    Arousal {state.arousal:+.2f}    "
            f"Words {turn.base_words} → {turn.target_words}"
        )
        print("Hot   ", " ".join(f"{n}={state.activation[n]:.2f}" for n in turn.hot))
        for walk in turn.walks:
            print("Walk  ", " → ".join(walk))
        if uptake is not None:
            print("Uptake", ", ".join(uptake))
        print("\n" + turn.system_prompt, flush=True)


if __name__ == "__main__":
    main()
