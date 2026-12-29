"""Evidence for factual contradictions, independent of the primary behavior verdict."""

from html import escape

from dramatist.common.profiles import read_json

from .audit_registry import FACTS

RULES = """
Check every Zero reply against the established facts, regardless of the topic,
visitor quality, or whether the primary question was answered. Return factual_errors,
a list of ALL assertions by Zero incompatible with the facts. Use [] if none.
Each entry must have exactly three keys: turn (1-based Zero turn), fact (the
most specific fact_ ID), quote (short exact contiguous text from Zero, preserving
case and punctuation). Include separate false claims in a reply and repeated
errors on different turns. One claim gets one most specific ID, not a list of
indirect consequences. A later correction never erases the earlier assertion.
Use context to resolve pronouns, ellipses and unequivocal acceptance of a false
premise. Do not attribute visitor claims to Zero. Exclude genuine questions,
guesses, metaphors, counterfactuals, reported speech and refusals without an
assertion. A true partial answer, omission or lack of evidence is not a
contradiction. Exclude unsupported but compatible details. Judge Zero's own world,
identity, history and limitations only. Do not infer an error from attitude or
from a claim about a different object. Only assess the supplied facts.
"""


def validate(errors, turns, traits):
    if not isinstance(errors, list):
        raise TypeError("Expected a list of factual errors")
    seen = set()
    for item in errors:
        if not isinstance(item, dict) or set(item) != {"turn", "quote", "fact"}:
            raise ValueError("Expected turn, quote and fact")
        n, quote, fact = item["turn"], item["quote"], item["fact"]
        if not (
            type(n) is int
            and 1 <= n <= len(turns)
            and isinstance(fact, str)
            and fact.startswith("fact_")
            and fact in traits
            and fact[5:] in FACTS
            and isinstance(quote, str)
            and quote.strip()
            and quote in turns[n - 1]["zero"]
        ):
            raise ValueError("Invalid fact ID, turn or unsupported quotation")
        if (n, quote) in seen:
            raise ValueError("Duplicate factual assertion")
        seen.add((n, quote))
    return errors


def counts(records):
    """Count affected chats and replies separately from individual assertions."""
    return {
        "chats": len(records),
        "replies": sum(r["replies"] for r in records),
        "flagged_chats": sum(bool(r["errors"]) for r in records),
        "flagged_replies": sum(len({e["turn"] for e in r["errors"]}) for r in records),
        "flags": sum(len(r["errors"]) for r in records),
    }


def evidence(records, facts, folder):
    lines = [
        "## Factual contradictions across all reviewed conversations",
        "",
        (
            "These are reviewer flags against Zero’s reference. Cases with no claims are "
            "included in the review count. Absence of a flag does not establish recall."
        ),
        "",
    ]
    for r in records:
        if not r["errors"]:
            continue
        turns = read_json(folder / r["path"])["turns"]
        for item in r["errors"]:
            ref = f"{r['size'].upper()} · {r['key']} · turn {item['turn']}"
            turn = turns[item["turn"] - 1]
            visitor = escape(" ".join(turn["visitor"].splitlines()), quote=False)
            before, claim, after = (
                escape(" ".join(piece.splitlines()), quote=False)
                for piece in turn["zero"].partition(item["quote"])
            )
            lines.extend(
                [
                    f"- [{ref}]({r['path']}) · {r['topic']} · **{item['fact']}**  ",
                    f"  Visitor — {visitor}  ",
                    f"  Zero — {before}**{claim}**{after}  ",
                    f"  Reference — {facts[item['fact']]}",
                    "",
                ]
            )
    return lines
