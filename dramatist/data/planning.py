import random
from dataclasses import asdict, replace
from importlib.metadata import version

from dramatist.common.profiles import config, profiles, provenance, read_json
from dramatist.simulation import environment, partner
from dramatist.simulation.character import CharacterSimulator
from dramatist.simulation.extensions import entrypoint

SETTINGS = config("generation/default")
PARTNER_MODELS = SETTINGS["partner_models"]
CHARACTER_MODELS = SETTINGS["character_models"]
SAMPLING = SETTINGS["sampling"]


def draw(index, seed, pool, partner_model=None, character_model=None, profile=partner.DEFAULT):
    rng = random.Random(f"{seed}/{index}")

    def teacher(models):
        return rng.choices(list(models), weights=list(models.values()))[0]

    # Draw both even with overrides so changing one model never changes the other.
    partner_draw, character_draw = teacher(PARTNER_MODELS), teacher(CHARACTER_MODELS)
    return {
        "id": index,
        "partner_model": partner_model or partner_draw,
        "character_model": character_model or character_draw,
        "character_seed": rng.getrandbits(64),
        "exchanges": rng.randint(*SETTINGS["exchanges"]),
        **partner.sample(rng, pool, profile),
    }


def plan(args, config):
    character, folder = profiles(args)
    # Validate the mandatory graph and render the template before any downloads or calls.
    preview = CharacterSimulator(character, replace(config, keywords_only=True))
    preview.step(preview.initialize(args.seed), "Preview")
    manifest = {
        "seed": args.seed,
        "character_url": args.character_url,
        "sampling": SAMPLING,
        "character_config": asdict(config),
        **provenance(character, folder),
    }
    harness = entrypoint(character, "harness")
    if harness:
        manifest["harness"] = harness.relative_to(character).as_posix()
        manifest["pydantic_ai"] = version("pydantic-ai-slim")
    settings = read_json(folder / "partner.json")
    kind = settings.get("type", "persona")
    if kind == "environment":
        manifest["cases"] = environment.cases(args, folder, settings, CHARACTER_MODELS)
        return manifest
    if kind != "persona":
        raise ValueError(f"Unknown Partner type {kind}")
    profile = partner.Profile(folder)
    pool = partner.training_pool(args.personas, args.seed, args.eval_seed, profile)
    cases = [
        draw(i, args.seed, pool, args.partner, args.character_model, profile)
        for i in range(args.conversations)
    ]
    return {
        **manifest,
        "eval_seed": args.eval_seed,
        "pool_size": len(pool),
        "partner_url": args.partner_url,
        "prompts": [profile.articulate, profile.system, profile.start, profile.bare_start],
        "cases": cases,
    }
