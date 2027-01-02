"""Pinned AllenAI Olmicro base checkpoints and SHA-256 digests."""

from pathlib import Path
from typing import NamedTuple

from dramatist.common.records import digest


class Checkpoint(NamedTuple):
    revision: str
    config: str
    weights: str


MODELS = {
    "275m": Checkpoint(
        "04437a6ce781aa9fbd3063f74d372cf7e1999c06",
        "1900e8c4d0650adc1a522f3f1267f33dc3bab0c1dd3bd35e8d8e967861593b45",
        "bb77306893c698ce69e17d66c6eb855da8766147bf6ecff74f2b5afdbe31ff9d",
    ),
    "450m": Checkpoint(
        "24b0186980af347b9bad0ffc5b43363fef50892b",
        "6f5c395d251680423ae7fa577fb6019e8fe7ef59e7c8dcf98ab7c68dfcbac67f",
        "31dffca23a3a9c1d260f966943feef888b131919e9364d0cf3cf9a0e8fe78674",
    ),
    "810m": Checkpoint(
        "20b0f7e2f60945e1c301a59587f093e934395854",
        "588ab87f890ba6fbea75be49734bf65943ae2b32d2dae0a8d4ba038135ff4c68",
        "1db8f46856b6d6caaea68e2b4b278c8118100cc98977ad6f70a0471a1ecd3b83",
    ),
    "1.4b": Checkpoint(
        "fa0993b51e6b1d0152332f4988edb7ddf9c66aeb",
        "9a7c16ad813a2569a48ec7c5914c59126cc082c1e032a3029f46eb6159d75111",
        "4be36b5459eb8a0348f6ebf0536ec85854bee29f8fbd1cd74f021bd178305310",
    ),
    "2.7b": Checkpoint(
        "7a7826f1f95306b8e8f11da69a4ae6905dceab89",
        "5945b9c4e4ce239790f21ca05e4479ad1407caf9383274c501fa1a40ced47d67",
        "fea6c5fff8fa33771978cdc47eab87f0e2b8f28c284734dde29f5dbdb65ad64a",
    ),
}


def model_reference(size):
    return f"allenai/olmicro-{size}-base", MODELS[size].revision


BASE, REVISION = model_reference("275m")


def reference_hashes(size):
    return {
        "configuration_olmicro.py": "c02d1b5b3c9981464e3e35fe146f297cbf43be3c5406fa7858d645e648bac966",
        "modeling_olmicro.py": "52ca5783cbb2e2d0889dc0b09ab3629d83df81fb70b0f0da3d207f28112a06b1",
        "config.json": MODELS[size].config,
        "model.safetensors": MODELS[size].weights,
    }


def verify_reference(path, size):
    for name, expected in reference_hashes(size).items():
        if digest(path / name) != expected:
            raise ValueError(f"Unexpected reference file {name}")


ONE_TOKENIZER = "18e309ad7f9c60037eaf26aca401a96128187cad2bdfa01a508dca7526bf6300"


def one_tokenizer(path=None, *, offline=False):
    from tokenizers import Tokenizer

    if not path:
        from huggingface_hub import hf_hub_download

        path = Path(
            hf_hub_download(
                BASE, "tokenizer.json", revision=REVISION, local_files_only=offline, token=False
            )
        )
    if digest(path) != ONE_TOKENIZER:
        raise ValueError("Unexpected Olmicro tokenizer")
    return Tokenizer.from_file(str(path))
