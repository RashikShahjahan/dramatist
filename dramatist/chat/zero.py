"""Pinned Zero exports shared by the private Modal worker and playground."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from dramatist.chat.catalog import Variant
from dramatist.training.reference import reference_hashes

APP = "dramatist-zero-inference"
VOLUME = "dramatist-zero-weights-v1"
TOKENIZER = "18e309ad7f9c60037eaf26aca401a96128187cad2bdfa01a508dca7526bf6300"


@dataclass(frozen=True)
class Export:
    size: str
    stage: str
    detail: str
    path: str
    sha256: str
    revision: str = ""
    prefix: str = ""

    def hashes(self):
        return reference_hashes(self.size) | {
            "tokenizer.json": TOKENIZER,
            "model.safetensors": self.sha256,
        }

    def describe(self, name):
        model = Variant(None, self.stage, self.size.upper(), self.detail, "Modal")
        return model.describe() | {"id": name}


REV275 = "20795beb2dfd25feb4728d8f1dec94496d4c959e"
REV450 = "27ea2bf876e67dddbd7ec15e8c4935f1960f56c1"
EXPORTS = {
    "zero-275m-sft": Export(
        "275m",
        "sft",
        "Repaired · Epoch 1",
        "zero-repaired-sft/epoch-1",
        "ca4f0f7716819ea95172f6ced7798666cab9d86210928af6e71a7b1a74f90ba9",
        REV275,
        "sft/",
    ),
    "zero-275m-rl": Export(
        "275m",
        "rl",
        "Custom400 · Step 300",
        "zero-custom400-rl-300/step-300",
        "1e5950c306e2473e4254ead41a56b9d3c1bbb47304a60847bdb985145f4731ba",
        REV275,
    ),
    "zero-450m-sft": Export(
        "450m",
        "sft",
        "Repaired · Epoch 1",
        "zero-repaired-450m-lr-sweep/best/epoch-1",
        "d203d3393075ec3f7d8c07c7bbdce6f062fc9ac66d1320dedd49b9fbb2f939c9",
        REV450,
        "sft/",
    ),
    "zero-450m-rl": Export(
        "450m",
        "rl",
        "Fresh400 · Step 300",
        "zero-450m-fresh400-rl-300/step-300",
        "6566b8b07c0ffcd479e76e2df8c9343050c937182dc32f5b41e849d2326996cd",
        REV450,
    ),
    "zero-810m-sft-e1": Export(
        "810m",
        "sft",
        "Epoch 1",
        "zero-810m-sft/epoch-1",
        "87a1a64171dee6559a0dc977367e6fe206a4b3e4aa590a6233ae78cb330a2133",
        "3adafd110dd698b7002125289d9457f720ffa049",
    ),
    "zero-810m-sft-e2": Export(
        "810m",
        "sft",
        "Epoch 2",
        "zero-810m-sft-3ep/epoch-2",
        "bc262a2df742af9bee055825ef870a54b5a6fd22bf7dc1dfa559663e9911bf23",
        "75f28cd3d85331eeedef210e9c039c01331d45b0",
    ),
    "zero-810m-inkling-rl": Export(
        "810m",
        "rl",
        "Inkling · Step 300",
        "zero-810m-inkling/rl/step-300",
        "a684f6b3aaa61ad9d0fb0c02c15091593d58524fe4a38578adb2c32132b6a8cd",
    ),
}


def verify(path: Path, digest: str):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected file contents at {path}")
