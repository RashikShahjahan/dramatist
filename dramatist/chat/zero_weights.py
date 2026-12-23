"""Inspect the seven Zero exports offline, or explicitly stage them for inference."""

import argparse
from pathlib import Path

from .zero import EXPORTS, VOLUME, verify


def resolve(runs, *, download=False):
    files = {}
    for name, spec in EXPORTS.items():
        missing = []
        for filename, digest in spec.hashes().items():
            path = runs / spec.path / filename
            if not path.is_file():
                if not spec.revision:
                    raise FileNotFoundError(f"Required local export file missing: {path}")
                if not download:
                    missing.append(filename)
                    continue
                from huggingface_hub import hf_hub_download

                path = Path(
                    hf_hub_download(
                        f"Rashik24/dramatist-zero-{spec.size}",
                        spec.prefix + filename,
                        revision=spec.revision,
                        token=True,
                    )
                )
            verify(path, digest)
            files[f"/{name}/{filename}"] = path
        status = f"needs archive for {', '.join(missing)}" if missing else "verified"
        print(f"{name} · {status}", flush=True)
    return files


def link_local(files, destination):
    # Reuse verified files in runs/ or the Hub cache without copying multi-GB weights.
    destination.mkdir(parents=True, exist_ok=False)
    for name, spec in EXPORTS.items():
        folder = destination / spec.path
        folder.mkdir(parents=True)
        for filename in spec.hashes():
            (folder / filename).symlink_to(files[f"/{name}/{filename}"].absolute())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--local-dir",
        type=Path,
        help="Fetch missing archive files and link all seven exports in a new folder",
    )
    mode.add_argument(
        "--upload",
        action="store_true",
        help="Fetch missing archive files and upload verified exports to Modal",
    )
    args = parser.parse_args()
    if args.local_dir and args.local_dir.exists():
        parser.error("Use a new folder for --local-dir")
    files = resolve(args.runs, download=args.upload or args.local_dir is not None)
    if args.local_dir:
        link_local(files, args.local_dir)
        print(f"Local catalog ready. Run dramatist playground --runs {args.local_dir}")
        return
    if not args.upload:
        print("Offline inventory complete. No files transferred.")
        return

    import modal

    # Never upload a whole run, training state, or a Hugging Face credential.
    volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
    with volume.batch_upload() as batch:
        for destination, path in files.items():
            batch.put_file(path, destination)
    print(f"Staged {len(EXPORTS)} models on {VOLUME}")


if __name__ == "__main__":
    main()
