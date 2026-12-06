"""Tokenize already-materialized local JSONL documents; no datasets are fetched."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rondo.data import prepare_jsonl


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare local JSONL with one non-empty 'text' field per line. "
            "This does not fetch Hugging Face datasets or blob_id content."
        )
    )
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--input", type=Path, help="JSONL input to split deterministically by document")
    inputs.add_argument("--train-input", type=Path, help="explicit training JSONL input (requires --validation-input)")
    parser.add_argument("--validation-input", type=Path, help="explicit validation JSONL input")
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--shard-documents", type=int, default=1024)
    parser.add_argument("--source-name", help="optional source or subset name for manifest provenance")
    parser.add_argument("--source-revision", help="optional source revision for manifest provenance")
    parser.add_argument("--source-license", help="optional source license for manifest provenance")
    args = parser.parse_args()

    if args.input is None and (args.train_input is None or args.validation_input is None):
        parser.error("provide --input or both --train-input and --validation-input")
    if args.input is not None and args.validation_input is not None:
        parser.error("--validation-input can only be used with --train-input")
    provenance = {
        "name": args.source_name,
        "revision": args.source_revision,
        "license": args.source_license,
    }
    try:
        manifest = prepare_jsonl(
            args.output,
            input_path=args.input,
            train_input=args.train_input,
            validation_input=args.validation_input,
            seed=args.seed,
            validation_fraction=args.validation_fraction,
            shard_documents=args.shard_documents,
            source_provenance=provenance,
        )
    except (FileNotFoundError, FileExistsError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    for split, info in manifest["splits"].items():
        print(f"{split}: documents={info['documents']} tokens={info['tokens']} shards={len(info['shards'])}")
    print(f"manifest={args.output / 'manifest.json'}")


if __name__ == "__main__":
    main()
