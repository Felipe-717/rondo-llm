"""Acquire a bounded, reproducible text sample into JSONL for scripts/prepare_data.py.

Source card checked on 2026-11-22: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
(license metadata "odc-by"; columns include "text" and "id"; config "sample-10BT" listed
with about 9.67M rows). Common Crawl terms also apply; see docs/DATA_ACQUISITION.md.

Dry-run is the default: the plan is printed and nothing is opened or written. Only
``--download`` opens the stream (the ``datasets`` package is imported lazily and is not
installed by this script). Output: ``train.jsonl`` and ``validation.jsonl`` with one JSON
object per line holding ``id`` and ``text``, plus ``acquisition_manifest.json`` (no text).
Pass the two JSONL files to prepare_data.py with ``--train-input`` and ``--validation-input``.
"""

import argparse
import hashlib
import itertools
import json
import os
import re
import sys
import tempfile
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rondo.progress import Ticker, emit, progress_line

SCRIPT_VERSION = "1"
SPLIT_SALT = "acquire-data-v1"
DEFAULT_REPO = "HuggingFaceFW/fineweb-edu"
DEFAULT_CONFIG = "sample-10BT"
LICENSE = "ODC-By-1.0 (dataset card metadata: odc-by); Common Crawl terms also apply"
TRAIN_NAME = "train.jsonl"
VALIDATION_NAME = "validation.jsonl"
MANIFEST_NAME = "acquisition_manifest.json"
OUTPUT_NAMES = (TRAIN_NAME, VALIDATION_NAME, MANIFEST_NAME)
_SHA_RE = re.compile(r"[0-9a-f]{40}")


def normalize_text(text):
    """NFC-normalize and collapse whitespace; used only for the duplicate hash."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def text_hash(text):
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def assign_split(doc_id, validation_fraction):
    """Stable document-level split from the document id, independent of stream order."""
    key = f"{SPLIT_SALT}:{doc_id}".encode("utf-8")
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64
    return "validation" if bucket < validation_fraction else "train"


def _file_info(path, documents):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return {"bytes": Path(path).stat().st_size, "sha256": digest.hexdigest(), "documents": documents}


def acquire(rows, output_dir, *, validation_fraction, max_documents, max_bytes, arguments, repo, config, revision,
            license_text=LICENSE, synthesize_ids=False, exclude_hashes=()):
    """Write train/validation JSONL and the manifest atomically; returns the manifest.

    ``rows`` is any iterable of mappings with ``id`` and ``text``. ``max_documents`` caps
    rows read from the source; ``max_bytes`` caps UTF-8 bytes of written text (strict).
    ``synthesize_ids`` names rows ``row-<n>`` by stream order for sources without ``id``;
    that is stable only for a pinned revision. ``exclude_hashes`` (``text_hash`` values,
    e.g. from sources acquired earlier) are skipped and counted as duplicates.
    """
    output_dir = Path(output_dir)
    counts = {"rows_read": 0, "invalid": 0, "duplicates": 0, "written": {"train": 0, "validation": 0}}
    written_bytes = {"train": 0, "validation": 0}
    seen = set(exclude_hashes)
    ticker, t0 = Ticker(10.0), time.monotonic()
    source = rows if max_documents is None else itertools.islice(rows, max_documents)
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_paths = {}
    handles = {}
    try:
        for name in (TRAIN_NAME, VALIDATION_NAME):
            fd, temp = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=output_dir)
            temp_paths[name] = Path(temp)
            handles[name] = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
        for row in source:
            counts["rows_read"] += 1
            doc_id = row.get("id") if isinstance(row, dict) else None
            if synthesize_ids and isinstance(row, dict):
                doc_id = f"row-{counts['rows_read']}"
            text = row.get("text") if isinstance(row, dict) else None
            if not isinstance(doc_id, str) or not doc_id or not isinstance(text, str) or not normalize_text(text):
                counts["invalid"] += 1
                continue
            digest = text_hash(text)
            if digest in seen:
                counts["duplicates"] += 1
                continue
            size = len(text.encode("utf-8"))
            split = assign_split(doc_id, validation_fraction)
            if max_bytes is not None and sum(written_bytes.values()) + size > max_bytes:
                break
            try:
                line = json.dumps({"id": doc_id, "text": text}, ensure_ascii=False, separators=(",", ":"))
                handles[TRAIN_NAME if split == "train" else VALIDATION_NAME].write(line + "\n")
            except UnicodeEncodeError:
                counts["invalid"] += 1
                continue
            seen.add(digest)
            written_bytes[split] += size
            counts["written"][split] += 1
            if ticker.due():
                done, total = (sum(written_bytes.values()), max_bytes) if max_bytes else (counts["rows_read"], max_documents)
                emit(progress_line("acquire", done, total, time.monotonic() - t0,
                                   f"{counts['rows_read']:,} rows | {sum(written_bytes.values()) / 1e6:,.1f} MB written"))
        for handle in handles.values():
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
        files = {
            TRAIN_NAME: _file_info(temp_paths[TRAIN_NAME], counts["written"]["train"]),
            VALIDATION_NAME: _file_info(temp_paths[VALIDATION_NAME], counts["written"]["validation"]),
        }
        manifest = {
            "manifest_version": 1,
            "script_version": SCRIPT_VERSION,
            "acquired_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "repo": repo,
            "config": config,
            "revision": revision,
            "license": license_text,
            "provenance_note": (
                "Text acquired from the pinned Hugging Face revision for research pretraining only; "
                "verify the intended use against the dataset and Common Crawl terms before training."
            ),
            "split": {"strategy": "sha256-id-v1", "salt": SPLIT_SALT, "validation_fraction": validation_fraction},
            "dedup": {"strategy": "sha256 of NFC text with collapsed whitespace", "scope": "global, before split"},
            "caps": {"max_documents": max_documents, "max_bytes": max_bytes},
            "arguments": arguments,
            "counts": counts,
            "bytes_of_text": written_bytes,
            "files": files,
        }
        temp_paths[MANIFEST_NAME] = output_dir / f".{MANIFEST_NAME}.tmp"
        with temp_paths[MANIFEST_NAME].open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(manifest, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
        for name in (TRAIN_NAME, VALIDATION_NAME, MANIFEST_NAME):
            os.replace(temp_paths[name], output_dir / name)
    except BaseException:
        for handle in handles.values():
            if not handle.closed:
                handle.close()
        for path in temp_paths.values():
            path.unlink(missing_ok=True)
        raise
    return manifest


def open_stream(repo, config, revision):
    """Open the pinned revision in streaming mode; imports ``datasets`` only when called."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("--download needs the 'datasets' package installed; this script does not install it") from exc
    return load_dataset(repo, config, split="train", streaming=True, revision=revision)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face dataset repo id")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="dataset config name")
    parser.add_argument("--revision", required=True, help="full 40-character lowercase commit SHA (branches are rejected)")
    parser.add_argument("--output-dir", type=Path, required=True, help="output directory (created if missing)")
    parser.add_argument("--max-documents", type=int, help="cap on source rows read")
    parser.add_argument("--max-bytes", type=int, help="cap on UTF-8 bytes of written text")
    parser.add_argument("--validation-fraction", type=float, default=0.005, help="share of documents routed to validation")
    parser.add_argument("--overwrite", action="store_true", help="replace existing outputs in the output directory")
    parser.add_argument("--license", dest="license_text", default=LICENSE,
                        help="license string recorded in the manifest; default is FineWeb-Edu's, set it for other repos")
    parser.add_argument("--synthesize-ids", action="store_true",
                        help="name rows row-<n> by stream order when the source has no id column (e.g. Cosmopedia)")
    parser.add_argument("--download", action="store_true", help="open the stream and write files (default: dry-run)")
    return parser


def validate_args(args):
    if not _SHA_RE.fullmatch(args.revision):
        raise ValueError("--revision must be a full 40-character lowercase commit SHA; branch or tag names are rejected")
    if args.max_documents is None and args.max_bytes is None:
        raise ValueError("set --max-documents and/or --max-bytes; an unbounded download is refused")
    if args.max_documents is not None and args.max_documents <= 0:
        raise ValueError("--max-documents must be a positive integer")
    if args.max_bytes is not None and args.max_bytes <= 0:
        raise ValueError("--max-bytes must be a positive integer")
    if not 0 < args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be between 0 and 1")
    existing = [name for name in OUTPUT_NAMES if (args.output_dir / name).exists()]
    if existing and not args.overwrite:
        raise ValueError(f"outputs already exist in {args.output_dir}: {', '.join(existing)}; pass --overwrite to replace them")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    print(f"repo={args.repo} config={args.config} revision={args.revision}")
    print(f"license={args.license_text}")
    print(f"max_documents={args.max_documents} max_bytes={args.max_bytes} validation_fraction={args.validation_fraction}")
    print(f"outputs: {', '.join(str(args.output_dir / name) for name in OUTPUT_NAMES)}")
    if not args.download:
        print("dry-run: nothing opened or written. Re-run with --download after user approval.")
        return 0

    arguments = {
        "repo": args.repo, "config": args.config, "revision": args.revision,
        "max_documents": args.max_documents, "max_bytes": args.max_bytes,
        "validation_fraction": args.validation_fraction, "overwrite": args.overwrite,
        "license": args.license_text, "synthesize_ids": args.synthesize_ids,
    }
    try:
        rows = open_stream(args.repo, args.config, args.revision)
        manifest = acquire(
            rows, args.output_dir,
            validation_fraction=args.validation_fraction,
            max_documents=args.max_documents, max_bytes=args.max_bytes,
            arguments=arguments, repo=args.repo, config=args.config, revision=args.revision,
            license_text=args.license_text, synthesize_ids=args.synthesize_ids,
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    counts = manifest["counts"]
    print(f"rows_read={counts['rows_read']} invalid={counts['invalid']} duplicates={counts['duplicates']}")
    print(f"written train={counts['written']['train']} validation={counts['written']['validation']}")
    print(f"manifest={args.output_dir / MANIFEST_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
