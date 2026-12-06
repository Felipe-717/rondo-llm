"""Build the Colab upload archive: code, configs, prepared data and the pinned tokenizer cache.

Run from the repository root: python scripts/package_colab.py [--output dist/rondo-llm.zip]
The tokenizer is read through the blob ids in its cached tree listing, not through the snapshot
symlinks, which do not resolve on Windows. Each file is checked against its size and git blob id
before it is written to the archive as a real file.
"""

import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rondo.data import TOKENIZER_NAME, TOKENIZER_REVISION, validate_dataset


ROOT = Path(__file__).resolve().parents[1]
CODE_DIRS = ("configs", "notebooks", "rondo", "scripts", "tests")
CODE_FILES = ("requirements-torch29.txt",)
DATA_DIR = "data/fineweb-edu-50mb-prepared"
HF_CACHE = "data/hf-home"
ARCHIVE_HF_HOME = "hf-home"
TOKENIZER_FILES = (
    "config.json", "merges.txt", "special_tokens_map.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.json",
)
EXCLUDED_PARTS = frozenset({"__pycache__", ".pytest_cache", ".triton-cache", ".local-deps", "runs", "tmp", "dist"})


def _is_excluded(relative):
    return any(part in EXCLUDED_PARTS or part.startswith(".venv") or part.endswith(".pyc")
               for part in relative.parts)


def _files_under(root, directory):
    base = root / directory
    if not base.is_dir():
        raise FileNotFoundError(f"missing project directory: {base}")
    for path in sorted(base.rglob("*")):
        relative = path.relative_to(root)
        if path.is_file() and not _is_excluded(relative):
            yield relative.as_posix(), path


def project_files(root):
    """Yield (archive name, source path) for code, configs, requirements and the prepared dataset."""
    for directory in CODE_DIRS:
        yield from _files_under(root, directory)
    for name in CODE_FILES:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"missing project file: {path}")
        yield name, path
    yield from _files_under(root, DATA_DIR)


def _git_blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def tokenizer_files(root):
    """Return {archive name: bytes} for the pinned tokenizer, verified against its cached tree listing."""
    repo_dir = Path(root) / HF_CACHE / "hub" / ("models--" + TOKENIZER_NAME.replace("/", "--"))
    listing = json.loads((repo_dir / "trees" / f"{TOKENIZER_REVISION}.json").read_text(encoding="utf-8"))
    entries = listing["files"]
    files = {}
    for name in TOKENIZER_FILES:
        if name not in entries:
            raise ValueError(f"tokenizer tree listing has no entry for {name}")
        blob_id = entries[name]["blob_id"]
        data = (repo_dir / "blobs" / blob_id).read_bytes()
        if len(data) != entries[name]["size"] or _git_blob_id(data) != blob_id:
            raise ValueError(f"tokenizer file {name} does not match blob {blob_id}")
        files[f"{ARCHIVE_HF_HOME}/hub/{repo_dir.name}/snapshots/{TOKENIZER_REVISION}/{name}"] = data
    return files


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_archive(root, output):
    """Write the archive atomically and return (entry count, sha256 hex, byte size)."""
    root, output = Path(root), Path(output)
    validate_dataset(root / DATA_DIR)
    tokenizer = tokenizer_files(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".tmp")
    count = 0
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in project_files(root):
            archive.write(path, name)
            count += 1
        for name, data in tokenizer.items():
            archive.writestr(name, data)
            count += 1
    with zipfile.ZipFile(temp) as archive:
        if archive.testzip() is not None:
            raise ValueError("archive failed its CRC check")
    os.replace(temp, output)
    return count, _sha256(output), output.stat().st_size


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "rondo-llm.zip")
    args = parser.parse_args(argv)
    count, digest, size = build_archive(ROOT, args.output)
    print(f"archive={args.output.resolve()} entries={count} bytes={size}")
    print(f"sha256={digest}")
    print("dataset manifest and shards verified; tokenizer files verified against blob ids")


if __name__ == "__main__":
    main()
