"""Local, document-preserving JSONL tokenization and shard access."""

import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path, PurePosixPath

from rondo.progress import Ticker, emit, progress_line


TOKENIZER_NAME = "HuggingFaceTB/SmolLM-135M"
TOKENIZER_REVISION = "741998987a281c7f2bdeb0cecb39ae57446e71df"
FORMAT_VERSION = 1
_SPLITS = ("train", "validation")


def load_local_tokenizer():
    """Load the pinned tokenizer from the local HF cache, without network access."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("install transformers to prepare tokenized data") from exc
    return AutoTokenizer.from_pretrained(
        TOKENIZER_NAME,
        revision=TOKENIZER_REVISION,
        local_files_only=True,
        trust_remote_code=False,
    )


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _document_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _token_ids(tokenizer, text, path, line_number):
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        ids = list(ids)
    except Exception as exc:
        raise ValueError(f"tokenization failed at {path}:{line_number}") from exc
    if not ids or any(type(token_id) is not int or token_id < 0 for token_id in ids):
        raise ValueError(f"tokenizer returned invalid or empty token IDs at {path}:{line_number}")
    return ids


def _provenance(value):
    fields = ("name", "revision", "license")
    if value is None:
        return {field: None for field in fields}
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError("source_provenance must contain name, revision, and license")
    if any(item is not None and (not isinstance(item, str) or not item.strip()) for item in value.values()):
        raise ValueError("source provenance values must be non-empty strings or null")
    return dict(value)


def prepare_jsonl(
    output_dir,
    *,
    input_path=None,
    train_input=None,
    validation_input=None,
    tokenizer=None,
    tokenizer_name=None,
    tokenizer_revision=None,
    seed=0,
    validation_fraction=0.05,
    shard_documents=1024,
    source_provenance=None,
):
    """Prepare local JSONL documents into un-packed tokenized JSONL shards.

    Each input line must be a JSON object with non-empty string ``text``.
    Documents and exact duplicates are retained; deterministic splitting assigns
    identical text to one split. Explicit train/validation inputs are checked for
    exact-text overlap. No source text is copied to the output.
    """
    output_dir = Path(output_dir)
    explicit = train_input is not None or validation_input is not None
    if explicit:
        if input_path is not None or train_input is None or validation_input is None:
            raise ValueError("provide either --input or both --train-input and --validation-input")
        input_paths = {"train": Path(train_input), "validation": Path(validation_input)}
        split_config = {"strategy": "explicit-inputs"}
    else:
        if input_path is None:
            raise ValueError("provide --input or both explicit split inputs")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        if not isinstance(validation_fraction, (int, float)) or not math.isfinite(validation_fraction):
            raise ValueError("validation_fraction must be finite")
        if not 0 < validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1")
        input_paths = {"source": Path(input_path)}
        split_config = {
            "strategy": "sha256-document-v1",
            "seed": seed,
            "validation_fraction": float(validation_fraction),
        }
    if type(shard_documents) is not int or shard_documents <= 0:
        raise ValueError("shard_documents must be a positive integer")

    for path in input_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    if output_dir.exists():
        raise FileExistsError(f"output already exists: {output_dir}")

    if tokenizer is None:
        if tokenizer_name is not None or tokenizer_revision is not None:
            raise ValueError("the built-in tokenizer identity is fixed")
        tokenizer = load_local_tokenizer()
        tokenizer_info = {
            "name": TOKENIZER_NAME,
            "revision": TOKENIZER_REVISION,
            "loader": "huggingface-local-only",
        }
    else:
        if not isinstance(tokenizer_name, str) or not tokenizer_name.strip():
            raise ValueError("injected tokenizers require tokenizer_name")
        if not isinstance(tokenizer_revision, str) or not tokenizer_revision.strip():
            raise ValueError("injected tokenizers require tokenizer_revision")
        tokenizer_info = {
            "name": tokenizer_name,
            "revision": tokenizer_revision,
            "loader": "injected",
        }

    provenance = _provenance(source_provenance)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent))
    stats = {split: {"documents": 0, "tokens": 0, "shards": []} for split in _SPLITS}
    writers = {}
    split_hashes = {split: set() for split in _SPLITS}
    input_manifest = {}

    def close_shard(split):
        state = writers.pop(split, None)
        if state is None:
            return
        state["file"].flush()
        os.fsync(state["file"].fileno())
        state["file"].close()
        stats[split]["shards"].append({
            "path": state["relative_path"].as_posix(),
            "sha256": _sha256_file(temp_dir / state["relative_path"]),
            "documents": state["documents"],
            "tokens": state["tokens"],
        })

    def write_document(split, text, doc_hash, path, line_number):
        other_split = "validation" if split == "train" else "train"
        if doc_hash in split_hashes[other_split]:
            raise ValueError(f"exact document appears in both explicit splits: {path}:{line_number}")
        split_hashes[split].add(doc_hash)
        ids = _token_ids(tokenizer, text, path, line_number)
        state = writers.get(split)
        if state is None or state["documents"] == shard_documents:
            close_shard(split)
            relative_path = PurePosixPath(split) / f"shard-{len(stats[split]['shards']):05d}.jsonl"
            file_path = temp_dir.joinpath(*relative_path.parts)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            writers[split] = state = {
                "file": file_path.open("w", encoding="utf-8", newline="\n"),
                "relative_path": relative_path,
                "documents": 0,
                "tokens": 0,
            }
        state["file"].write(json.dumps(
            {"document_hash": doc_hash, "input_ids": ids}, separators=(",", ":")
        ) + "\n")
        state["documents"] += 1
        state["tokens"] += len(ids)
        stats[split]["documents"] += 1
        stats[split]["tokens"] += len(ids)

    def process_file(split, path, assign_split=None):
        digest = hashlib.sha256()
        size, ticker, t0 = max(path.stat().st_size, 1), Ticker(10.0), time.monotonic()
        with path.open("rb") as source:
            for line_number, raw_line in enumerate(source, 1):
                digest.update(raw_line)
                if ticker.due():
                    emit(progress_line(f"prepare {split}", source.tell(), size, time.monotonic() - t0, f"{line_number:,} docs"))
                try:
                    row = json.loads(raw_line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"invalid UTF-8 JSONL at {path}:{line_number}") from exc
                if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"]:
                    raise ValueError(
                        f"expected a non-empty 'text' field at {path}:{line_number}; "
                        "blob_id metadata is not fetched"
                    )
                text = row["text"]
                doc_hash = _document_hash(text)
                target = assign_split(doc_hash) if assign_split else split
                write_document(target, text, doc_hash, path, line_number)
        return {"path": str(path), "sha256": digest.hexdigest()}

    try:
        if explicit:
            for split in _SPLITS:
                input_manifest[split] = process_file(split, input_paths[split])
        else:
            def assign_split(doc_hash):
                key = f"{seed}:{doc_hash}".encode("ascii")
                bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64
                return "validation" if bucket < validation_fraction else "train"

            input_manifest["source"] = process_file("train", input_paths["source"], assign_split)
        for split in _SPLITS:
            close_shard(split)

        manifest = {
            "format_version": FORMAT_VERSION,
            "tokenizer": tokenizer_info,
            "source_provenance": provenance,
            "inputs": input_manifest,
            "split": split_config,
            "packing": False,
            "splits": stats,
        }
        manifest_path = temp_dir / "manifest.json"
        with manifest_path.open("w", encoding="utf-8", newline="\n") as file:
            json.dump(manifest, file, ensure_ascii=False, sort_keys=True, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_dir, output_dir)
    except BaseException:
        for state in writers.values():
            state["file"].close()
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    return manifest


def _load_and_validate(root):
    root = Path(root)
    manifest_path = root / "manifest.json"
    try:
        raw_manifest = manifest_path.read_bytes()
        manifest = json.loads(raw_manifest)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read dataset manifest at {manifest_path}") from exc
    if not isinstance(manifest, dict) or set(manifest) != {
        "format_version", "tokenizer", "source_provenance", "inputs", "split", "packing", "splits"
    }:
        raise ValueError("invalid dataset manifest fields")
    if type(manifest["format_version"]) is not int or manifest["format_version"] != FORMAT_VERSION:
        raise ValueError("unsupported dataset format version")
    if manifest["packing"] is not False:
        raise ValueError("packed datasets are not supported")

    tokenizer = manifest["tokenizer"]
    if (not isinstance(tokenizer, dict) or set(tokenizer) != {"name", "revision", "loader"}
            or any(not isinstance(tokenizer[field], str) or not tokenizer[field].strip()
                   for field in ("name", "revision"))):
        raise ValueError("invalid tokenizer identity in manifest")
    if tokenizer["loader"] not in ("injected", "huggingface-local-only"):
        raise ValueError("invalid tokenizer loader in manifest")
    if tokenizer["loader"] == "huggingface-local-only" and (
        tokenizer["name"] != TOKENIZER_NAME or tokenizer["revision"] != TOKENIZER_REVISION
    ):
        raise ValueError("manifest does not use the pinned local tokenizer")
    _provenance(manifest["source_provenance"])

    inputs = manifest["inputs"]
    if not isinstance(inputs, dict) or not inputs or set(inputs) not in ({"source"}, set(_SPLITS)):
        raise ValueError("invalid input provenance in manifest")
    for source in inputs.values():
        if (not isinstance(source, dict) or set(source) != {"path", "sha256"}
                or not isinstance(source["path"], str) or not source["path"]
                or not _is_sha256(source["sha256"])):
            raise ValueError("invalid input provenance entry")

    split_config = manifest["split"]
    if not isinstance(split_config, dict):
        raise ValueError("invalid split configuration")
    if split_config.get("strategy") == "sha256-document-v1":
        fraction = split_config.get("validation_fraction")
        if (set(split_config) != {"strategy", "seed", "validation_fraction"}
                or type(split_config["seed"]) is not int
                or not isinstance(fraction, (int, float)) or not math.isfinite(fraction)
                or not 0 < fraction < 1 or set(inputs) != {"source"}):
            raise ValueError("invalid deterministic split configuration")
    elif split_config == {"strategy": "explicit-inputs"}:
        if set(inputs) != set(_SPLITS):
            raise ValueError("explicit split inputs are missing from provenance")
    else:
        raise ValueError("unknown split strategy")

    splits = manifest["splits"]
    if not isinstance(splits, dict) or set(splits) != set(_SPLITS):
        raise ValueError("manifest must contain train and validation splits")
    totals = {}
    train_hashes = set()
    for split in _SPLITS:
        info = splits[split]
        if (not isinstance(info, dict) or set(info) != {"documents", "tokens", "shards"}
                or type(info["documents"]) is not int or info["documents"] < 0
                or type(info["tokens"]) is not int or info["tokens"] < 0
                or not isinstance(info["shards"], list)):
            raise ValueError(f"invalid {split} split metadata")
        documents = tokens = 0
        for shard in info["shards"]:
            if (not isinstance(shard, dict) or set(shard) != {"path", "sha256", "documents", "tokens"}
                    or not isinstance(shard["path"], str) or not _is_sha256(shard["sha256"])
                    or type(shard["documents"]) is not int or shard["documents"] <= 0
                    or type(shard["tokens"]) is not int or shard["tokens"] <= 0):
                raise ValueError(f"invalid {split} shard metadata")
            relative = PurePosixPath(shard["path"])
            if relative.is_absolute() or ".." in relative.parts or not relative.parts or relative.parts[0] != split:
                raise ValueError("unsafe shard path in manifest")
            shard_path = root.joinpath(*relative.parts)
            if _sha256_file(shard_path) != shard["sha256"]:
                raise ValueError(f"shard hash mismatch: {shard['path']}")
            shard_documents = shard_tokens = 0
            with shard_path.open("r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, 1):
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"invalid shard JSON at {shard['path']}:{line_number}") from exc
                    if (not isinstance(record, dict) or set(record) != {"document_hash", "input_ids"}
                            or not _is_sha256(record["document_hash"])
                            or not isinstance(record["input_ids"], list) or not record["input_ids"]
                            or any(type(token_id) is not int or token_id < 0 for token_id in record["input_ids"])):
                        raise ValueError(f"invalid document record at {shard['path']}:{line_number}")
                    doc_hash = record["document_hash"]
                    if split == "train":
                        train_hashes.add(doc_hash)
                    elif doc_hash in train_hashes:
                        raise ValueError("train and validation contain an identical document")
                    shard_documents += 1
                    shard_tokens += len(record["input_ids"])
            if shard_documents != shard["documents"] or shard_tokens != shard["tokens"]:
                raise ValueError(f"shard counts do not match: {shard['path']}")
            documents += shard_documents
            tokens += shard_tokens
        if documents != info["documents"] or tokens != info["tokens"]:
            raise ValueError(f"{split} aggregate counts do not match its shards")
        totals[split] = documents
    return manifest, hashlib.sha256(raw_manifest).hexdigest(), totals


def _is_sha256(value):
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def validate_dataset(root):
    """Verify manifest structure, shard hashes, counts, and split disjointness."""
    return _load_and_validate(root)[0]


class TokenizedDataset:
    """Sequential document and context-window access with exact resume cursors."""

    def __init__(self, root, split):
        if split not in _SPLITS:
            raise ValueError(f"split must be one of {_SPLITS}")
        self.root = Path(root)
        self.manifest, self._manifest_hash, totals = _load_and_validate(self.root)
        self.split = split
        self.document_count = totals[split]

    def start_cursor(self):
        return {"manifest_sha256": self._manifest_hash, "split": self.split, "doc": 0, "offset": 0}

    def _cursor_position(self, cursor):
        if (not isinstance(cursor, dict)
                or set(cursor) != {"manifest_sha256", "split", "doc", "offset"}
                or cursor["manifest_sha256"] != self._manifest_hash
                or cursor["split"] != self.split
                or type(cursor["doc"]) is not int
                or not 0 <= cursor["doc"] <= self.document_count
                or type(cursor["offset"]) is not int
                or cursor["offset"] < 0):
            raise ValueError("cursor does not match this dataset and split")
        return cursor["doc"], cursor["offset"]

    def _iter_document_records(self, start_doc):
        global_index = 0
        for shard in self.manifest["splits"][self.split]["shards"]:
            shard_end = global_index + shard["documents"]
            if shard_end <= start_doc:
                global_index = shard_end
                continue
            shard_path = self.root.joinpath(*PurePosixPath(shard["path"]).parts)
            with shard_path.open("r", encoding="utf-8") as file:
                for line in file:
                    if global_index >= start_doc:
                        yield global_index, json.loads(line)
                    global_index += 1

    def iter_documents(self, cursor=None):
        """Yield ``(document_record, cursor_after_document)`` from a saved cursor."""
        doc, offset = (0, 0) if cursor is None else self._cursor_position(cursor)
        if offset:
            raise ValueError("document cursor offset must be zero")
        for index, record in self._iter_document_records(doc):
            next_cursor = {
                "manifest_sha256": self._manifest_hash,
                "split": self.split,
                "doc": index + 1,
                "offset": 0,
            }
            yield record, next_cursor

    def iter_windows(self, context_length, cursor=None):
        """Yield aligned next-token windows and cursors without crossing documents.

        Every target token after a document's first token appears exactly once.
        Neighboring source windows overlap by one token, preserving the prediction
        at each window boundary while keeping model inputs within context_length.
        """
        if type(context_length) is not int or context_length <= 0:
            raise ValueError("context_length must be a positive integer")
        doc, offset = (0, 0) if cursor is None else self._cursor_position(cursor)
        if doc == self.document_count and offset:
            raise ValueError("cursor does not match this dataset and split")

        for index, record in self._iter_document_records(doc):
            ids = record["input_ids"]
            target_start = offset if index == doc and offset else 1
            if index == doc and offset and offset >= len(ids):
                raise ValueError("cursor does not match this dataset and split")
            while target_start < len(ids):
                target_end = min(target_start + context_length, len(ids))
                window = {
                    "document_hash": record["document_hash"],
                    "input_ids": ids[target_start - 1:target_end - 1],
                    "target_ids": ids[target_start:target_end],
                }
                if target_end < len(ids):
                    next_doc, next_offset = index, target_end
                else:
                    next_doc, next_offset = index + 1, 0
                next_cursor = {
                    "manifest_sha256": self._manifest_hash,
                    "split": self.split,
                    "doc": next_doc,
                    "offset": next_offset,
                }
                yield window, next_cursor
                target_start = target_end
