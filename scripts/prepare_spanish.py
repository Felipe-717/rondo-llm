"""Verify pinned raw data and prepare it, optionally sampling a separate small pilot."""

import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path

from rondo.data import prepare_jsonl, validate_dataset
from scripts import acquire_data
from scripts.acquire_spanish import EN_CHAT, EN_DOCUMENTS, SOURCES, training_tokenizer


def verify_source(raw, stage):
    chat = stage in ("sft", "dpo", "gsm-es", *EN_CHAT)
    path = raw.with_name(raw.name + ".manifest.json") if chat else raw / "acquisition_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    repo, rev, config, license_text, _ = SOURCES[stage]
    if (manifest["repo"], manifest["revision"], manifest["config"], manifest["license"]) != (
            repo, rev, config, license_text):
        raise ValueError(f"unexpected source in {path}")
    if chat:
        if stage in EN_CHAT:
            if manifest["split"] != ("train_prefs" if stage == "dpo-en" else "train"):
                raise ValueError(f"unexpected split in {path}")
            if stage == "sft-en" and manifest["acquisition"]["everyday"] != list(SOURCES["everyday"][:4]):
                raise ValueError(f"unexpected everyday source in {path}")
        count = manifest["counts"]["written"]
        expected = "preference" if stage in ("dpo", "dpo-en") else "sft"
        if (manifest["format"] != expected or not count
                or acquire_data._file_info(raw, count)["sha256"] != manifest["sha256"]):
            raise ValueError(f"corrupt or empty {raw}")
    return manifest


DOCUMENT_STAGES = {"es": ("web", "wiki", "edu", "books", "en"),
                   "en": EN_DOCUMENTS}
REQUIRED = {"es": ("web", "wiki"), "en": DOCUMENT_STAGES["en"]}
# Short license identifiers for prepared manifests; full terms live in acquisition_manifest.json.
LICENSE_IDS = {"web": "ODC-By-1.0", "wiki": "CC-BY-SA-3.0/GFDL", "edu": "no declarada",
               "books": "dominio publico (editor)", "en": "ODC-By-1.0"}
LICENSE_IDS.update({s: SOURCES[s][3] for s in DOCUMENT_STAGES["en"]})


def verify_documents(root, profile="es"):
    """Verify required and optional sources, rejecting duplicates across splits and sources."""
    seen, manifests = set(), {}
    stages = [s for s in DOCUMENT_STAGES[profile] if s in REQUIRED[profile] or (root / s).exists()]
    for stage in stages:
        raw = root / stage
        manifest = manifests[stage] = verify_source(raw, stage)
        for split in ("train", "validation"):
            file = raw / (split + ".jsonl")
            info = manifest["files"][file.name]
            if not info["documents"] or acquire_data._file_info(file, info["documents"]) != info:
                raise ValueError(f"empty or corrupt source {file}")
            with file.open(encoding="utf-8") as handle:
                count = 0
                for count, row in enumerate(handle, 1):
                    digest = bytes.fromhex(acquire_data.text_hash(json.loads(row)["text"]))
                    if digest in seen:
                        raise ValueError(f"duplicate across splits or sources in {file}")
                    seen.add(digest)
            if count != info["documents"]:
                raise ValueError(f"incorrect document count for {file}")
    return manifests


def sample_document(text, tokenizer, seed, limit=513):
    """Choose one contiguous excerpt by document hash, without decoding partial bytes."""
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    if len(offsets) <= limit:
        return text
    start = seed % (len(offsets) - limit + 1)
    excerpt = text[offsets[start][0]:offsets[start + limit - 1][1]]
    # Splitting a BPE merge or multi-byte character can change edge token counts.
    while len(tokenizer.encode(excerpt, add_special_tokens=False)) > limit:
        excerpt = excerpt[:-1]
    return excerpt


def diverse_rows(path, skip, tokenizer, buffer_size=2048):
    """Hash-shuffle bounded groups after skipping the previously consumed prefix."""
    with path.open(encoding="utf-8") as handle:
        stream = islice(handle, skip, None)
        while batch := list(islice(stream, buffer_size)):
            for line in sorted(batch, key=lambda s: hashlib.sha256(s.encode()).digest()):
                item = json.loads(line)
                seed = int(acquire_data.text_hash(item["text"]), 16)
                item["text"] = sample_document(item["text"], tokenizer, seed)
                yield item


def sample_pilot(root, output, skip_docs, manifests):
    if any(n < 0 for n in skip_docs):
        raise ValueError("cannot skip a negative number of documents")
    tokenizer = training_tokenizer()
    output.mkdir(parents=True, exist_ok=False)
    for (stage, manifest), skip in zip(manifests.items(), skip_docs, strict=True):
        repo, revision, config, license_text, _ = SOURCES[stage]
        rows = diverse_rows(root / stage / "train.jsonl", skip, tokenizer)
        original = manifest["files"]["train.jsonl"]
        arguments = {"source_sha256": original["sha256"], "skip_docs": skip, "max_tokens": 513,
                     "strategy": "hash-window-v1", "shuffle_buffer": 2048}
        acquire_data.acquire(rows, output / stage, validation_fraction=0.2, max_bytes=None,
                             max_documents=original["documents"], arguments=arguments,
                             repo=repo, config=config, revision=revision, license_text=license_text)


def prepare_sources(root, manifests):
    training_tokenizer()
    for stage, manifest in manifests.items():
        raw, prepared = root / stage, root / (stage + "-prepared")
        repo, revision, config, _, _ = SOURCES[stage]
        license_id = LICENSE_IDS[stage]
        provenance = {"name": repo + ":" + config, "revision": revision, "license": license_id}
        if not prepared.exists():
            prepare_jsonl(prepared, train_input=raw / "train.jsonl", validation_input=raw / "validation.jsonl",
                          source_provenance=provenance)
        info = validate_dataset(prepared)
        if info["source_provenance"] != provenance:
            raise ValueError(f"stale provenance for {stage}")
        for split in ("train", "validation"):
            if info["inputs"][split]["sha256"] != manifest["files"][split + ".jsonl"]["sha256"]:
                raise ValueError(f"stale prepared data for {stage}/{split}")
            part = info["splits"][split]
            print(stage, split, part["documents"], "documents", part["tokens"], "tokens")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--profile", choices=DOCUMENT_STAGES, default="es")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-chat", choices=("sft", "dpo", "gsm-es", *EN_CHAT))
    mode.add_argument("--pilot-output", type=Path, help="derive a separate corpus with one window per document")
    parser.add_argument("--skip-docs", type=int, nargs="+", help="one per source present, in order web wiki edu books en")
    args = parser.parse_args()
    if args.skip_docs and not args.pilot_output:
        parser.error("--skip-docs requires --pilot-output")
    if args.verify_chat:
        training_tokenizer()
        stage = args.verify_chat
        if args.profile == "en" and stage in ("sft", "dpo", "gsm-en", "orca-en"):
            source = stage if stage in ("gsm-en", "orca-en") else stage + "-en"
            verify_source(args.root / (stage + ".validation.jsonl"), source)
            verify_source(args.root / (stage + ".jsonl"), source)
        else:
            verify_source(args.root / (stage + ".jsonl"), stage)
        return
    root = args.root
    manifests = verify_documents(root, args.profile)
    if args.pilot_output:
        sample_pilot(root, args.pilot_output, args.skip_docs or [0] * len(manifests), manifests)
        root = args.pilot_output
        manifests = verify_documents(root, args.profile)
    prepare_sources(root, manifests)


if __name__ == "__main__":
    main()
