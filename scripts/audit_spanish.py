"""Audit the bounded Rondo-ES pilot against fixed evaluation sets. Never publish raw text."""

import argparse
from itertools import chain
import json
from pathlib import Path
import re
import unicodedata

from rondo.chat import encode_conversation
from rondo.data import load_local_tokenizer, validate_dataset
from scripts import acquire_data
from scripts.compare_tokenizers import FILES, TEST_FILES, verify_file
from scripts.dpo import encode_pair
from scripts.prepare_spanish import prepare_sources, verify_documents, verify_source
from scripts.sft import prompt_key, split_examples


def rows(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def phrases(text, size=13):
    words = re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold())
    for i in range(len(words) - size + 1):
        yield " ".join(words[i:i + size])


def test_phrases(root):
    found = set()
    for name in ("es.conllu", "en.conllu"):
        verify_file(root / name, *FILES[name], False)
        with (root / name).open(encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("# text = "):
                    found.update(phrases(line[9:]))
    for name, expected in TEST_FILES.items():
        verify_file(root / name, *expected, False)
        for item in rows(root / name):
            for key in ("flores_passage", "question", "mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4"):
                found.update(phrases(item[key]))
    return found


def overlaps(text, reference):
    return any(phrase in reference for phrase in phrases(text))


def audit_documents(root, reference, clean_output=None):
    raw = verify_documents(root)
    result, validation = {}, set()
    if clean_output is not None:
        clean_output.mkdir(parents=True, exist_ok=False)
    for name in raw:
        for doc in rows(root / name / "validation.jsonl"):
            validation.update(phrases(doc["text"]))
    for stage, manifest in raw.items():
        prepared = validate_dataset(root / (stage + "-prepared"))
        result[stage] = {"revision": manifest["revision"], "config": manifest["config"]}
        for split in ("train", "validation"):
            path = root / stage / (split + ".jsonl")
            sha = manifest["files"][path.name]["sha256"]
            if prepared["inputs"][split]["sha256"] != sha:
                raise ValueError(f"prepared corpus is stale for {stage}/{split}")
            part = prepared["splits"][split]
            stats = dict(documents=part["documents"], tokens=part["tokens"], raw_sha256=sha,
                         targets=part["tokens"] - part["documents"], test_hits=0)
            if split == "train":
                stats["validation_hits"] = 0
            for doc in rows(path):
                stats["test_hits"] += overlaps(doc["text"], reference)
                if split == "train":
                    stats["validation_hits"] += overlaps(doc["text"], validation)
            result[stage][split] = stats
        if clean_output is not None:
            train_file = root / stage / "train.jsonl"
            val_file = root / stage / "validation.jsonl"
            train = (d for d in rows(train_file)
                     if not overlaps(d["text"], validation) and not overlaps(d["text"], reference))
            if result[stage]["validation"]["test_hits"]:
                raise ValueError("validation matches test text, choose another validation set")
            args = {"strategy": "drop_train_13_word_v1", "parent_sha256": manifest["files"]["train.jsonl"]["sha256"]}
            count = sum(info["documents"] for info in manifest["files"].values())
            clean = acquire_data.acquire(
                chain(train, rows(val_file)), clean_output / stage, arguments=args,
                validation_fraction=manifest["split"]["validation_fraction"], max_documents=count,
                max_bytes=None, repo=manifest["repo"], revision=manifest["revision"],
                config=manifest["config"], license_text=manifest["license"])
            if clean["files"]["validation.jsonl"] != manifest["files"]["validation.jsonl"]:
                raise ValueError("filter changed the validation set")
    if clean_output is not None:
        prepare_sources(clean_output, verify_documents(clean_output))
    return result


def audit_chat(root, reference, fraction):
    tokenizer = load_local_tokenizer()
    groups = {"train": set(), "validation": set()}
    result = {}
    for stage in ("sft", "dpo"):
        path = root / (stage + ".jsonl")
        manifest = verify_source(path, stage)
        result[stage] = {"revision": manifest["revision"], "raw_sha256": manifest["sha256"]}
        splits = split_examples(list(rows(path)), fraction)
        for split, items in zip(groups, splits, strict=True):
            stats = dict(examples=len(items), test_hits=0, input_tokens=0, assistant_targets=0,
                         max_tokens=0, multi_turn=0)
            if stage == "dpo":
                stats["chosen_longer"] = 0
            keys = set()
            for item in items:
                messages = item.get("messages") or item["prompt"]
                parts = [m["content"] for m in messages]
                stats["multi_turn"] += sum(m["role"] == "user" for m in messages) > 1
                if stage == "sft":
                    sequences = [encode_conversation(tokenizer, messages, 513)]
                else:
                    parts.extend((item["chosen"], item["rejected"]))
                    sequences = encode_pair(tokenizer, item, 513)
                if not sequences or any(not seq or len(seq[0]) > 512 for seq in sequences):
                    raise ValueError(f"{stage}/{split}: empty or over-context")
                stats["test_hits"] += any(overlaps(text, reference) for text in parts)
                lengths = [sum(label != -100 for label in labels[1:]) for _, labels in sequences]
                stats["assistant_targets"] += sum(lengths)
                stats["input_tokens"] += sum(len(ids) - 1 for ids, _ in sequences)
                stats["max_tokens"] = max(stats["max_tokens"], *(len(ids) for ids, _ in sequences))
                if stage == "dpo":
                    stats["chosen_longer"] += lengths[0] > lengths[1]
                keys.add(prompt_key(item))
            stats["unique_questions"] = len(keys)
            stats["shared_with_prior_stage"] = len(keys & groups[split])
            groups[split].update(keys)
            result[stage][split] = stats
    result["questions_in_both_splits"] = len(groups["train"] & groups["validation"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--test-data", type=Path, required=True)
    parser.add_argument("--chat", type=Path, help="directory with the SFT and preference JSONL files")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clean-output", type=Path, help="derive a new pilot excluding train documents with any hit")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    reference = test_phrases(args.test_data)
    report = {"method": "13_word_exact_nfc_casefold_v1", "test_phrases": len(reference),
              "corpora": audit_documents(args.data, reference, args.clean_output)}
    if args.clean_output is not None:
        report["clean"] = audit_documents(args.clean_output, reference)
    if args.chat:
        report["chat"] = audit_chat(args.chat, reference, args.val_fraction)
        report["chat_validation_fraction"] = args.val_fraction
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
