"""Stream pinned Spanish Parquet sources for Rondo. Dry run unless --download is set."""

import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path

from rondo.chat import encode_conversation
from rondo.data import load_local_tokenizer
from scripts import acquire_data, acquire_sft
from scripts.dpo import encode_pair
from scripts.sft import prompt_key


# Read only relevant columns. In particular, FineWeb2-HQ also ships embeddings.
SOURCES = {
    "web": ("epfml/FineWeb2-HQ", "c0c06e94fd3a44ae9e802b2b0fc533817601eb5e",
            "spa_Latn", "ODC-By-1.0, Common Crawl terms", ["id", "text", "language", "language_score"]),
    "wiki": ("wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
             "20231101.es", "CC-BY-SA-3.0 / GFDL", ["id", "text"]),
    "sft": ("BSC-LT/ALIA-2606-SFT", "0b5126c289d0ffe86a7e5b51609741ea9424ce37",
            "default", "CC-BY-4.0, see source-specific licenses", ["lang", "messages", "dataset_name"]),
    "dpo": ("BSC-LT/ALIA-2606-DPO-helpfulness", "f2ab59eef5abd6fa1a4933293e979a89393de248",
            "default", "CC-BY-4.0", ["lang", "prompt", "chosen", "rejected", "id"]),
}


def training_tokenizer():
    """Match the existing Linux training environment, including whitespace before digits."""
    tokenizer = load_local_tokenizer()
    checks = {"<|im_start|>": [1], "<|im_end|>": [2], "2024  500MB": [34, 32, 34, 36, 216, 216, 37, 32, 32, 20107]}
    if len(tokenizer) != 49152 or any(
            tokenizer.encode(text, add_special_tokens=False) != ids for text, ids in checks.items()):
        raise ValueError("SmolLM encoding differs from Rondo-ES. Use transformers 5.24.0 and tokenizers 0.23.3")
    return tokenizer


def parquet_rows(stage):
    """Yield batches from pinned train files without executing dataset code."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    repo, revision, config, _, columns = SOURCES[stage]
    prefix = (config if config != "default" else "data") + "/"
    files = HfApi(token=False).list_repo_files(repo, repo_type="dataset", revision=revision)
    paths = sorted(path for path in files if path.startswith(prefix) and path.endswith(".parquet")
                   and (stage == "web" or Path(path).name.startswith("train-")))
    if not paths:
        raise ValueError(f"no training files for {repo} ({config})")
    fs = HfFileSystem(token=False)
    for path in paths:
        with fs.open(f"datasets/{repo}@{revision}/{path}", "rb", block_size=512 * 1024) as handle:
            parquet = pq.ParquetFile(handle)
            if not set(columns) <= set(parquet.schema_arrow.names):
                raise ValueError(f"unexpected schema in {path}")
            for group in range(parquet.num_row_groups):
                if "lang" in columns:
                    # Some row groups contain no Spanish. Avoid transferring their text.
                    langs = parquet.read_row_group(group, columns=["lang"]).column(0)
                    if "es" not in langs.unique().to_pylist():
                        continue
                for batch in parquet.iter_batches(batch_size=256, row_groups=[group],
                                                  columns=columns, use_threads=False):
                    yield from batch.to_pylist()


def clean_documents(rows, stage, stats):
    for row in rows:
        stats["scanned"] += 1
        text = row.get("text")
        if stage == "web" and (row.get("language") != "spa" or (row.get("language_score") or 0) < 0.8):
            stats["language"] += 1
            continue
        if (not isinstance(text, str) or len(text.strip()) < 300 or "\ufffd" in text
                or "<|im_start|>" in text or "<|im_end|>" in text):
            stats["short_or_malformed"] += 1
            continue
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) >= 5 and len(set(lines)) < 0.7 * len(lines):
            stats["repeated_lines"] += 1
            continue
        yield {"id": row["id"], "text": text}


def clean_chat(rows, stage, tokenizer, context, stats):
    """Keep entire conversations/pairs only. Do not teach other model identities."""
    seen = set()
    for row in rows:
        stats["scanned"] += 1
        if row.get("lang") != "es":
            stats["language"] += 1
            continue
        origin = (row.get("dataset_name") or row.get("id") or "").lower()
        if any(tag in origin for tag in ("identity", "flores", "openr1", "translation", "long-context")):
            stats["excluded_task"] += 1
            continue
        try:
            item = acquire_sft.normalize(row, "sft" if stage == "sft" else "preference")
            messages = item.get("messages") or item["prompt"]
            if (not any(m["role"] == "user" for m in messages)
                    or messages[-1]["role"] != ("assistant" if stage == "sft" else "user")):
                raise ValueError("invalid last role")
            if stage == "dpo" and item["chosen"].strip() == item["rejected"].strip():
                raise ValueError("identical responses")
            rendered = json.dumps(item, ensure_ascii=False)
            if any(s in rendered for s in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")):
                raise ValueError("embedded chat markers")
        except (ValueError, TypeError):
            stats["invalid"] += 1
            continue
        key = prompt_key(item)
        if key in seen:
            stats["duplicate"] += 1
            continue
        if stage == "sft":
            encoded = (encode_conversation(tokenizer, messages, context + 1),)
        else:
            encoded = encode_pair(tokenizer, item, context + 1)
        if not encoded or any(not part or len(part[0]) > context for part in encoded):
            stats["over_context"] += 1
            continue
        seen.add(key)
        yield item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=SOURCES)
    parser.add_argument("--output", type=Path, required=True, help="directory for web/wiki, JSONL for sft/dpo")
    parser.add_argument("--max-rows", type=int, required=True, help="scan cap after skipping non-Spanish row groups")
    parser.add_argument("--max-bytes", type=int, help="UTF-8 text cap for web/wiki")
    parser.add_argument("--max-examples", type=int, help="accepted example cap for sft/dpo")
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--validation-fraction", type=float, default=0.02, help="web/wiki document holdout")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    chat = args.stage in ("sft", "dpo")
    cap = args.max_examples if chat else args.max_bytes
    if (not cap or cap < 1 or args.max_rows < 1 or args.context < 1
            or not 0 < args.validation_fraction < 1):
        parser.error("positive caps required (--max-rows plus --max-examples or --max-bytes) and 0 < holdout < 1")
    repo, revision, config, license_text, _ = SOURCES[args.stage]
    plan = {**vars(args), "output": str(args.output), "repo": repo, "revision": revision,
            "config": config, "license": license_text}
    print(json.dumps(plan, ensure_ascii=False), flush=True)
    if not args.download:
        return
    if args.output.exists():
        parser.error("choose a new output path")
    rows = islice(parquet_rows(args.stage), args.max_rows)
    stats = Counter()
    if chat:
        stream = clean_chat(rows, args.stage, training_tokenizer(), args.context, stats)
        manifest = acquire_sft.acquire(stream, args.output, repo=repo, config=config, revision=revision,
                                       split="train", license=license_text, max_examples=cap,
                                       format="sft" if args.stage == "sft" else "preference")
        ok = manifest["counts"]["written"] > 0
    else:
        stream = clean_documents(rows, args.stage, stats)
        manifest = acquire_data.acquire(stream, args.output, validation_fraction=args.validation_fraction,
                                        max_documents=args.max_rows, max_bytes=cap, arguments=plan, repo=repo,
                                        config=config, revision=revision, license_text=license_text)
        ok = all(manifest["counts"]["written"].values())
    print(json.dumps({"filters": stats, "counts": manifest["counts"]}, ensure_ascii=False))
    if not ok:
        parser.error("empty output or split. Increase the scan/data caps and use a new path")


if __name__ == "__main__":
    main()
