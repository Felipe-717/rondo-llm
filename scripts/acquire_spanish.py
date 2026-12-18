"""Stream pinned Spanish Parquet sources for Rondo. Dry run unless --download is set."""

import argparse
from collections import Counter
from itertools import islice
import json
import re
from pathlib import Path

from rondo.chat import encode_conversation
from rondo.data import load_local_tokenizer
from scripts import acquire_data, acquire_sft
from scripts.dpo import encode_pair
from scripts.sft import prompt_key


# Read only relevant columns. In particular, FineWeb2-HQ also ships embeddings.
SOURCES = {
    "gsm-es": ("ericrisco/gsm8k-translated-spanish", "7fd35422762f5f61dd16f45903d5d0effa13892b",
               "default", "sin declarar en la ficha, original GSM8K MIT", ["question", "answer"]),
    "edu": ("latam-gpt/fineweb2-spa_Latn-edu", "afd967ae6a864ba80216b08405cc7523ba959325",
            "default", "no declarada en la ficha; uso personal", ["id", "text", "int_score"]),
    "books": ("PleIAs/BDH-Books", "3f15c52d8ba693453fc7552ca9c8f91f360e3f2f",
              "default", "no declarada en la ficha; dominio publico segun el editor",
              ["file_id", "complete_text", "Lengua de publicación", "Tipo de documento"]),
    "en": ("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
           "sample-10BT", "odc-by", ["id", "text", "language", "int_score"]),
    "web": ("epfml/FineWeb2-HQ", "c0c06e94fd3a44ae9e802b2b0fc533817601eb5e",
            "spa_Latn", "ODC-By-1.0, Common Crawl terms", ["id", "text", "language", "language_score"]),
    "wiki": ("wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
             "20231101.es", "CC-BY-SA-3.0 / GFDL", ["id", "text"]),
    "sft": ("BSC-LT/ALIA-2606-SFT", "0b5126c289d0ffe86a7e5b51609741ea9424ce37",
            "default", "CC-BY-4.0, see source-specific licenses", ["lang", "messages", "dataset_name"]),
    "dpo": ("BSC-LT/ALIA-2606-DPO-helpfulness", "f2ab59eef5abd6fa1a4933293e979a89393de248",
            "default", "CC-BY-4.0", ["lang", "prompt", "chosen", "rejected", "id"]),
}


# Where each stage's Parquet files live: (path prefix, file-name prefix).
FILES = {"web": ("spa_Latn/", ""), "books": ("", "bdh_"), "en": ("sample/10BT/", "")}
BOOK_LANGUAGE = "Lengua de publicación"
NON_TEXT_TYPES = ("música", "musica", "mapa", "cartogr", "grabaci", "sonor", "vídeo", "video",
                  "imagen", "fotograf", "dibujo", "grabado", "partitura")


def damaged_ocr(text):
    """Cheap OCR check: too few letters/spaces, or too many isolated single letters."""
    words = text.split()
    letters = sum(c.isalpha() or c.isspace() for c in text) / len(text)
    singles = sum(len(w) == 1 and w.isalpha() for w in words) / max(1, len(words))
    return letters < 0.7 or singles > 0.3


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
    prefix, name_prefix = FILES.get(stage, ((config if config != "default" else "data") + "/", "train-"))
    files = HfApi(token=False).list_repo_files(repo, repo_type="dataset", revision=revision)
    paths = sorted(path for path in files if path.startswith(prefix) and path.endswith(".parquet")
                   and Path(path).name.startswith(name_prefix))
    if not paths:
        raise ValueError(f"no training files for {repo} ({config})")
    fs = HfFileSystem(token=False)
    for path in paths:
        with fs.open(f"datasets/{repo}@{revision}/{path}", "rb", block_size=512 * 1024) as handle:
            parquet = pq.ParquetFile(handle)
            if not set(columns) <= set(parquet.schema_arrow.names):
                raise ValueError(f"unexpected schema in {path}")
            for group in range(parquet.num_row_groups):
                if stage == "edu":
                    scores = parquet.read_row_group(group, columns=["int_score"]).column(0)
                    if not any(score is not None and score >= 3 for score in scores.to_pylist()):
                        # Preserve the scan cap without transferring the text column.
                        yield from ({} for _ in range(len(scores)))
                        continue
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
        text = row.get("complete_text") if stage == "books" else row.get("text")
        if stage == "edu" and (row.get("int_score") or 0) < 3:
            stats["score"] += 1
            continue
        if stage == "books":
            kind = (row.get("Tipo de documento") or "").lower()
            if row.get(BOOK_LANGUAGE) != "spa" or any(word in kind for word in NON_TEXT_TYPES):
                stats["language_or_type"] += 1
                continue
            if isinstance(text, str) and text and damaged_ocr(text):
                stats["ocr"] += 1
                continue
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
        yield {"id": row["file_id"] if stage == "books" else row["id"], "text": text}


def sibling_hashes(output):
    """Text hashes already acquired by other document sources next to ``output``.

    FineWeb2-HQ and the Latam-GPT edu set both derive from FineWeb2, and preparation
    rejects any text repeated across sources, so later stages skip earlier ones.
    """
    hashes = set()
    for stage in SOURCES:
        sibling = output.parent / stage
        if sibling == output or not (sibling / "acquisition_manifest.json").is_file():
            continue
        for split in ("train", "validation"):
            with (sibling / f"{split}.jsonl").open(encoding="utf-8") as handle:
                hashes.update(acquire_data.text_hash(json.loads(line)["text"]) for line in handle)
    return hashes


def clean_chat(rows, stage, tokenizer, context, stats):
    """Keep entire conversations/pairs only. Do not teach other model identities."""
    seen = set()
    if stage == "gsm-es":
        from scripts.eval_stages import PROMPTS
        from scripts.sft import read_examples
        seen.update(" ".join(r["prompt"].split()).casefold() for r in read_examples(PROMPTS))
        context = min(context, 512)
    for row in rows:
        stats["scanned"] += 1
        if stage == "gsm-es":
            trace, _, answer = (row.get("answer") or "").rpartition("####")
            if not trace.strip() or "####" in trace or not re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)", answer.strip()):
                stats["invalid"] += 1
                continue
            trace = re.sub(r"<<[^<>]*>>", "", trace).strip()
            row = {"lang": "es", "messages": [
                {"role": "user", "content": row.get("question")},
                {"role": "assistant", "content": trace + "\nRespuesta: " + answer.strip().replace(",", "")}]}
        if row.get("lang") != "es":
            stats["language"] += 1
            continue
        origin = (row.get("dataset_name") or row.get("id") or "").lower()
        if any(tag in origin for tag in ("identity", "flores", "openr1", "translation", "long-context")):
            stats["excluded_task"] += 1
            continue
        try:
            item = acquire_sft.normalize(row, "preference" if stage == "dpo" else "sft")
            messages = item.get("messages") or item["prompt"]
            if (not any(m["role"] == "user" for m in messages)
                    or messages[-1]["role"] != ("user" if stage == "dpo" else "assistant")):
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
        if stage != "dpo":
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
    parser.add_argument("--max-rows", type=int, required=True, help="scan cap; edu includes rows in score-skipped groups, chat excludes non-Spanish groups")
    parser.add_argument("--max-bytes", type=int, help="UTF-8 text cap for web/wiki")
    parser.add_argument("--max-examples", type=int, help="accepted example cap for sft/dpo")
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--validation-fraction", type=float, default=0.02, help="web/wiki document holdout")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    chat = args.stage in ("sft", "dpo", "gsm-es")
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
                                       format="preference" if args.stage == "dpo" else "sft")
        ok = manifest["counts"]["written"] > 0
    else:
        stream = clean_documents(rows, args.stage, stats)
        manifest = acquire_data.acquire(stream, args.output, validation_fraction=args.validation_fraction,
                                        max_documents=args.max_rows, max_bytes=cap, arguments=plan, repo=repo,
                                        config=config, revision=revision, license_text=license_text,
                                        exclude_hashes=sibling_hashes(args.output))
        ok = all(manifest["counts"]["written"].values())
    print(json.dumps({"filters": stats, "counts": manifest["counts"]}, ensure_ascii=False))
    if not ok:
        parser.error("empty output or split. Increase the scan/data caps and use a new path")


if __name__ == "__main__":
    main()
