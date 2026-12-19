"""Stream pinned Spanish and English Parquet sources for Rondo. Dry run unless --download is set."""

import argparse
from collections import Counter
from itertools import islice
import json
import math
import random
import re
from pathlib import Path

from rondo.chat import encode_conversation
from rondo.data import load_local_tokenizer
from scripts import acquire_data, acquire_sft
from scripts.dpo import encode_pair
from scripts.sft import prompt_key


# Read only relevant columns. In particular, FineWeb2-HQ also ships embeddings.
EN_DOCUMENTS = ("edu-en", "dclm", "cosmo", "wiki-en", "math")
EN_CHAT = ("sft-en", "everyday", "dpo-en", "gsm-en")
SOURCES = {
    "sft-en": ("HuggingFaceTB/smol-smoltalk", "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc",
               "default", "Apache-2.0", ["messages"]),
    "everyday": ("HuggingFaceTB/smoltalk", "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa",
                 "everyday-conversations", "Apache-2.0", ["messages"]),
    "dpo-en": ("HuggingFaceH4/ultrafeedback_binarized", "3949bf5f8c17c394422ccfab0c31ea9c20bdeb85",
               "default", "MIT", ["chosen", "rejected", "score_chosen", "score_rejected"]),
    "gsm-en": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
               "main", "MIT", ["question", "answer"]),
    "edu-en": ("HuggingFaceTB/smollm-corpus", "3ba9d605774198c5868892d7a8deda78031a781f",
               "fineweb-edu-dedup", "ODC-By-1.0", ["id", "text", "metadata"]),
    "dclm": ("mlfoundations/dclm-baseline-1.0-parquet", "817d6752765f6a41261085171dd546b104f60626",
             "default", "CC-BY-4.0", ["id", "text"]),
    "cosmo": ("HuggingFaceTB/smollm-corpus", "3ba9d605774198c5868892d7a8deda78031a781f",
              "cosmopedia-v2", "ODC-By-1.0", ["text"]),
    "wiki-en": ("wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
                "20231101.en", "CC-BY-SA-3.0/GFDL", ["id", "text"]),
    "math": ("HuggingFaceTB/finemath", "e92b25a616738fe95dc186b64dfb19f9c8525594",
             "finemath-4plus", "ODC-By-1.0", ["text", "int_score"]),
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
FILES = {"sft-en": ("data/", "train-"), "everyday": ("data/everyday-conversations/", "train-"),
         "dpo-en": ("data/", "train_prefs-"), "gsm-en": ("main/", "train-"),
         "edu-en": ("fineweb-edu-dedup/", "train-"), "dclm": ("filtered/", "shard_"),
         "cosmo": ("cosmopedia-v2/", "train-"), "wiki-en": ("20231101.en/", "train-"),
         "math": ("finemath-4plus/", "train-"),
         "web": ("spa_Latn/", ""), "books": ("", "bdh_"), "en": ("sample/10BT/", "")}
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
    # Avoid always taking the first dump or a single task block from sorted corpora.
    rng = random.Random(0)
    if stage in EN_DOCUMENTS or stage in EN_CHAT:
        rng.shuffle(paths)
    fs = HfFileSystem(token=False)
    for path in paths:
        with fs.open(f"datasets/{repo}@{revision}/{path}", "rb", block_size=512 * 1024) as handle:
            parquet = pq.ParquetFile(handle)
            projected = [c for c in columns if c != "id" or stage not in EN_DOCUMENTS
                         or c in parquet.schema_arrow.names]
            if not set(projected) <= set(parquet.schema_arrow.names):
                raise ValueError(f"unexpected schema in {path}")
            groups = list(range(parquet.num_row_groups))
            if stage in EN_CHAT:
                rng.shuffle(groups)
            for group in groups:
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
                                                  columns=projected, use_threads=False):
                    yield from batch.to_pylist()


def clean_documents(rows, stage, stats):
    for row in rows:
        stats["scanned"] += 1
        text = row.get("complete_text") if stage == "books" else row.get("text")
        scores = (row.get("metadata") or {}) if stage == "edu-en" else row
        if stage in ("edu", "edu-en", "math") and (scores.get("int_score") or 0) < (4 if stage == "math" else 3):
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
        if stage in EN_DOCUMENTS:
            identifier = row.get("id")
            identifier = str(identifier) if identifier is not None and str(identifier).strip() else acquire_data.text_hash(text)
        else:
            identifier = row["file_id"] if stage == "books" else row["id"]
        yield {"id": identifier, "text": text}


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


def clean_chat(rows, stage, tokenizer, context, stats, *, margin=1.0, seen=None):
    """Keep complete replies only. English SFT may retain a shorter conversation."""
    seen = set() if seen is None else seen
    english = stage in EN_CHAT
    preference = stage in ("dpo", "dpo-en")
    if english:
        from scripts.eval_stages import PROMPTS_EN, SUFFIX_EN
        from scripts.sft import read_examples
        seen.update(" ".join(r["prompt"].removesuffix(SUFFIX_EN).split()).casefold()
                    for r in read_examples(PROMPTS_EN))
        seen.update(map(prompt_key, read_examples(PROMPTS_EN.with_name("eval_chat_en.jsonl"))))
        context = min(context, 512)
    if stage == "gsm-es":
        from scripts.eval_stages import PROMPTS
        from scripts.sft import read_examples
        seen.update(" ".join(r["prompt"].split()).casefold() for r in read_examples(PROMPTS))
        context = min(context, 512)
    for row in rows:
        stats["scanned"] += 1
        if stage == "dpo-en":
            a, b = row.get("score_chosen"), row.get("score_rejected")
            if (not all(isinstance(x, (float, int)) and math.isfinite(x) for x in (a, b))
                    or a - b < margin):
                stats["margin"] += 1
                continue
            chosen, rejected = row.get("chosen"), row.get("rejected")
            if not all(isinstance(branch, list) and len(branch) >= 2 and isinstance(branch[-1], dict)
                       and isinstance(branch[-1].get("content"), str) for branch in (chosen, rejected)):
                stats["invalid"] += 1
                continue
            if " ".join(chosen[-1]["content"].split()) == " ".join(rejected[-1]["content"].split()):
                stats["invalid"] += 1
                continue
        if stage in ("gsm-es", "gsm-en"):
            trace, _, answer = (row.get("answer") or "").rpartition("####")
            if not trace.strip() or "####" in trace or not re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)", answer.strip()):
                stats["invalid"] += 1
                continue
            trace = re.sub(r"<<[^<>]*>>", "", trace).strip()
            number = answer.strip().replace(",", "")
            closing = f"Answer: {int(number)}" if english else "Respuesta: " + number
            row = {"lang": "en" if english else "es", "messages": [
                {"role": "user", "content": row.get("question")},
                {"role": "assistant", "content": trace + "\n" + closing}]}
        if not english and row.get("lang") != "es":
            stats["language"] += 1
            continue
        origin = (row.get("dataset_name") or row.get("id") or "").lower()
        if any(tag in origin for tag in ("identity", "flores", "openr1", "translation", "long-context")):
            stats["excluded_task"] += 1
            continue
        try:
            item = acquire_sft.normalize(row, "preference" if preference else "sft")
            messages = item.get("messages") or item["prompt"]
            if stage == "gsm-en":
                item["answer"] = int(number)
            if stage in ("sft-en", "everyday"):
                start = int(messages[0]["role"] == "system")
                turns = messages[start:]
                if len(turns) < 2 or any(m["role"] != ("user", "assistant")[i % 2]
                                         for i, m in enumerate(turns)):
                    raise ValueError("expected alternating user and assistant")
                if len(turns) % 2:
                    item["messages"] = messages = messages[:-1]
                    stats["unfinished_turn"] += 1
            if (not any(m["role"] == "user" for m in messages)
                    or messages[-1]["role"] != ("user" if preference else "assistant")):
                raise ValueError("invalid last role")
            if preference and item["chosen"].strip() == item["rejected"].strip():
                raise ValueError("identical responses")
            rendered = json.dumps(item, ensure_ascii=False)
            if any(s in rendered for s in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")):
                raise ValueError("embedded chat markers")
        except (ValueError, TypeError):
            stats["invalid"] += 1
            continue
        key = prompt_key(item)
        if english:
            key = key.removesuffix(SUFFIX_EN.casefold())
        if key in seen:
            stats["duplicate"] += 1
            continue
        if not preference:
            part = encode_conversation(tokenizer, messages, context + 1)
            if stage in ("sft-en", "everyday"):
                while part and len(part[0]) > context and len(messages) >= 4:
                    messages = messages[:-2]
                    part = encode_conversation(tokenizer, messages, context + 1)
                if len(messages) < len(item["messages"]) and part and len(part[0]) <= context:
                    stats["shortened"] += 1
                    item["messages"] = messages
            encoded = (part,)
        else:
            encoded = encode_pair(tokenizer, item, context + 1)
        if not encoded or any(not part or len(part[0]) > context for part in encoded):
            stats["over_context"] += 1
            continue
        seen.add(key)
        yield item


def acquire_english_chat(args, plan):
    """Reserve validation by prompt hash before mixing. Never replay held-out chats."""
    tokenizer, seen, stats = training_tokenizer(), set(), Counter()
    if args.stage in ("dpo-en", "gsm-en"):
        from scripts.sft import read_examples
        for name in ("sft.jsonl", "sft.validation.jsonl"):
            path = args.output.parent / name
            if path.is_file():
                seen.update(map(prompt_key, read_examples(path)))
    train, validation = [], []
    sources = ["everyday", "sft-en"] if args.stage == "sft-en" else [args.stage]
    outputs = [args.output, args.output.with_suffix(".validation.jsonl")]
    for path in outputs:
        if path.exists() or Path(str(path) + ".manifest.json").exists():
            raise FileExistsError(path)
    for source in sources:
        n, v = args.max_examples - len(train), args.holdout - len(validation)
        if source == "everyday":
            n, v = round(n / 5), round(v / 5)
        rows = islice(parquet_rows(source), args.everyday_rows if source == "everyday" else args.max_rows)
        stream = clean_chat(rows, source, tokenizer, args.context, stats, margin=args.margin, seen=seen)
        pool = list(islice(stream, n + v))
        stats[source] = len(pool)
        pool.sort(key=lambda r: acquire_data.text_hash(prompt_key(r)))
        v = min(v, round(len(pool) * v / max(1, n + v)))
        validation.extend(pool[:v])
        train.extend(pool[v:v+n])
    print(json.dumps({"filters": stats, "train": len(train), "validation": len(validation)}))
    if len(train) != args.max_examples or len(validation) != args.holdout:
        raise ValueError("insufficient usable examples; increase scan caps or lower quotas")
    rng = random.Random(args.seed)
    for path, items in zip(outputs, (train, validation)):
        if items:
            rng.shuffle(items)
            acquire_sft.acquire(items, path, repo=plan["repo"], config=plan["config"], revision=plan["revision"],
                                split=plan["split"], license=plan["license"], max_examples=len(items),
                                format="preference" if args.stage == "dpo-en" else "sft",
                                keep_answer=args.stage == "gsm-en", metadata={**plan, "filters": stats})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=SOURCES)
    parser.add_argument("--output", type=Path, required=True, help="directory for web/wiki, JSONL for sft/dpo")
    parser.add_argument("--max-rows", type=int, required=True, help="scan cap; edu includes rows in score-skipped groups, chat excludes non-Spanish groups")
    parser.add_argument("--max-bytes", type=int, help="UTF-8 text cap for web/wiki")
    parser.add_argument("--max-examples", type=int, help="accepted example cap for sft/dpo")
    parser.add_argument("--holdout", type=int, default=0)
    parser.add_argument("--everyday-rows", type=int, default=3000)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--validation-fraction", type=float, default=0.02, help="web/wiki document holdout")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    chat = args.stage in ("sft", "dpo", "gsm-es", *EN_CHAT)
    if args.holdout < 0 or args.everyday_rows < 1 or not 0 <= args.margin < math.inf:
        parser.error("invalid holdout, scan cap or score margin")
    cap = args.max_examples if chat else args.max_bytes
    if (not cap or cap < 1 or args.max_rows < 1 or args.context < 1
            or not 0 < args.validation_fraction < 1):
        parser.error("positive caps required (--max-rows plus --max-examples or --max-bytes) and 0 < holdout < 1")
    repo, revision, config, license_text, _ = SOURCES[args.stage]
    plan = {**vars(args), "output": str(args.output), "repo": repo, "revision": revision,
            "config": config, "license": license_text}
    if args.stage in EN_CHAT:
        plan["split"] = "train_prefs" if args.stage == "dpo-en" else "train"
        if args.stage == "sft-en":
            plan["everyday"] = SOURCES["everyday"][:4]
    else:
        for key in ("seed", "holdout", "margin", "everyday_rows"):
            plan.pop(key)
    print(json.dumps(plan, ensure_ascii=False), flush=True)
    if not args.download:
        return
    if args.output.exists():
        parser.error("choose a new output path")
    if args.stage in EN_CHAT:
        return acquire_english_chat(args, plan)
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
