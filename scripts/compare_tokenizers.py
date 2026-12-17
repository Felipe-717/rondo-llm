"""Measure raw tokenization on parallel PUD sentences. No model weights or remote code."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


UD = "https://raw.githubusercontent.com/UniversalDependencies"
HF = "https://huggingface.co"
BELEBELE = f"{HF}/datasets/facebook/belebele/resolve/c8e56b6fb6e58e7000e648ffb8828375ac7c059b/data"
DEEPESP = f"{HF}/DeepESP/gpt2-spanish/resolve/1b935e39cf9893108bd2f4fb5317f48ae1c3ab5e"
FILES = {
    "es.conllu": (f"{UD}/UD_Spanish-PUD/r2.17/es_pud-ud-test.conllu",
                  "71d9844c57073f6ba466d2afd7e446b72be344507bc63ac5c709287e7c06dc9f"),
    "en.conllu": (f"{UD}/UD_English-PUD/r2.17/en_pud-ud-test.conllu",
                  "d6dfadd37e944baad72cec02020c177a5b8f13f0451a16137cb1885e8813aa1f"),
    "smol.json": (f"{HF}/HuggingFaceTB/SmolLM-135M/resolve/741998987a281c7f2bdeb0cecb39ae57446e71df/tokenizer.json",
                  "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"),
    "vocab.json": (f"{DEEPESP}/vocab.json", "57b3f551f41150d99055f8f1b562249ab288fda32ac85f8417549ccc32876ef1"),
    "merges.txt": (f"{DEEPESP}/merges.txt", "41c9d6040a998344841c7cfc104471a177a3f832b87297e0e973f742a4577885"),
    "qwen4-compat.json": (
        f"{HF}/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/tokenizer.json",
        "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"),
    "gemma4.json": (f"{HF}/google/gemma-4-E2B/resolve/433813a669639fd7eaa83155828e9000ed357d53/tokenizer.json",
                    "9cad58a1ba9824a35574be51e8c9dcc2164a662cdfe56b1b008e06a231f80f0b"),
}
TEST_FILES = {
    "spa_Latn.jsonl": (f"{BELEBELE}/spa_Latn.jsonl", "04741f3bc179d9d21a71d5fc0fa3eb1873986d0bef1ad47fbbbb3f710428a5b9"),
    "eng_Latn.jsonl": (f"{BELEBELE}/eng_Latn.jsonl", "15af884c2b5994fdc71199e79d553a1864b08ce1b31894aa87f6be925a064a31"),
}


def verify_file(path, url, sha, download):
    if path.exists():
        data = path.read_bytes()
    elif download:
        with urlopen(url, timeout=90) as response:
            data = response.read(64 * 1024 * 1024)
    else:
        raise FileNotFoundError(f"{path} missing. Use --download to fetch pinned files.")
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"unexpected SHA-256 for {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(data)


def compare(root):
    from tokenizers import ByteLevelBPETokenizer, Tokenizer

    tokenizers = {name: Tokenizer.from_file(str(root / (name + ".json")))
                  for name in ("smol", "qwen4-compat", "gemma4")}
    tokenizers["deepesp"] = ByteLevelBPETokenizer(str(root / "vocab.json"), str(root / "merges.txt"))
    report = {}
    for lang in ("es", "en"):
        lines = (root / (lang + ".conllu")).read_text(encoding="utf-8").splitlines()
        texts = [line[9:] for line in lines if line.startswith("# text = ")]
        results = report[lang] = {"sentences": len(texts), "bytes": sum(len(t.encode()) for t in texts)}
        for name, tokenizer in tokenizers.items():
            ids = [enc.ids for enc in tokenizer.encode_batch(texts, add_special_tokens=False)]
            errors = sum(tokenizer.decode(i, skip_special_tokens=False) != t for i, t in zip(ids, texts))
            results[name] = dict(tokenizer_size=tokenizer.get_vocab_size(), tokens=sum(map(len, ids)),
                                 roundtrip_errors=errors)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/revision-es"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--include-belebele", action="store_true", help="also fetch/verify test-only files")
    args = parser.parse_args()
    files = {**FILES, **TEST_FILES} if args.include_belebele else FILES
    for name, (url, sha) in files.items():
        verify_file(args.root / name, url, sha, args.download)
    print(json.dumps(compare(args.root), indent=2))


if __name__ == "__main__":
    main()
