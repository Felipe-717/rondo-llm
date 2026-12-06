# Data acquisition (text-only first checkpoint)

`scripts/acquire_data.py` writes a bounded, reproducible text sample as JSONL for
`scripts/prepare_data.py`. The first planned source is `HuggingFaceFW/fineweb-edu`,
config `sample-10BT`, under ODC-By 1.0 plus Common Crawl terms. Columns `text` and `id`
were checked on the dataset card on 2026-11-22.

**Status: the download has not been run.** Running `--download` needs explicit user
approval, and no network access has been made by this tooling.

## Dry-run (default)

Without `--download` the script only prints the plan. It does not import `datasets`,
open a stream, or create files.

```bash
python scripts/acquire_data.py \
  --revision <40-character-commit-sha> \
  --output-dir data/acquired/fineweb-edu-sample-10BT \
  --max-documents 10000
```

## Download (requires user approval; not executed)

```bash
python scripts/acquire_data.py \
  --revision <40-character-commit-sha> \
  --output-dir data/acquired/fineweb-edu-sample-10BT \
  --max-documents 10000 \
  --validation-fraction 0.005 \
  --download
```

The `datasets` package must already be installed. The script does not install it.

## Rules enforced by the script

- `--revision` is required and must be a full 40-character lowercase commit SHA.
  Branch and tag names are rejected. The script never chooses a revision itself.
- At least one of `--max-documents` (cap on rows read from the source) or `--max-bytes`
  (strict cap on UTF-8 bytes of written text) is required.
- Documents are split into validation or train by a stable SHA-256 of the document `id`
  with a fixed salt, so the split does not depend on stream order.
- Exact duplicates are dropped by hash of the NFC-normalized text with collapsed
  whitespace. Duplicate detection runs before the split, so no text appears in both files.
- Existing `train.jsonl`, `validation.jsonl`, or `acquisition_manifest.json` are not
  overwritten unless `--overwrite` is passed. Files are written atomically.

## Outputs

- `train.jsonl` and `validation.jsonl`: one JSON object per line with `id` and `text`.
- `acquisition_manifest.json`: repo, config, revision, license note, UTC acquisition time,
  script version, arguments, row counts (read, invalid, duplicates, written), bytes and
  SHA-256 of each file. It contains no document text.

## Feeding the preparation step

```bash
python scripts/prepare_data.py \
  --train-input data/acquired/fineweb-edu-sample-10BT/train.jsonl \
  --validation-input data/acquired/fineweb-edu-sample-10BT/validation.jsonl \
  --output data/prepared/fineweb-edu-sample-10BT \
  --source-name HuggingFaceFW/fineweb-edu:sample-10BT \
  --source-revision <40-character-commit-sha> \
  --source-license "ODC-By-1.0"
```

`--output` must be a new directory. Packing stays disabled, and document boundaries are
preserved.

## Limits

- The token count is not estimated here. Measure it after preparation.
- The license note in the manifest is not a legal review. Confirm intended use against
  the dataset and Common Crawl terms before training.
- The card page checked here did not show a revision hash, so the SHA must be chosen and
  verified by the user.
