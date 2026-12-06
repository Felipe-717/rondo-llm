# RunPod pipeline

This is a plan for an RTX 4090 pod with 24 GB and native bf16. Run commands from the repository root. Preserve `/workspace/rondo-run` on a persistent volume and back it up before terminating a pod. The scripts do not provision a pod or impose a spending cap.

## Datasets and provenance

| Dataset | Declared dataset license | Revision |
| --- | --- | --- |
| HuggingFaceFW/fineweb-edu, sample-10BT | ODC-By 1.0; Common Crawl terms also apply | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` is pinned in the existing project |
| HuggingFaceTB/smollm-corpus, cosmopedia-v2 | ODC-By | Set `SECONDARY_REVISION` to a verified commit SHA |
| HuggingFaceTB/smol-smoltalk | Apache-2.0 | Set `SFT_REVISION` to a verified commit SHA |
| HuggingFaceH4/ultrafeedback_binarized | MIT | Set `DPO_REVISION` to a verified commit SHA |

These are declared dataset licenses; the cards do not declare the terms of the models that generated synthetic data. Review source cards and intended use. The user selects and verifies commit SHAs at download time; set the corresponding license variables explicitly. The FineWeb revision above is the existing project pin. Nothing is downloaded during preparation of this script.

`acquire_data.py` now takes `--license` (recorded in the manifest) and `--synthesize-ids` (names rows `row-<n>` by stream order for sources without an `id` column, such as Cosmopedia; stable only for a pinned revision). `data` uses both for the secondary dataset, so set `SECONDARY_REVISION` (full commit SHA) and `SECONDARY_LICENSE`, and optionally `SECONDARY_MAX_BYTES`/`SECONDARY_MAX_DOCS`. Not measured: that the `cosmopedia-v2` config streams with these arguments. A verified existing prepared manifest is reused. A failed partial preparation needs manual inspection; it is not overwritten.

## Run

Create a CUDA-capable Linux pod, copy the repository, connect persistent storage, and review the source cards, revisions, and licenses. Start a persistent shell and run the complete pipeline:

```bash
tmux new -s rondo
export RUN_DIR=/workspace/rondo-run
export SECONDARY_REVISION=<verified-40-character-sha>
export SECONDARY_LICENSE='ODC-By-1.0'
export SFT_REVISION=<verified-40-character-sha> SFT_LICENSE='Apache-2.0'
export DPO_REVISION=<verified-40-character-sha> DPO_LICENSE='MIT'
bash scripts/runpod_pipeline.sh all
```

`all` runs setup, verify, data, probe, train, eval, sample, report, sft-data, sft, dpo-data, dpo, and report, stopping on the first failure. `all-pretrain` stops after the first report. These stages can incur compute and download charges. Detach from tmux with `Ctrl-b d` and reconnect with `tmux attach -t rondo`.

`setup` replaces the workstation-local torch wheel line with the CUDA 12.8 wheel and requires native bf16 and Muon. `verify` runs the FLA tests with `TRITON_F32_DEFAULT=ieee` only for that stage. All other stages export `TRITON_F32_DEFAULT=tf32` (override with the variable): the trainer refuses to start without it and records it in the checkpoint, so keep the same value when resuming. Not measured on a 4090: that tf32 dots keep FLA numerics adequate for training (checked only on an RTX 3050 smoke). On CUDA the trainer pads every micro-batch to the context length so Triton sees one shape; measured on an RTX 3050 as about 1.4x faster than per-batch lengths, at the cost of padded compute. Every stage appends a console log under `$RUN_DIR/logs`. The trainer retries failed processes up to three times, resuming a checkpoint if present. `source_exhausted` means one mixed source ran out. Keep the same arguments and horizon when resuming. A timeout stops retries; resume using `train` and the same settings. Atomic checkpoints permit resuming from the last saved step, not necessarily the last step executed.

The probe tests each candidate for 15 steps with accumulation 1 and separate checkpoint, JSONL, and output files under `$RUN_DIR/probe/mbN/`. OOM candidates are recorded and skipped; other failures stop the probe. The summary at `$RUN_DIR/probe-summary.json` reports mean valid tokens/s after discarding the first three train records for Triton compilation, peak memory, and status. `$RUN_DIR/best-micro-batch` selects the fastest successful candidate. Move existing candidate directories before repeating so old results cannot be mixed with new ones. A run can end early if the dataset is exhausted, and a candidate without post-warmup measurements is an error.

An optimizer step consumes `MICRO_BATCH * ACCUM_STEPS` windows of at most 512 tokens. Estimated valid tokens per step are `MICRO_BATCH * ACCUM_STEPS * average valid tokens per window`. With `TOKENS_TARGET`, steps are estimated as `ceil(TOKENS_TARGET / estimated valid tokens per step)`. If the selected candidate's summary contains `valid_tokens_per_step`, its measured value divided by its micro-batch supplies the average; otherwise the script assumes 400 valid tokens per window. This is an estimate, not a guarantee of the final token count.

| Variable | Default and purpose |
| --- | --- |
| `MICRO_BATCHES` | `4 8 16 32`; probe candidates. |
| `MICRO_BATCH` | Selected probe result, or `8` if absent; windows per micro-step. |
| `ACCUM_STEPS` | `max(1, 64 / MICRO_BATCH)` using integer division; micro-steps per optimizer step. |
| `TOKENS_TARGET` | Empty; when set to a positive integer, estimates `STEPS` from valid tokens. |
| `STEPS` | `1000`, unless estimated from `TOKENS_TARGET`. |
| `EVAL_EVERY`, `CKPT_EVERY` | Each defaults to approximately 2% of steps, at least 1. |
| `LOG_EVERY` | Defaults to approximately 1% of steps, at least 1. |
| `MAX_HOURS` | Empty; when set, wraps each training attempt in GNU `timeout` using hours. A timeout stops retries. |
| `AUTO_STOP` | `0`; `1` attempts to stop the pod on success or failure if `runpodctl` and `RUNPOD_POD_ID` exist. The `runpodctl stop pod` command is recalled from memory and **not verified**; check it before relying on it. |
| `PYTORCH_CUDA_ALLOC_CONF`, `TOKENIZERS_PARALLELISM` | Set by the script to `expandable_segments:True` and `false`, respectively. |

Other defaults: `MAX_BYTES=50000000`, `MAX_DOCS=40000`, `CONFIG=configs/rondo-fla-200m.json`, `SECONDARY_FRACTION=0.25`. `SECONDARY_MANIFEST` defaults to `$RUN_DIR/secondary-prepared/manifest.json`; training uses it when the file exists. Checkpoint, JSONL metrics, evaluation, samples and plots remain in `RUN_DIR`.

Optional post-training:

```bash
export SFT_REVISION=<verified-commit-sha> SFT_LICENSE='Apache-2.0'
bash scripts/runpod_pipeline.sh sft-data
bash scripts/runpod_pipeline.sh sft
export DPO_REVISION=<verified-commit-sha> DPO_LICENSE='MIT'
bash scripts/runpod_pipeline.sh dpo-data
bash scripts/runpod_pipeline.sh dpo
```

Override `SFT_REPO`, `SFT_CONFIG`, `SFT_MAX_EXAMPLES`, `SFT_STEPS`, `DPO_REPO`, `DPO_CONFIG`, `DPO_MAX_EXAMPLES` and `DPO_STEPS` as needed. The preference split defaults to `train_prefs`. SFT and DPO output separate checkpoints. Review source cards and record licenses and revisions before downloads.

## Optional books and style

Supply at least two UTF-8 `.txt` or `.md` files, one per work, and your own rights statement. No book is downloaded and rights are not inferred. The last filename in sorted order is entirely held out for validation; the rest are train. Preparation groups complete paragraphs, retains an oversized paragraph intact, discards short fragments, and records file hashes and the split in the manifest.

```bash
export BOOKS_DIR=/workspace/my-books AUTHOR='Author name'
export BOOKS_RIGHTS='My basis for using these texts'
export BOOKS_LANGUAGE=en # en, es, or fr
bash scripts/runpod_pipeline.sh books
bash scripts/runpod_pipeline.sh style
```

The style checkpoint is `$RUN_DIR/style.pt`, separate from the general SFT checkpoint. `style.validation.jsonl` holds the reserved works. The current SFT trainer has no explicit validation-file option, so the style stage disables its internal random split; evaluate the held-out file separately when tooling supports it. The tokenizer is English-focused; French and Spanish may need more tokens, but the difference is not measured.

## Annealing limitation

The requested final quality-mix anneal is not implemented by the current trainer: changing the mixture on resume is rejected, and starting a new run cannot initialize from pretrained weights. `anneal` fails clearly rather than silently training a new model. Trainer support is needed before using a prepared secondary manifest and an annealing fraction (suggested 0.1) for that phase. Normal pretraining defaults to 0.25.

## Measured and unmeasured

The existing project identifies an IEEE Triton setting for its FLA parity gate and pins the tokenizer and FineWeb revisions. This pipeline has not been run on a 4090: throughput, memory, quality, duration, prices and total cost are not measured. Check current pod pricing and volume charges in RunPod before launch. As an unmeasured proposal for approximately $13 credit, reserve 10% for setup and verification, 10% for a probe, 60% for pretraining, 15% for post-training and evaluation, and 5% as a buffer. Adjust after the probe; these are not cost estimates.

When finished, save checkpoints and logs to durable storage, stop all processes, then stop or terminate the pod in the RunPod console. Verify that the pod is stopped and check whether any retained volume continues to incur storage charges.

## Container disk only (no volume)

If the pod has no persistent volume, everything lives on the container disk and is lost if the pod is terminated. Set `RUN_DIR` to a path on the container disk, keep `AUTO_STOP=0`, and pull artifacts to your machine before stopping the pod: the `export` stage writes `$RUN_DIR/rondo-export.tar` (checkpoints, logs, plots, eval, samples) and prints its size and sha256. Pull a checkpoint at milestones during long runs, not only at the end. Sizing (measured locally unless marked): environment 7.1 GB, data about 9 bytes per token (raw plus prepared; delete the raw JSONL after preparing to save about half), checkpoint 1.82 GB (two copies during an atomic save), SFT and DPO about 2.5 GB (estimate). Recommended container disk: 50 GB. Not measured: whether a stopped pod keeps its container disk; assume it does not.
