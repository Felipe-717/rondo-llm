# Colab T4 preflight

This document describes the gated notebook `notebooks/rondo_colab_t4.ipynb`, built by `scripts/build_colab_notebook.py`. The notebook has not been run on Colab yet. Nothing below is a Colab result until a run records it in `results.json` on Google Drive.

## Upload only the notebook

The user uploads only `notebooks/rondo_colab_t4.ipynb` to Colab. The project code is embedded in the notebook as a deterministic zip (base64 in cell `c06-code`). The notebook checks the zip's sha256 before extracting it to `/content/rondo-llm`. The Hugging Face data sample and the tokenizer are downloaded inside Colab. Google Drive is used only for checkpoints, logs, a cache of the prepared data, and `results.json`.

The notebook is generated, never edited by hand:

```bash
python scripts/build_colab_notebook.py
```

The embedded zip holds code only: `rondo/`, `scripts/` (except the two colab helpers), `configs/`, `tests/test_fla_gdn.py` and `requirements-torch29.txt`. It excludes `data/`, `runs/`, `tmp/`, `dist/`, caches, virtual environments and `__pycache__`. The `torch @ file:///` line of the requirements file is removed because it is a local path. The size limit is 400 KB; the builder refuses to write a larger notebook.

## What the notebook does

Gates, in order. Each one stops the notebook with an explicit message.

0. Parameters and helpers. No Drive or network access yet.
0b. Drive mount, sha256 check of the embedded code, extraction to `/content/rondo-llm`. Safe to re-run.
1. GPU inspection through `nvidia-smi` (no torch import before the pinned install).
2. Pinned install: `torch==2.9.1` from the cu128 index, `triton==3.5.1`, `flash-linear-attention==0.5.2`, `transformers==5.24.0`, `tokenizers==0.23.3`, `pytest`, and `datasets` (unpinned, recorded in `results.json`). Restart the runtime, then run sections 0 and 0b again, then verify (2b): Python 3.12, versions, CUDA, and `torch.optim.Muon` present. There is no AdamW fallback.
3. Tokenizer: downloads only the six tokenizer and config files that `rondo.data.load_local_tokenizer` reads, at revision `741998987a281c7f2bdeb0cecb39ae57446e71df`, into `/content/hf-home`. An offline probe with `HF_HUB_OFFLINE=1` checks vocabulary 49,152.
3b. Data: reuses a verified copy on Drive if one exists, otherwise downloads and prepares it. The download runs `scripts/acquire_data.py --download` on `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, with `--max-bytes 50000000 --max-documents 40000 --validation-fraction 0.02`. Then `scripts/prepare_data.py` runs with `--source-name HuggingFaceFW/fineweb-edu:sample-10BT`, the same revision, and `--source-license ODC-By-1.0`. `scripts/verify_data.py` checks the result, and the verified directory is copied to `DRIVE_RESULTS/data-cache`. The download is a real network download of about 50 MB of text, under the ODC-By 1.0 license with Common Crawl terms; the cell's markdown says so.
4. FLA tests: `tests/test_fla_gdn.py` with `TRITON_F32_DEFAULT=ieee`. The BF16 tests are not included in the notebook.
5. Fit gate: 2 optimizer steps with `scripts/train_prepared.py --precision fp16` on the candidate config. Peak allocated GPU memory is reported through a small wrapper around the real CLI. An out-of-memory error stops the notebook and suggests a manual change only.
6. Resume gate: 2 capped steps, then `--resume` to step 4, with the checkpoint on Drive.
7. Training stretch: `STEPS` optimizer steps (default 200) in chunks of `CHUNK_STEPS`, each chunk ending with a checkpoint on Drive. Re-running the cell after a disconnect resumes from the last checkpoint.
8. Results: `results.json` on Drive, with environment versions, the embedded-code sha256, data and tokenizer identities, peak memory, tokens per second, skipped fp16 steps and last losses.

## Restart and disconnect behaviour

- The runtime restart after the install (section 2) keeps `/content`, but the Python state is lost. Run section 0 and section 0b again. This re-extracts the code, which is idempotent.
- The tokenizer and the data live in `/content/hf-home` and `/content/data`, outside `/content/rondo-llm`, so re-extracting the code does not delete them.
- A disconnect that recycles the VM loses `/content`. Run again from section 0, section 0b and section 3. The data cache on Drive avoids a new download when it verifies.

## Flags used

The notebook uses only flags that exist in `scripts/train_prepared.py --help`: `--config`, `--manifest`, `--checkpoint`, `--steps`, `--max-run-steps`, `--resume`, `--checkpoint-every`, `--precision {bf16,fp16}`. The trainer has no batch-size or context-window flag. Context length comes from the config file, so a smaller context needs a separate config file chosen by the user.

## Measured locally (before Colab)

These measurements were made on the development machine, not on Colab:

- `scripts/build_colab_notebook.py` output: notebook 101,639 bytes, 28 cells; embedded code zip 44,978 bytes, 24 files, sha256 `219282f06d1d043e502c56433dbc98d22f541a882af595667340f2b370b36531`. Two consecutive builds are byte-identical.
- `tests/test_build_colab_notebook.py`: 10 passed. The tests check nbformat validity, the committed notebook matching the builder, the embedded zip's sha256 and extraction, zip determinism, that the zip has no `data/` or caches and no local paths, that code cells parse ignoring magics, and that the notebook is within the size limit.
- The six tokenizer files alone, in a fresh `HF_HOME` with `HF_HUB_OFFLINE=1` and `local_files_only`, load with vocabulary 49,152 and a round trip succeeds. This used transformers 4.55.2; the notebook pins 5.24.0, which is not measured.
- WSL environment: Python 3.12.3, torch 2.9.1+cu128, triton 3.5.1, flash-linear-attention 0.5.2. `torch.optim.Muon` exists and a step runs on CPU and CUDA. FLA tests with `TRITON_F32_DEFAULT=ieee`: 9 passed on an RTX 3050.
- The earlier local data run (`data/fineweb-edu-50mb`, acquisition manifest dated 2026-11-22) used the same revision and the same caps and validation fraction as the notebook. It read 10,590 rows, 1 duplicate, 0 invalid; wrote 10,381 train and 207 validation documents (48,905,929 and 1,090,497 bytes of text). `scripts/verify_data.py` verified the prepared output: train 10,381 documents and 10,833,614 tokens; validation 207 documents and 237,109 tokens.

## Not verified

- Anything on a Colab T4: driver and CUDA compatibility of the cu128 wheels, the Colab Python version, the installed versions after the restart, and the notebook run itself.
- The Colab data download. `acquire_data.py --download` was not executed. The bytes transferred from Hugging Face are not measured; the cap applies to the written text.
- Reproducibility of the prepared manifest. The local prepared manifest records the input file paths, so a Colab run with `/content` paths will have a different manifest sha256 even if the shards are identical. The acquisition manifest contains a UTC timestamp, so it is not reproducible either. The shard and JSONL hashes are the comparable values. Not tested.
- `datasets` is installed unpinned. Its version is recorded in `results.json`, but its compatibility with the pinned stack is not measured.
- Tokenizer loading under the pinned `transformers==5.24.0` (measured only with 4.55.2).
- fp16 training on the T4 at all, including FLA kernels on sm75 and the GradScaler behaviour. This is the first thing the fit gate measures.
- Memory: whether the 196M candidate at context 512 fits in 15 GB with fp16 autocast. No peak has been measured for this configuration.
- Throughput: tokens per second is only measured by a Colab run. The notebook figure includes setup, compilation and checkpoint writes, so it is not steady-state throughput.
- Checkpoint size and Drive write time. An estimate is not a measurement; the first checkpoint written by a run records the real size.
- Validation loss. No evaluation script exists for the FLA checkpoint. `scripts/evaluate_data.py` reads only the 16-token local reference checkpoint from `scripts/train_local.py`, so `results.json` records validation loss as not measured.
- Resume equality. The resume gate checks that the resumed run completes and stops at the planned step. It does not compare losses bit for bit.
- Native Muon on the Colab build is only confirmed by the version gate, not by a Colab training step.

## Limits and known risks

- The BF16 path does not run on a T4. The notebook uses `fp16` by default and rejects `bf16` unless the GPU reports native BF16.
- The trainer refuses to overwrite a checkpoint without `--resume`, and refuses to resume with changed metadata (for example a different `--steps` horizon, config or precision). The notebook names the Drive checkpoint from `STEPS` and `PRECISION` to keep these apart.
- If the process dies between a chunk finishing and the progress file being written, the token count for that session can be overstated. Training state itself is unaffected because it comes from the checkpoint.
- The fp16 trainer stops after 16 consecutive skipped steps. A run that hits this stops with an error rather than continuing.
- The data is a 50 MB text sample for the first checkpoint, not the production corpus. It has no corpus-scale deduplication and no legal review beyond the dataset card metadata.

## Legacy helper

`scripts/package_colab.py` builds a Drive archive with the code, the prepared data and the tokenizer files. The notebook no longer uses it. It is kept, with its test, because `HANDOFF_PHASES.md` still refers to it.

## Decision for the user

After a Colab run, the user decides whether the measured memory, throughput and loss justify the next step. Any change of precision, config, steps or context is a manual edit in the notebook parameters, not an automatic fallback.
