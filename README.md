# Rondo

Rondo is an experimental causal language model combining gated delta recurrence, hashed n-gram memory and a shared transformer core. The current implementation is a small synthetic-data reference for local development, not a trained 200M model or a production training pipeline.

![Rondo architecture](docs/rondo-architecture.svg)

## Local checks

The existing Windows Anaconda base environment contains PyTorch CPU and pytest. From PowerShell in the project directory:

```powershell
& "$env:USERPROFILE\anaconda3\python.exe" -m pytest tests -q
& "$env:USERPROFILE\anaconda3\python.exe" scripts/count_params.py --config configs/rondo-200m.json
```

The existing `torch_gpu` environment provides CUDA PyTorch. From the project root, run synthetic training and resume the same checkpoint:

```powershell
& "$env:USERPROFILE\anaconda3\envs\torch_gpu\python.exe" -m scripts.train_local --device cuda --steps 3 --checkpoint runs/gpu-smoke.pt
& "$env:USERPROFILE\anaconda3\envs\torch_gpu\python.exe" -m scripts.train_local --device cuda --steps 5 --checkpoint runs/gpu-smoke.pt --resume
```

Here `--steps` is the total number of steps, not the number to add. These checkpoints are for the tiny reference model, not the final training format. No datasets are downloaded by the local tests.

To run the 224-token end-to-end synthetic smoke test on the local GPU:

```powershell
& "$env:USERPROFILE\anaconda3\envs\torch_gpu\python.exe" -m scripts.smoke_local --device cuda
```

The reference-only parameter estimate uses the simplified GDN and a provisional vocabulary. The FLA candidate in `configs/rondo-fla-200m.json` counts 196,014,881 unique parameters on the meta device; tokenizer selection and hardware fit remain unverified. `scripts.count_production` loads the pinned FLA layer before counting. `scripts.train_prepared` connects single-source windows, the optimizer, scheduler and compatibility-checked checkpoints; it is a scaffold, not yet validated with native Muon or full-scale training.

The Python-loop reference is for small correctness tests. On the RTX 3050 under WSL, seven FLA CUDA checks passed with `TRITON_F32_DEFAULT=ieee`, and a tiny synthetic FLA training, resume and generation smoke passed. Default precision failed two state tolerances, and Windows Triton did not compile the kernel. Full production training, data preparation and cached generation remain unverified.

In WSL, run `bash scripts/test_fla.sh` for the validated IEEE-precision parity checks. For the small production smoke, set the local Python header paths and Triton cache as in that script, then run `.venv-linux/bin/python -m scripts.smoke_fla --device cuda`. A CPU test that mocks FLA does not establish GPU kernel compatibility. The production smoke uses synthetic tokens and a temporary checkpoint; its default model is small. Do not run the provisional 200M configuration on a 4 GB GPU.

See [PHASES.md](PHASES.md) for the execution plan and [BITACORA.md](BITACORA.md) for the work log.

## Local data prototype

`python -m scripts.prepare_data --help` describes preparation of existing JSONL documents. The default tokenizer is the SmolLM-135M snapshot `741998987a281c7f2bdeb0cecb39ae57446e71df` and loads from the local Hugging Face cache only. The prototype does not download datasets, retrieve Python-Edu file contents, mix corpora, deduplicate a corpus, or pack documents. Its window iterator tracks document and token offsets for resumption, but is not yet connected to production training. See Phase 2 before using real data.

Run `python -m scripts.verify_data <prepared-directory>` to check manifest structure, shard hashes, counts, and exact-document separation between splits before using a prepared dataset.

For the tokenizer files cached in this workspace, set `HF_HOME="$PWD/data/hf-home"` and `HF_HUB_OFFLINE=1` in WSL. To verify the real cached tokenizer against synthetic text without network access, also set `RONDO_REAL_TOKENIZER=1` and run `.venv-linux/bin/python -m pytest tests/test_tokenizer_offline.py -q`. These files contain tokenizer assets and model configuration only, not model weights or datasets.
