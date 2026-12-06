# Rondo execution phases

## Scope and current limits

- Build the complete **~200M-parameter** hybrid from the first production step. The initial USD 6 is for an early, verified resumable checkpoint: cap GPU compute at USD 5 and reserve USD 1 for storage and overhead. Later approved funds continue that same production checkpoint; do not silently substitute a smaller model.
- Prefer an available **A40 or L40S**, selected using live prices and measured end-to-end tokens per dollar. Treat free Colab time as optional; verify its assigned GPU, runtime, driver, VRAM and storage. Colab does not guarantee an A40/L40S or a persistent session.
- The tiny synthetic reference passes its local smoke. On WSL with an RTX 3050, FLA 0.5.2, PyTorch 2.8.0+cu128 and Triton 3.4.0, seven FLA checks passed with `TRITON_F32_DEFAULT=ieee`; an additional forward/backward test passed for an isolated FLA layer with the candidate's 1056 width and 16 heads. With the default precision, two state comparisons failed their tolerance. A tiny FLA training, checkpoint resume and generation smoke also passed on CUDA. The single-source production trainer has CPU tests with a Muon stand-in; native Muon, production GPU integration and the real-data pipeline remain unverified. The provisional `configs/rondo-fla-200m.json` counts 196,014,881 unique parameters on meta; its vocabulary and full-model hardware fit remain unverified. No production throughput or model quality has been measured.

## Phase 0 — Local smoke and reference checks

Run from the project root in the CUDA-enabled project environment:

```text
python -m scripts.smoke_local --device cuda
python -m pytest tests -q
```

`smoke_local` performs 7 tiny optimizer steps on synthetic IDs: 4 before saving and 3 after loading the checkpoint, for **224 training-token exposures** total. It checks synthetic validation loss, then generates 4 tokens from the resumed model. Its checkpoint is temporary and deleted at exit. This exercises local train/save/resume/generate code only; it is neither a 200M run nor evidence of language quality. The current generator recomputes the full prefix for each token; cached decoding is not implemented.

**Gate:** the smoke completes with finite losses and a checkpoint reload. These checks validate only the reference path. Do not use its weights or checkpoint to initialize or resume production training.

## Phase 1 — Pin and integrate production FLA before training

1. On Linux/Colab, select and pin a compatible Python, PyTorch, CUDA/driver, Triton and FLA revision. Check the actual GPU and supported dtypes; do not assume a Colab runtime supports the chosen kernels.
2. Implement the production GDN with the pinned FLA layer. Compare its underlying gated-delta recurrence outputs, final state and input gradients with `gated_delta_rule` on identical projected inputs, within documented dtype-dependent tolerances; the simplified `ReferenceGDN` layer has different parameters and is not a full-layer parity oracle. Independently check production-layer parameter gradients, causality, chunk/state carry and finite values. Test independent recurrent state for each logical depth and compare full-sequence with token-by-token decoding. Investigate parity failures instead of silently relaxing tolerances.
3. Instantiate the complete ~200M model using the production FLA modules, then recalculate unique trainable parameters from that actual model. Count tied embeddings and shared core weights once; include the selected tokenizer and memory. Update or replace the reference-only estimate and record the actual total, components, optimizer-state estimate and context length.
4. Start production training from this FLA model at step zero. Never transfer weights from the simplified reference GDN checkpoint. Exercise production checkpoint save, reload, deterministic resume and generation before renting for a long run.

**Checkpoint safeguard:** save the model/config identity, tokenizer revision, hash version, FLA and dependency revisions, dtype, optimizer and scheduler, step/token counters, RNG states and exact data cursor. Refuse resume when architecture or required versions differ. Any migration needs a separate, tested converter, parity and resume checks, and a new output checkpoint; preserve the source checkpoint and never overwrite it.

**Gate:** recurrence parity tolerances and production-model count are recorded; the actual 200M FLA model fits, trains, saves, reloads and resumes on a compatible GPU. Until then, do not start the paid 200M run.

The local PyTorch 2.8.0 environment used to validate FLA does not provide `torch.optim.Muon`. The production optimizer rejects this environment rather than silently switching to AdamW. Before training, choose and validate a PyTorch/FLA combination that supplies native Muon; rerun FLA, BF16 and checkpoint tests under that exact combination.

The single-source trainer's uninterrupted versus capped/resumed path passed a tiny BF16 FLA GPU test using SGD explicitly substituted for Muon. This verifies integration only; it does not validate native Muon or the full model.

Run the local parity checks with `bash scripts/test_fla.sh`; the script sets the precision and local header paths used in the passing run. This verifies a tiny model, not the fit or throughput of the full configuration. The default TF32-enabled run remains outside the current tolerances; do not silently use it for the parity gate.

On the RTX 3050, the tiny FLA smoke also passed with BF16 autocast, including checkpoint continuation and generation. A BF16 recurrence test passed against the FP32 reference with output/state tolerances `rtol=0.05, atol=0.01` and gradient tolerances `rtol=0.1, atol=0.02`. These deliberately wider thresholds and one device do not establish parity across hardware. The smoke's 32 training tokens do not validate full-model memory, context 512, or convergence.

## Phase 2 — Reproducible real-data pipeline

The local JSONL prototype in `scripts/prepare_data.py` reads already-materialized documents and never fetches datasets. Its pinned SmolLM-135M tokenizer revision is `741998987a281c7f2bdeb0cecb39ae57446e71df`. A local offline test using this actual tokenizer and synthetic documents passed. The prototype is not the production-scale pipeline:

- Pin the SmolLM-135M tokenizer and revisions/licenses for FineWeb-Edu and the Python-Edu subset of SmolLM-Corpus. Split by document before deduplication; prepare a reproducible 95:5 mix by token count and keep text and Python validation separate.
- Pretokenize into shards and write a manifest with revisions, licenses/provenance, hashes, counts, split IDs and tokenizer identity. Do not publish raw source text by default.
- Start at context 512. Keep packing disabled until tests show document boundaries reset attention/GDN state and n-gram memory correctly and prevent shifted-label leakage. Record exact environment versions.
- Python-Edu publishes metadata rather than file contents: its official card requires a separate Software Heritage fetch and refers to The Stack v2 terms. Do not claim that this prototype downloads Python-Edu or verifies per-file rights. Confirm access, licenses and attribution before selecting data.
- The prototype preserves duplicate documents and keeps hashes in memory; it does not provide corpus-scale deduplication, 95:5 mixing or repository-level splits. Window cursors include the document and next-token offset and are tested locally; production training must still save and restore them together with model and optimizer state.

**Gate:** a clean environment can reproduce and verify the shards and manifest; train/validation are disjoint and boundary checks pass. The trainer consumes one prepared source, but production source acquisition, corpus-scale mixing and native-Muon training integration remain to be validated.

## Phase 3 — Optional free Colab preflight

After Phase 1, use Colab only if a compatible GPU is actually allocated. Record GPU, VRAM, BF16 support, CUDA/driver, FLA versions and Drive capacity. If it supplies an A40/L40S, preflight that exact device; otherwise record the actual device and do not infer A40/L40S results. Test the production FLA parity/gradient gates, 200M memory fit, checkpoint read-back and resume. Keep a verified Drive checkpoint and enough session time for save and reload; do not rely on ephemeral VM storage.

Colab availability, GPU model, runtime length and free storage are not guaranteed. A failed or unavailable preflight is not a quality or throughput result.

## Phase 4 — Paid pilot, initial checkpoint and continuation

1. Check live compute, storage and egress charges. On one selected A40 or L40S, run a **maximum 15-minute integration pilot**; count setup, retries, validation and saving against the USD 5 compute cap. Set a provider limit where available and keep time to save and shut down.
2. Use the real manifest and complete production FLA model. Verify finite forward/backward, optimizer update, resume and persistent checkpoint reload. Measure peak VRAM, setup/save/evaluation time, end-to-end tokens/s and cost, including data loading and optimizer work.
3. Derive the initial token target from measured end-to-end throughput and remaining budget. Keep fixed k=3 and full backpropagation for this checkpoint; use BF16 only when supported. Reserve time for validation, checkpoint verification and shutdown. Log tokens, loss, learning rate, gradients, non-finite values, memory, checkpoint time, hardware and spend.
4. Save full training state atomically where supported, keep the last verified copy, and verify every transfer by reloading. Resume interruptions from the exact scheduler, RNG and data position. Later funds continue the same FLA checkpoint; if the first schedule has ended, record a new segment and target explicitly while preserving optimizer state and cumulative counters. Do not switch to `ReferenceGDN` or silently migrate a checkpoint.
5. Colab may continue training only if it actually provides a compatible device and the exact production environment; copy and verify the full checkpoint and matching data, then save and reload from persistent Drive before the session ends.

**Stop gate:** if the production 200M model fails parity, fit, resume or persistent save within the pilot/cap, stop paid compute and report the measured blocker and remaining budget. Do not downsize without a new decision.

## Phase 5 — Validate and deliver

Reload the final available checkpoint, generate text and report reproducible held-out loss separately for text and Python, with retrieval on/off. Include the actual model count, config, tokenizer/data manifest, environment and FLA revisions, token count, logs, hardware and spend. State whether the initial schedule completed or the checkpoint is an early continuation point. A **224-token synthetic smoke run makes no quality claim**. Run broader pinned task evaluations only after the resumable base checkpoint, with separate time/funding; SFT, DPO and architecture ablations are separate experiments and checkpoints.
