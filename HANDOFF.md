# Rondo — engineering handoff

**Superseding direction:** The target is a 200M-class model from the first training run. The initial USD 6 buys an early resumable checkpoint, not a separate completed model; later funds continue that exact run. Use local synthetic tests and, when available, free Colab GPU time for Linux integration and potentially continued training. Prefer A40 or L40S for paid training. PHASES.md is the current execution plan; any conflicting 50M or finished-run budget guidance below is historical.

**Decision, 2026-11-21:** build the complete small hybrid first. USD 6 is the reported available credit; USD 50 is a separate funding scenario, not permission to spend. No throughput, quality or scaling result has been measured. The owner directs and interprets experiments; coding agents implement them. Keep code and technical documentation in English.

## What to build

Train a dense causal language model from scratch. The first deliverable is a downloadable checkpoint that generates text, resumes training, and has a reproducible validation score. It is not a competitive chatbot. Preserve all three mechanisms in the first complete model; defer expensive comparisons until after that checkpoint exists.

| Stage | Initial design |
|---|---|
| Input | Existing tokenizer from [SmolLM-135M](https://huggingface.co/HuggingFaceTB/SmolLM-135M); pin revision, verify vocabulary, special tokens and license. Tie input and output weights. |
| Conditional memory | Hash causal bigrams and trigrams into disjoint embedding buckets using deterministic, versioned hashes. Combine retrieved features, project to model width and add through a learned gate. Never cross document boundaries. |
| Prelude / core / coda | Two unshared layers, then a shared four-layer core (GDN, GDN, GDN, global causal attention), then two unshared layers. Use GDN/GDN in the prelude and GDN/attention in the coda for a 3:1 ratio over the full forward pass. |
| Recurrence | Reinject the prelude output at each core entry. Start with fixed k=3, full backpropagation; this isolates kernel and resume bugs. Keep independent temporal GDN states and attention caches per logical depth during decoding, despite shared weights. |
| Layers | Pre-RMSNorm, bias-free projections and SwiGLU; RoPE and QK normalization on attention. Use [FLA](https://github.com/fla-org/flash-linear-attention) chunked GDN and PyTorch SDPA. Test fused kernels against a small reference. |

Target roughly 50M unique parameters for the pilot, not 50M per loop. Choose widths after counting actual trainable tensors, including tokenizer embeddings and memory. Start with **~5% memory**, an experimental allocation, not an optimum. Keep an off switch. At 200M total, treat 150M backbone + 50M memory as an alternative, not a requirement: a large table can look impressive while most rows receive few updates. Report unique parameters, rows touched, bucket collisions, gate distribution and validation loss with retrieval disabled. A gate alone does not demonstrate utility. [Engram](https://github.com/deepseek-ai/Engram) motivates testing conditional memory, not any universal allocation.

The central loop follows the question studied by [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/); variable depth and truncated gradients are closer to [Huginn](https://arxiv.org/abs/2502.05171). Rondo is not a reproduction of either model. After the fixed-depth checkpoint, compare with random k per batch (uniform 1–8 has mean **4.5**, not 4), backpropagating through the last min(k, 3) passes. Preserve a differentiable reinjection path to the prelude. Evaluate held-out loss and task accuracy at k=1,2,3,4,8 alongside latency; extra iterations need not help.

The [Qwen3.8-Flash-Next report](https://arxiv.org/abs/2608.30320) is a reference for hybrid sequence mixing and lexical embeddings, not a compute or quality baseline for this small dense model. Use ordinary global attention in Rondo, not Qwen's full attention stack.

## Training and data

Use [nanochat](https://github.com/karpathy/nanochat) as a pipeline reference, not a throughput promise. Start with a pinned, document-disjoint 95:5 mixture by token count of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) and the Python-Edu subset of [SmolLM-Corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus). This ratio is a starting choice. Preserve provenance and source license metadata, deduplicate validation, and publish a shard manifest rather than raw source text. Pretokenize before renting compute. Start at context 512; validate packing boundaries for attention, GDN state, n-grams and shifted labels before enabling multi-document packing.

Train in BF16, with Muon on eligible hidden matrices and AdamW on embeddings, memory, norms, head and other ineligible tensors. Deduplicate tied weights in optimizer groups. Use dense AdamW-compatible memory gradients for v1; budget optimizer states for the full table. Set a warmup–stable–decay schedule against the **actual** token target, leaving time to finish decay. Benchmark torch.compile after eager correctness; avoid recompilation on variable depth. Track gradient norms and non-finite values before considering z-loss. Log tokens, loss, k, steps/s, peak memory, checkpoint time and cost locally; mirror to W&B. Save model, optimizers, schedule, RNGs and data cursor atomically to persistent storage; verify restoration and periodic private HF Hub backup.

## Compute and funding gate

Do not estimate FLOPs as six times all stored weights. Let F be measured/estimated forward FLOPs per token for the core at the chosen sequence length, B its backward FLOPs, b the gradient depth and S the non-core training cost. Estimate **S + E[k] F + E[min(k,b)] B** per token; account separately for recomputation, if enabled. S includes vocabulary logits and gradients. Include GDN scans, global attention and projections; embedding lookup is not a dense multiply through the whole table. Record unsupported profiler operations and the counting convention. For payment decisions use end-to-end throughput, including data and optimizer steps.

| Funding | Decision |
|---|---|
| USD 6 available | Cap compute at USD 5 and reserve USD 1 for storage/overhead. At the listed A40 rate of USD 0.59/h that is at most 8.47 compute hours. Start with a 15-minute integration pilot. Target a finished 50M-class checkpoint; choose the token count after profiling. Do not launch the 200M job. |
| USD 50 funded | Caps: USD 3 smoke, USD 15 base training, USD 5 post-training, USD 2 evaluations; retain USD 25 for storage, retries or separately approved extensions. Measure the **200M shape** before committing. A short 200M checkpoint is feasible in principle, not necessarily well trained. |

At USD 15 and the listed H100 PCIe rate of USD 2.89/h, 5.19 hours are available before overhead. Completing 100M tokens requires **5,352 tokens/s**; 1B requires **53,519 tokens/s**; 4B requires **214,075 tokens/s**. These are thresholds, not forecasts or quality targets. Reserve at least 15% of time for setup, evaluation and saving; divide thresholds by 0.85. Recompute at checkout. At A40/L40S/A100 PCIe/H100 PCIe rates of 0.59/1.09/2.09/2.89 USD/h, the latter three need 1.85x/3.54x/4.90x A40 throughput to break even. Hardware compatibility and actual tokens per dollar decide; do not rent every SKU. [Runpod Pods pricing](https://www.runpod.io/pricing).

## Milestones and stop conditions

1. **Local correctness:** causal prefix invariance, shared parameter identity, hash determinism, packed vs isolated documents, full-sequence vs cached decoding and deterministic resume on a tiny fixture. Overfit one batch. Repeat numerical checks with the actual GPU kernels before a long run.
2. **Complete small model:** train, interrupt, restore, finish decay, generate text, reload exported checkpoint and score held-out text and Python separately. Publish config, data manifest, environment, logs and cost. Stop if resume or causal tests fail.
3. **200M base, conditional:** proceed only with funding and a profile-derived token target. If too few tokens fit to justify the larger model, train the small model longer. Report tokens per unique backbone parameter and effective compute, not just the model name.
4. **Base evaluation:** pin lm-eval-harness revision, task versions, prompts, seeds and shot counts. Start with HellaSwag, ARC-Easy and PIQA; add LAMBADA and controlled needle retrieval with length/depth sweeps. Use GPT-2 Small, Pythia-160M and SmolLM-135M as contextual references, not compute-matched competitors. Use bits/byte rather than raw perplexity across tokenizers. HumanEval is optional and generated code must run in isolation.
5. **Post-training, separate checkpoints:** SFT on a pinned, license-reviewed Smol-SmolTalk split. Add short DPO only with verified preference pairs, a frozen reference and a held-out preference test. Keep the style demo separate: use original or explicitly licensed material, not an assumed public-domain Camus edition or translation. Evaluate blind.
6. **Research after delivery:** at small scale compare dense baseline, GDN only, memory only, loop only and full model at matched estimated training FLOPs. Include full-minus-memory to isolate the memory decision within the actual hybrid. Record wall cost and token exposure. Compare memory budgets only if loss gains survive a second seed and justify cost. Publish negative results; consider 430M only after evidence and new funding.

**Open until measured:** width/head dimensions for each size, exact bucket allocation, best k distribution, effective training throughput, final token target and justified GPU choice. No scaling or novelty claim follows from a single short run.
