"""Fine-tune on ChatML conversations without packing separate examples."""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rondo.chat import encode_conversation
from rondo.data import TOKENIZER_REVISION, load_local_tokenizer
from rondo.depth import mixed_depths, validate_cycle
from rondo.inference import load_model_for_inference
from rondo.model import RondoLM
from rondo.optim import build_optimizer, build_wsd_scheduler
from rondo.progress import emit, progress_line


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_examples(path):
    rows = []
    with Path(path).open(encoding='utf-8') as source:
        for number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('expected object')
                rows.append(row)
            except (ValueError, TypeError) as exc:
                raise ValueError(f'invalid JSONL at {path}:{number}: {exc}') from exc
    if not rows:
        raise ValueError('data JSONL is empty')
    return rows


def prompt_key(row):
    """Group SFT and preference variants by the first user turn, independent of the answer."""
    messages = row.get('prompt') or row.get('messages') or []
    for message in messages:
        if isinstance(message, dict) and message.get('role') == 'user' and isinstance(message.get('content'), str):
            return ' '.join(message['content'].split()).casefold()
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def split_examples(rows, fraction):
    if not math.isfinite(fraction) or not 0 <= fraction < 1:
        raise ValueError('val-fraction must be in [0, 1)')
    train, val = [], []
    for row in rows:
        key = prompt_key(row)
        value = int.from_bytes(hashlib.sha256(key.encode('utf-8')).digest()[:8], 'big') / 2**64
        (val if value < fraction else train).append(row)
    if not train:
        raise ValueError('no training examples after validation split')
    return train, val


def response_logp(model, encoded, device):
    scores, counts = batch_response_logp(model, [encoded], device)
    return scores[0], counts[0]


def batch_response_logp(model, examples, device, *, loops=None, per_token=False, temperature=1.0):
    if not examples:
        raise ValueError('batch must not be empty')
    counts = [sum(label != -100 for label in labels[1:]) for _, labels in examples]
    if any(count == 0 for count in counts):
        raise ValueError('example has no predictable assistant tokens after truncation')
    width = max(len(ids) - 1 for ids, _ in examples)
    inputs = torch.tensor([ids[:-1] + [0] * (width - len(ids) + 1) for ids, _ in examples],
                          dtype=torch.long, device=device)
    context = torch.autocast('cuda', dtype=torch.bfloat16) if torch.device(device).type == 'cuda' else nullcontext()
    if isinstance(model, RondoLM):
        # Only assistant positions need a 49k-way output distribution. Exclude
        # prompts, ignored chat headers and padding before the tied projection.
        selected = [(i, j, label) for i, (_, labels) in enumerate(examples)
                    for j, label in enumerate(labels[1:]) if label != -100]
        rows, columns, labels = torch.tensor(selected, dtype=torch.long, device=device).T
        with context:
            hidden = model.forward_features(inputs, loops=loops)
            logits = model.lm_head(hidden[rows, columns])
        losses = F.cross_entropy(logits.float() / temperature if temperature != 1 else logits.float(),
                                 labels, reduction='none')
        if per_token:
            return -losses, counts
        return -torch.stack([part.sum() for part in losses.split(counts)]), counts
    targets = torch.tensor([labels[1:] + [-100] * (width - len(labels) + 1) for _, labels in examples],
                           dtype=torch.long, device=device)
    with context:
        logits = (model(inputs) if loops is None else model(inputs, loops=loops)).float()
    losses = F.cross_entropy(logits.transpose(1, 2) / temperature, targets, ignore_index=-100, reduction='none')
    if per_token:
        return -losses[targets != -100], counts
    return -losses.sum(dim=1), counts


def atomic_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.' + path.name, suffix='.tmp', dir=path.parent)
    os.close(fd)
    try:
        torch.save(payload, temp)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def train(args, *, mode='sft'):
    if any(x < 1 for x in (args.accum_steps, args.micro_batch, args.log_every, args.save_every, args.epochs)) or args.eval_every < 0:
        raise ValueError('step intervals and epochs must be positive; eval-every must be nonnegative')
    if args.steps is not None and args.steps < 1:
        raise ValueError('steps must be positive')
    if not math.isfinite(args.lr_adamw) or args.lr_adamw <= 0 or not math.isfinite(args.lr_muon) or args.lr_muon <= 0:
        raise ValueError('learning rates must be finite and positive')
    if mode == 'dpo' and (not math.isfinite(args.beta) or args.beta <= 0):
        raise ValueError('beta must be finite and positive')
    if mode == 'dpo' and args.warmup_steps < 0:
        raise ValueError('warmup-steps must be nonnegative')
    source = args.pretrained if mode == 'sft' else args.sft
    inputs = {Path(source).resolve(), Path(args.data).resolve(), Path(args.config).resolve()}
    if args.validation:
        inputs.add(Path(args.validation).resolve())
    if Path(args.output).resolve() in inputs:
        raise ValueError('output must differ from the input checkpoint, config, and data')
    if args.log_file and Path(args.log_file).resolve() in inputs | {Path(args.output).resolve()}:
        raise ValueError('log file must differ from checkpoint and data paths')
    if mode == 'dpo':
        checkpoint = torch.load(source, map_location='cpu', weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get('format') != 'rondo-sft-1':
            raise ValueError('DPO requires a rondo-sft-1 checkpoint')
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    if args.depth_cycle:
        validate_cycle(args.depth_cycle, config.get('loops', 1))
    elif args.mix_depths and (config.get('loops', 1) < 2 or args.accum_steps < config['loops']):
        raise ValueError('mix-depths requires at least two loops and accum-steps >= loops')
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda' and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise ValueError('CUDA with native bf16 support is required')
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    model = load_model_for_inference(source, args.config, device)
    tokenizer = load_local_tokenizer()
    # One token of lookahead lets the Spanish recipe detect an accidentally
    # truncated answer even if tokenization changed between environments.
    max_len = config['context_length'] + int(args.full_context_only)
    if mode == 'dpo':
        import copy
        from scripts.dpo import encode_pair, dpo_loss
        reference = copy.deepcopy(model).eval().requires_grad_(False)
        encode = lambda row: encode_pair(tokenizer, row, max_len)
    else:
        encode = lambda row: encode_conversation(tokenizer, row.get('messages'), max_len)
    if args.validation:
        train_rows, val_rows = read_examples(args.data), read_examples(args.validation)
        if set(map(prompt_key, train_rows)).intersection(map(prompt_key, val_rows)):
            raise ValueError('training and validation prompts overlap')
    else:
        train_rows, val_rows = split_examples(read_examples(args.data), args.val_fraction)
    def prepare(rows):
        result = []
        for row in rows:
            item = encode(row)
            if args.full_context_only:
                sequences = [item] if mode == 'sft' else item
                if not sequences or any(not part or len(part[0]) >= max_len for part in sequences):
                    raise ValueError(f'{mode}: empty or over-context example. Refilter with the training tokenizer')
            if mode == 'sft' and item is not None and not any(x != -100 for x in item[1][1:]):
                item = None
            if item is not None:
                result.append(item)
        return result
    training, validation = prepare(train_rows), prepare(val_rows)
    if not training:
        raise ValueError('no usable training conversations after truncation')
    if args.eval_every and not validation:
        raise ValueError('validation split has no usable examples')
    samples_per_step = args.micro_batch * args.accum_steps
    groups = len(training) * args.epochs // samples_per_step
    total = min(args.steps, groups) if args.steps is not None else groups
    if total < 1:
        raise ValueError('not enough examples for one accumulation group')
    if mode == 'sft':
        optimizer = build_optimizer(model, muon_lr=args.lr_muon, adamw_lr=args.lr_adamw)
        scheduler = build_wsd_scheduler(optimizer, total_steps=total, warmup_steps=0, decay_steps=max(1, total // 10))
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr_adamw)
        scheduler = None
    metadata = {'config': config, 'tokenizer_revision': TOKENIZER_REVISION,
                'mix_depths': bool(args.mix_depths or args.depth_cycle), 'depth_cycle': args.depth_cycle,
                'full_context_only': args.full_context_only,
                'seed': args.seed, 'split': 'first_user_v1', 'val_fraction': args.val_fraction,
                'data_sha256': sha256(args.data), 'pretrained_sha256': sha256(source), 'steps': 0}
    if args.validation:
        metadata.update(split='explicit', validation_sha256=sha256(args.validation), val_fraction=None)
    if mode == 'dpo':
        metadata['sft_sha256'] = metadata['pretrained_sha256']
        metadata.update(lr_adamw=args.lr_adamw, warmup_steps=min(total, args.warmup_steps))
    def save(step):
        nonlocal saved_seconds, log_time
        before = time.monotonic()
        metadata['steps'] = step
        atomic_save(args.output, {'format': f'rondo-{mode}-1', 'model': model.state_dict(), 'metadata': metadata})
        duration = time.monotonic() - before
        saved_seconds += duration
        log_time += duration
    def measure(items, loops=None):
        if mode == 'sft':
            scores, counts = batch_response_logp(model, items, device, loops=loops)
            return -scores, counts, {}
        examples = [item[0] for item in items] + [item[1] for item in items]
        policy, counts = batch_response_logp(model, examples, device, loops=loops)
        with torch.no_grad():
            ref, _ = batch_response_logp(reference, examples, device, loops=loops)
        size = len(items)
        loss, margin, accuracy = dpo_loss(policy[:size], policy[size:], ref[:size], ref[size:], args.beta)
        return loss, [counts[i] + counts[i + size] for i in range(size)], {'reward_margin': margin, 'reward_accuracy': accuracy}
    start = time.monotonic()
    log_time, logged_tokens, tokens, last_logged, last_val, saved_seconds = start, 0, 0, 0, 0, 0.0
    def write(record):
        if args.log_file:
            path = Path(args.log_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a', encoding='utf-8', newline='\n') as handle:
                handle.write(json.dumps(record, allow_nan=False) + '\n')
                handle.flush()
    def evaluate(step):
        nonlocal last_val
        was_training = model.training
        cpu_rng = torch.get_rng_state()
        python_rng = random.getstate()
        cuda_rng = torch.cuda.get_rng_state_all() if device.type == 'cuda' else None
        model.eval()
        try:
            with torch.no_grad():
                results = [measure(validation[i:i + args.micro_batch])
                           for i in range(0, len(validation), args.micro_batch)]
        finally:
            torch.set_rng_state(cpu_rng)
            random.setstate(python_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            model.train(was_training)
        val_tokens = sum(sum(x[1]) for x in results)
        denominator = val_tokens if mode == 'sft' else len(validation)
        loss = sum(values.sum().item() for values, _, _ in results) / denominator
        record = {'type': 'val', 'step': step, 'val_loss': loss,
                  'val_tokens': val_tokens, 'val_examples': len(validation)}
        if mode == 'sft':
            record['val_ppl'] = math.exp(min(loss, 700))
        else:
            record.update({key: sum(x[2][key].sum().item() for x in results) / len(validation)
                           for key in ('reward_margin', 'reward_accuracy')})
        write(record)
        last_val = step
    def log(step, loss, norm, metrics):
        nonlocal log_time, logged_tokens, last_logged
        now = time.monotonic()
        rates = [g['lr'] for g in optimizer.param_groups]
        write({'type': 'train', 'step': step, 'loss': loss, 'muon_lr': rates[0] if mode == 'sft' and len(rates) > 1 else 0.0,
               'adamw_lr': rates[-1], 'grad_norm': float(norm), 'trained_tokens': tokens,
               'tokens_per_sec': (tokens - logged_tokens) / max(now - log_time, 1e-9),
               'elapsed_s': now - start - saved_seconds, 'skipped_steps': 0,
               'peak_mem_gb': torch.cuda.max_memory_allocated(device) / 1e9 if device.type == 'cuda' else 0.0,
               'micro_batch': args.micro_batch, 'samples_per_step': samples_per_step, **metrics})
        emit(progress_line(mode, step, total, now - start - saved_seconds,
                           f"loss {loss:.4f} | {(tokens - logged_tokens) / max(now - log_time, 1e-9):,.0f} tok/s | gnorm {float(norm):.2f}"))
        log_time, logged_tokens, last_logged = now, tokens, step
    model.train()
    ordered = []
    for _ in range(args.epochs):
        shuffled = list(training)
        random.shuffle(shuffled)
        ordered.extend(shuffled)
    for step in range(1, total + 1):
        if mode == 'dpo' and step <= metadata['warmup_steps']:
            optimizer.param_groups[0]['lr'] = args.lr_adamw * step / metadata['warmup_steps']
        optimizer.zero_grad(set_to_none=True)
        group = ordered[(step-1)*samples_per_step:step*samples_per_step]
        group_tokens = sum(sum(label != -100 for label in item[1][1:]) for item in group) if mode == 'sft' else 0
        results = []
        depths = (mixed_depths(step - 1, args.accum_steps, config['loops'], args.depth_cycle)
                  if metadata['mix_depths'] else [None] * args.accum_steps)
        for i in range(0, len(group), args.micro_batch):
            depth = depths[i // args.micro_batch]
            losses, counts, metrics = measure(group[i:i + args.micro_batch], depth)
            loss = losses.sum() / (group_tokens if mode == 'sft' else samples_per_step)
            torch._assert_async(torch.isfinite(loss), 'non-finite loss')
            loss.backward()
            results.append((loss.detach(), sum(counts), metrics))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch._assert_async(torch.isfinite(norm), 'non-finite gradient norm')
        optimizer.step()
        if scheduler:
            scheduler.step()
        tokens += sum(x[1] for x in results)
        if step % args.log_every == 0 or step == total:
            mean_loss = sum(x[0] for x in results).item()
            metrics = {key: (sum(x[2][key].sum() for x in results) / samples_per_step).item()
                       for key in results[0][2]}
            log(step, mean_loss, norm, metrics)
        if args.eval_every and step % args.eval_every == 0:
            evaluate(step)
        if step % args.save_every == 0:
            save(step)
    if last_logged != total:
        log(total, mean_loss, norm, metrics)
    if args.eval_every and last_val != total:
        evaluate(total)
    if total % args.save_every:
        save(total)
    return {'steps': total, 'trained_tokens': tokens}


def parser_for(mode):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('config', 'data', 'output'):
        parser.add_argument('--' + flag, required=True)
    parser.add_argument('--pretrained' if mode == 'sft' else '--sft', required=True)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--accum-steps', type=int, default=1)
    parser.add_argument('--mix-depths', action='store_true', help='rotate depths within each optimizer update')
    parser.add_argument('--depth-cycle', type=int, nargs='+', help='custom recurring microbatch depths')
    parser.add_argument('--full-context-only', action='store_true', help='reject examples that would be truncated')
    parser.add_argument('--micro-batch', type=int, default=1)
    # Smaller rates reduce disruption to pretrained weights during SFT.
    parser.add_argument('--lr-muon', type=float, default=0.005)
    parser.add_argument('--lr-adamw', type=float, default=1e-4 if mode == 'sft' else 5e-6)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--log-file')
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--val-fraction', type=float, default=0.02)
    parser.add_argument('--validation', help='explicit validation JSONL instead of hash split')
    parser.add_argument('--eval-every', type=int, default=0)
    parser.add_argument('--save-every', type=int, default=100)
    parser.add_argument('--precision', choices=['bf16'], default='bf16')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    if mode == 'dpo':
        parser.add_argument('--beta', type=float, default=0.1)
        parser.add_argument('--warmup-steps', type=int, default=10)
    return parser


def main():
    parser = parser_for('sft')
    args = parser.parse_args()
    try:
        print(json.dumps(train(args)))
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
