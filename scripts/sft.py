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
from rondo.inference import load_model_for_inference
from rondo.optim import build_optimizer, build_wsd_scheduler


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


def split_examples(rows, fraction):
    if not math.isfinite(fraction) or not 0 <= fraction < 1:
        raise ValueError('val-fraction must be in [0, 1)')
    train, val = [], []
    for row in rows:
        key = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
        value = int.from_bytes(hashlib.sha256(key.encode('utf-8')).digest()[:8], 'big') / 2**64
        (val if value < fraction else train).append(row)
    if not train:
        raise ValueError('no training examples after validation split')
    return train, val


def response_logp(model, encoded, device):
    ids, labels = encoded
    inputs = torch.tensor(ids[:-1], dtype=torch.long, device=device).unsqueeze(0)
    targets = torch.tensor(labels[1:], dtype=torch.long, device=device)
    if not (targets != -100).any():
        raise ValueError('example has no predictable assistant tokens after truncation')
    context = torch.autocast('cuda', dtype=torch.bfloat16) if torch.device(device).type == 'cuda' else nullcontext()
    with context:
        logits = model(inputs)[0].float()
    mask = targets != -100
    values = F.log_softmax(logits, dim=-1)[mask, targets[mask]]
    return values.sum(), int(mask.sum())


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
    if any(x < 1 for x in (args.accum_steps, args.log_every, args.save_every, args.epochs)) or args.eval_every < 0:
        raise ValueError('step intervals and epochs must be positive; eval-every must be nonnegative')
    if args.steps is not None and args.steps < 1:
        raise ValueError('steps must be positive')
    if not math.isfinite(args.lr_adamw) or args.lr_adamw <= 0 or not math.isfinite(args.lr_muon) or args.lr_muon <= 0:
        raise ValueError('learning rates must be finite and positive')
    if mode == 'dpo' and (not math.isfinite(args.beta) or args.beta <= 0):
        raise ValueError('beta must be finite and positive')
    source = args.pretrained if mode == 'sft' else args.sft
    inputs = {Path(source).resolve(), Path(args.data).resolve(), Path(args.config).resolve()}
    if Path(args.output).resolve() in inputs:
        raise ValueError('output must differ from the input checkpoint, config, and data')
    if args.log_file and Path(args.log_file).resolve() in inputs | {Path(args.output).resolve()}:
        raise ValueError('log file must differ from checkpoint and data paths')
    if mode == 'dpo':
        checkpoint = torch.load(source, map_location='cpu', weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get('format') != 'rondo-sft-1':
            raise ValueError('DPO requires a rondo-sft-1 checkpoint')
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda' and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise ValueError('CUDA with native bf16 support is required')
    model = load_model_for_inference(source, args.config, device)
    tokenizer = load_local_tokenizer()
    if mode == 'dpo':
        import copy
        from scripts.dpo import encode_pair, dpo_loss
        reference = copy.deepcopy(model).eval().requires_grad_(False)
        encode = lambda row: encode_pair(tokenizer, row, config['context_length'])
    else:
        encode = lambda row: encode_conversation(tokenizer, row.get('messages'), config['context_length'])
    train_rows, val_rows = split_examples(read_examples(args.data), args.val_fraction)
    def prepare(rows):
        result = []
        for row in rows:
            item = encode(row)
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
    groups = len(training) * args.epochs // args.accum_steps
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
                'data_sha256': sha256(args.data), 'pretrained_sha256': sha256(source), 'steps': 0}
    if mode == 'dpo':
        metadata['sft_sha256'] = metadata['pretrained_sha256']
    def save(step):
        nonlocal saved_seconds, log_time
        before = time.monotonic()
        metadata['steps'] = step
        atomic_save(args.output, {'format': f'rondo-{mode}-1', 'model': model.state_dict(), 'metadata': metadata})
        duration = time.monotonic() - before
        saved_seconds += duration
        log_time += duration
    def measure(item):
        if mode == 'sft':
            score, count = response_logp(model, item, device)
            return -score / count, count, {}
        chosen, rejected = item
        pc, nc = response_logp(model, chosen, device)
        pr, nr = response_logp(model, rejected, device)
        with torch.no_grad():
            rc, _ = response_logp(reference, chosen, device)
            rr, _ = response_logp(reference, rejected, device)
        loss, margin, accuracy = dpo_loss(pc, pr, rc, rr, args.beta)
        return loss, nc + nr, {'reward_margin': margin.item(), 'reward_accuracy': accuracy.item()}
    start = time.monotonic()
    log_time, logged_tokens, tokens, last_logged, last_val, saved_seconds = start, 0, 0, 0, 0, 0.0
    def write(record):
        if args.log_file:
            path = Path(args.log_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a', encoding='utf-8') as handle:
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
                results = [measure(item) for item in validation]
        finally:
            torch.set_rng_state(cpu_rng)
            random.setstate(python_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            model.train(was_training)
        loss = sum(x[0].item() for x in results) / len(results)
        record = {'type': 'val', 'step': step, 'val_loss': loss,
                  'val_tokens': sum(x[1] for x in results), 'val_ppl': math.exp(min(loss, 700))}
        if mode == 'dpo':
            record.update({key: sum(x[2][key] for x in results) / len(results) for key in ('reward_margin', 'reward_accuracy')})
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
               'peak_mem_gb': torch.cuda.max_memory_allocated(device) / 1e9 if device.type == 'cuda' else 0.0, **metrics})
        log_time, logged_tokens, last_logged = now, tokens, step
    model.train()
    ordered = []
    for _ in range(args.epochs):
        shuffled = list(training)
        random.shuffle(shuffled)
        ordered.extend(shuffled)
    for step in range(1, total + 1):
        optimizer.zero_grad(set_to_none=True)
        results = []
        for item in ordered[(step-1)*args.accum_steps:step*args.accum_steps]:
            loss, count, metrics = measure(item)
            if not torch.isfinite(loss):
                raise RuntimeError('non-finite loss')
            (loss / args.accum_steps).backward()
            results.append((loss.item(), count, metrics))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if scheduler:
            scheduler.step()
        tokens += sum(x[1] for x in results)
        mean_loss = sum(x[0] for x in results) / len(results)
        metrics = {key: sum(x[2][key] for x in results) / len(results) for key in results[0][2]}
        if step % args.log_every == 0:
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
    # Smaller rates reduce disruption to pretrained weights during SFT.
    parser.add_argument('--lr-muon', type=float, default=0.005)
    parser.add_argument('--lr-adamw', type=float, default=1e-4 if mode == 'sft' else 5e-7)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--log-file')
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--val-fraction', type=float, default=0.02)
    parser.add_argument('--eval-every', type=int, default=0)
    parser.add_argument('--save-every', type=int, default=100)
    parser.add_argument('--precision', choices=['bf16'], default='bf16')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    if mode == 'dpo':
        parser.add_argument('--beta', type=float, default=0.1)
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
