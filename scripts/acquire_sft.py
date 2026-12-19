"""Plan or stream a bounded SFT or preference dataset into JSONL."""

import argparse
import hashlib
import itertools
import json
import os
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rondo.chat import _validate


def normalize(row, format):
    if not isinstance(row, dict):
        raise ValueError('row must be an object')
    if format == 'sft':
        messages = row.get('messages')
        _validate(messages)
        return {'messages': messages}
    chosen, rejected = row.get('chosen'), row.get('rejected')
    prompt = row.get('prompt')
    if isinstance(chosen, list) and isinstance(rejected, list):
        _validate(chosen)
        _validate(rejected)
        if chosen[-1]['role'] != 'assistant' or rejected[-1]['role'] != 'assistant' or chosen[:-1] != rejected[:-1]:
            raise ValueError('preference conversations must share a prompt and end in assistant replies')
        # ALIA stores the common prompt separately and only the two
        # assistant replies in chosen/rejected. UltraFeedback includes it.
        shared = chosen[:-1]
        if shared:
            prompt = shared
        chosen, rejected = chosen[-1]['content'], rejected[-1]['content']
    _validate(prompt)
    if any(not isinstance(x, str) or not x.strip() for x in (chosen, rejected)):
        raise ValueError('preference answers must be non-empty strings')
    return {'prompt': prompt, 'chosen': chosen, 'rejected': rejected}


def acquire(rows, output, *, repo, config, revision, split, license, max_examples, format, metadata=None, keep_answer=False):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = output.with_name(output.name + '.manifest.json')
    if output.exists() or manifest_path.exists():
        raise FileExistsError('output or manifest already exists')
    fd, temp = tempfile.mkstemp(prefix='.' + output.name, suffix='.tmp', dir=output.parent)
    counts = {'read': 0, 'invalid': 0, 'written': 0}
    digest = hashlib.sha256()
    try:
        with os.fdopen(fd, 'wb') as handle:
            for row in itertools.islice(rows, max_examples):
                counts['read'] += 1
                try:
                    item = normalize(row, format)
                    if keep_answer:
                        item['answer'] = row['answer']
                    encoded = (json.dumps(item, ensure_ascii=False) + '\n').encode('utf-8')
                except (ValueError, TypeError, UnicodeEncodeError):
                    counts['invalid'] += 1
                    continue
                handle.write(encoded)
                digest.update(encoded)
                counts['written'] += 1
            handle.flush()
            os.fsync(handle.fileno())
        manifest = {'repo': repo, 'config': config, 'revision': revision, 'split': split,
                    'license': license, 'format': format, 'max_examples': max_examples,
                    'counts': counts, 'sha256': digest.hexdigest()}
        if metadata is not None:
            manifest['acquisition'] = metadata
        os.replace(temp, output)
        try:
            with manifest_path.open('x', encoding='utf-8', newline='\n' if metadata is not None else None) as handle:
                json.dump(manifest, handle, ensure_ascii=False, indent=2)
                handle.write('\n')
        except Exception:
            output.unlink()
            raise
        return manifest
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        'Suggested SFT: HuggingFaceTB/smol-smoltalk (declared apache-2.0). '
        'Suggested DPO: HuggingFaceH4/ultrafeedback_binarized --split train_prefs '
        '--format preference (declared mit). Choose and verify --revision yourself.'))
    parser.add_argument('--repo', required=True)
    parser.add_argument('--config')
    parser.add_argument('--revision', required=True)
    parser.add_argument('--split', default='train')
    parser.add_argument('--max-examples', type=int, required=True)
    parser.add_argument('--license', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--format', choices=['sft', 'preference'], default='sft')
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args(argv)
    if args.max_examples < 1 or not args.license.strip() or not args.revision.strip():
        parser.error('max-examples must be positive and license and revision must be non-empty')
    plan = vars(args).copy()
    print(json.dumps(plan, ensure_ascii=False))
    if not args.download:
        return
    try:
        from datasets import load_dataset
        rows = load_dataset(args.repo, name=args.config, revision=args.revision, split=args.split, streaming=True)
        result = acquire(rows, args.output, repo=args.repo, config=args.config, revision=args.revision,
                         split=args.split, license=args.license, max_examples=args.max_examples, format=args.format)
        print(json.dumps(result, ensure_ascii=False))
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
