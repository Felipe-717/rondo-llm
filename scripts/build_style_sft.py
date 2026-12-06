"""Build separate train and held-out style conversations from prepared books."""

import argparse
import json
import random
import re
from pathlib import Path

INSTRUCTIONS = {'en': 'Continue this passage in the same literary voice:',
                'es': 'Continúa este pasaje con la misma voz literaria:',
                'fr': 'Continuez ce passage dans la même voix littéraire :'}


def build(source, output, language='en', seed=0):
    output = Path(output)
    validation = output.with_name(output.stem + '.validation' + output.suffix)
    if output.exists() or validation.exists() or Path(source).resolve() in (output.resolve(), validation.resolve()):
        raise ValueError('outputs must be new and distinct from the input')
    rng = random.Random(seed)
    rows = {'train': [], 'validation': []}
    works = {'train': set(), 'validation': set()}
    with Path(source).open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            split, work, text = row['split'], row['work'], row['text']
            if split not in rows or not isinstance(work, str) or not work or not isinstance(text, str):
                raise ValueError('invalid book record')
            works[split].add(work)
            sentences = re.split(r'(?<=[.!?])\s+', text.strip())
            if len(sentences) < 2:
                continue
            count = rng.randint(1, min(3, len(sentences) - 1))
            prompt, answer = ' '.join(sentences[:count]), ' '.join(sentences[count:])
            rows[split].append({'messages': [{'role': 'user', 'content': INSTRUCTIONS[language] + '\n' + prompt},
                                             {'role': 'assistant', 'content': answer}]})
    if works['train'] & works['validation'] or not all(rows.values()):
        raise ValueError('works must be disjoint and both splits need usable examples')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='\n') as train:
        try:
            with validation.open('x', encoding='utf-8', newline='\n') as val:
                for split, handle in (('train', train), ('validation', val)):
                    for row in rows[split]:
                        handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        except Exception:
            output.unlink()
            raise
    return {split: len(items) for split, items in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--language', choices=tuple(INSTRUCTIONS), default='en')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    try:
        build(args.input, args.output, args.language, args.seed)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
