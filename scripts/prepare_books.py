"""Prepare user-supplied books without downloading or inferring rights."""

import argparse
import hashlib
import json
import re
from pathlib import Path


def prepare(input_dir, output, rights, author, language='en', min_chars=200):
    if not rights.strip() or not author.strip() or min_chars < 1:
        raise ValueError('rights and author must be non-empty and min-chars positive')
    files = sorted(p for p in Path(input_dir).iterdir() if p.is_file() and p.suffix.lower() in ('.txt', '.md'))
    if len(files) < 2:
        raise ValueError('at least two works are required for a whole-work validation split')
    output = Path(output)
    manifest_path = output.with_name(output.name + '.manifest.json')
    if output.exists() or manifest_path.exists() or output.resolve() in {p.resolve() for p in files}:
        raise ValueError('output or manifest already exists, or output is an input')
    records, works = [], []
    for index, path in enumerate(files):
        raw = path.read_bytes()
        paragraphs = [' '.join(p.split()) for p in re.split(r'\n\s*\n', raw.decode('utf-8-sig').replace('\r\n', '\n'))]
        paragraphs = [p for p in paragraphs if p]
        split = 'validation' if index == len(files) - 1 else 'train'
        chunks, current = [], []
        for paragraph in paragraphs:
            if current and len(' '.join(current)) + 1 + len(paragraph) > 3000:
                chunks.append(' '.join(current))
                current = []
            current.append(paragraph)
        if current:
            chunks.append(' '.join(current))
        chunks = [c for c in chunks if len(c) >= min_chars]
        works.append({'file': path.name, 'sha256': hashlib.sha256(raw).hexdigest(), 'split': split, 'documents': len(chunks)})
        records.extend({'id': f'{path.name}:{n}', 'text': text, 'work': path.name, 'split': split,
                        'author': author, 'language': language} for n, text in enumerate(chunks, 1))
    if not all(any(r['split'] == split for r in records) for split in ('train', 'validation')):
        raise ValueError('both whole-work splits must contain at least one document')
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {'author': author, 'language': language, 'rights_statement': rights,
                'split_rule': 'last filename in sorted order is validation; all other works are train',
                'works': works, 'documents': len(records)}
    with output.open('x', encoding='utf-8', newline='\n') as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    try:
        with manifest_path.open('x', encoding='utf-8', newline='\n') as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
    except Exception:
        output.unlink()
        raise
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--rights-statement', required=True)
    parser.add_argument('--author', required=True)
    parser.add_argument('--language', choices=('en', 'es', 'fr'), default='en')
    parser.add_argument('--min-chars', type=int, default=200)
    args = parser.parse_args()
    try:
        prepare(args.input_dir, args.output, args.rights_statement, args.author, args.language, args.min_chars)
    except (ValueError, OSError, UnicodeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
