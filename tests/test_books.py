import json

import pytest

from scripts.build_style_sft import build
from scripts.prepare_books import prepare


def test_books_and_style_hold_out_whole_work(tmp_path):
    books = tmp_path / 'books'
    books.mkdir()
    (books / 'a.txt').write_text('First sentence. Second sentence. Third sentence.', encoding='utf-8')
    (books / 'b.md').write_text('Another sentence. Next sentence. Final sentence.', encoding='utf-8')
    source = tmp_path / 'books.jsonl'
    manifest = prepare(books, source, 'permission granted', 'Author', min_chars=1)
    records = [json.loads(line) for line in source.read_text(encoding='utf-8').splitlines()]
    assert [(w['file'], w['split']) for w in manifest['works']] == [('a.txt', 'train'), ('b.md', 'validation')]
    assert {r['work'] for r in records if r['split'] == 'train'}.isdisjoint(
        r['work'] for r in records if r['split'] == 'validation')
    out = tmp_path / 'style.jsonl'
    assert build(source, out, seed=2) == {'train': 1, 'validation': 1}
    row = json.loads(out.read_text(encoding='utf-8'))
    assert row['messages'][0]['role'] == 'user'
    assert row['messages'][1]['content']
    assert (tmp_path / 'style.validation.jsonl').exists()
    with pytest.raises(ValueError):
        build(source, out)


def test_requires_rights_and_two_works(tmp_path):
    (tmp_path / 'one.txt').write_text('A paragraph.', encoding='utf-8')
    with pytest.raises(ValueError):
        prepare(tmp_path, tmp_path / 'out.jsonl', '', 'Author', min_chars=1)
    with pytest.raises(ValueError):
        prepare(tmp_path, tmp_path / 'out.jsonl', 'rights', 'Author', min_chars=1)


def test_no_paragraph_is_cut(tmp_path):
    source = tmp_path / 'input'
    source.mkdir()
    long_paragraph = 'x' * 3100
    for name in ('a.txt', 'b.txt'):
        (source / name).write_text(long_paragraph + '\n\n' + 'y' * 200, encoding='utf-8')
    out = tmp_path / 'out.jsonl'
    prepare(source, out, 'rights', 'Author')
    rows = [json.loads(line) for line in out.read_text(encoding='utf-8').splitlines()]
    assert [len(row['text']) for row in rows] == [3100, 200, 3100, 200]
