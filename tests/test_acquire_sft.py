import json

import pytest

from scripts import acquire_sft


def test_plan_does_not_create_files(tmp_path, capsys):
    output = tmp_path / 'out.jsonl'
    acquire_sft.main(['--repo', 'example', '--revision', 'abc', '--max-examples', '2',
                      '--license', 'declared', '--output', str(output)])
    assert json.loads(capsys.readouterr().out)['download'] is False
    assert not output.exists()


def test_preference_and_manifest(tmp_path):
    prompt = [{'role': 'user', 'content': 'hello'}]
    row = {'prompt': 'hello', 'chosen': prompt + [{'role': 'assistant', 'content': 'yes'}],
           'rejected': prompt + [{'role': 'assistant', 'content': 'no'}]}
    output = tmp_path / 'out.jsonl'
    manifest = acquire_sft.acquire([row, {}], output, repo='r', config=None, revision='rev',
        split='train_prefs', license='mit', max_examples=2, format='preference')
    assert manifest['counts'] == {'read': 2, 'invalid': 1, 'written': 1}
    assert json.loads(output.read_text(encoding='utf-8')) == {'prompt': prompt, 'chosen': 'yes', 'rejected': 'no'}
    assert json.loads((tmp_path / 'out.jsonl.manifest.json').read_text(encoding='utf-8'))['sha256'] == manifest['sha256']
    with pytest.raises(FileExistsError):
        acquire_sft.acquire([], output, repo='r', config=None, revision='rev', split='train', license='x', max_examples=1, format='sft')
