import hashlib
import json
import zipfile

import pytest

from rondo.data import TOKENIZER_NAME, TOKENIZER_REVISION, prepare_jsonl
from scripts import package_colab as pack


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        return [int(value) for value in text.split()]


def _git_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _repo(root):
    return root / pack.HF_CACHE / "hub" / ("models--" + TOKENIZER_NAME.replace("/", "--"))


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    for name in ("rondo/model.py", "scripts/train_prepared.py", "tests/test_x.py", "configs/a.json",
                 "notebooks/n.ipynb", ".venv-linux/bin/python", "runs/old.pt", "tmp/log.txt",
                 "rondo/__pycache__/m.cpython-312.pyc", "rondo/stale.pyc",
                 "data/hf-home/hub/datasets/raw.txt"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    (root / "requirements-torch29.txt").write_text("torch==2.9.1\n", encoding="utf-8")
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    train.write_text(json.dumps({"text": "0 1"}) + "\n", encoding="utf-8")
    validation.write_text(json.dumps({"text": "2 3"}) + "\n", encoding="utf-8")
    prepare_jsonl(root / pack.DATA_DIR, train_input=train, validation_input=validation,
                  tokenizer=Tokenizer(), tokenizer_name="test", tokenizer_revision="1")
    repo = _repo(root)
    (repo / "blobs").mkdir(parents=True)
    (repo / "trees").mkdir()
    listing = {"format_version": 1, "files": {}}
    expected = {}
    for index, name in enumerate(pack.TOKENIZER_FILES):
        data = f"{name} contents {index}".encode("utf-8")
        (repo / "blobs" / _git_id(data)).write_bytes(data)
        listing["files"][name] = {"size": len(data), "blob_id": _git_id(data)}
        member = f"hf-home/hub/{repo.name}/snapshots/{TOKENIZER_REVISION}/{name}"
        expected[member] = data
    (repo / "trees" / f"{TOKENIZER_REVISION}.json").write_text(json.dumps(listing), encoding="utf-8")
    return root, expected


def test_archive_has_code_data_and_real_tokenizer_files(project, tmp_path):
    root, expected = project
    output = tmp_path / "out" / "rondo-llm.zip"
    count, digest, size = pack.build_archive(root, output)
    with zipfile.ZipFile(output) as archive:
        names = archive.namelist()
        assert count == len(names)
        assert "rondo/model.py" in names and "requirements-torch29.txt" in names
        assert f"{pack.DATA_DIR}/manifest.json" in names
        excluded = [name for name in names if name.startswith((".venv", "runs/", "tmp/", "data/hf-home"))
                    or "__pycache__" in name or name.endswith(".pyc")]
        assert excluded == []
        for member, data in expected.items():
            assert archive.read(member) == data
    assert digest == hashlib.sha256(output.read_bytes()).hexdigest()
    assert size == output.stat().st_size


def test_tokenizer_blob_mismatch_is_rejected(project):
    root, _ = project
    blob = next(iter((_repo(root) / "blobs").iterdir()))
    blob.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="does not match blob"):
        pack.tokenizer_files(root)
