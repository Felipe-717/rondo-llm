import hashlib
import json
import subprocess
import sys

import pytest

from rondo.data import TokenizedDataset, prepare_jsonl, validate_dataset


class FakeTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return [ord(character) for character in text]


def write_jsonl(path, texts):
    path.write_text("".join(json.dumps({"text": text, "source_id": str(i)}) + "\n"
                                      for i, text in enumerate(texts)), encoding="utf-8")


def prepare(output, *, input_path=None, train_input=None, validation_input=None, **kwargs):
    return prepare_jsonl(
        output,
        input_path=input_path,
        train_input=train_input,
        validation_input=validation_input,
        tokenizer=FakeTokenizer(),
        tokenizer_name="test/fake-tokenizer",
        tokenizer_revision="test-revision-1",
        **kwargs,
    )


def test_deterministic_split_keeps_documents_separate_and_reproducible(tmp_path):
    source = tmp_path / "documents.jsonl"
    texts = [f"document-{index}" for index in range(20)] + ["document-3"]
    write_jsonl(source, texts)
    first = tmp_path / "first"
    second = tmp_path / "second"

    manifest = prepare(first, input_path=source, seed=12, validation_fraction=0.5, shard_documents=3)
    prepare(second, input_path=source, seed=12, validation_fraction=0.5, shard_documents=3)

    assert manifest["packing"] is False
    assert manifest["tokenizer"]["loader"] == "injected"
    assert manifest["splits"]["train"]["documents"] + manifest["splits"]["validation"]["documents"] == len(texts)
    assert all(manifest["splits"][split]["documents"] > 0 for split in ("train", "validation"))
    assert (first / "manifest.json").read_bytes() == (second / "manifest.json").read_bytes()
    text_by_hash = {
        hashlib.sha256(text.encode("utf-8")).hexdigest(): text for text in texts
    }
    for split in ("train", "validation"):
        records = []
        for shard in manifest["splits"][split]["shards"]:
            path = first / shard["path"]
            assert path.read_bytes() == (second / shard["path"]).read_bytes()
            shard_records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            assert len(shard_records) == shard["documents"]
            records.extend(shard_records)
            assert len(records) <= manifest["splits"][split]["documents"]
        assert all(record["input_ids"] == [ord(char) for char in text_by_hash[record["document_hash"]]]
                   for record in records)
        assert all("document-" not in json.dumps(record) for record in records)
    assert validate_dataset(first) == manifest

    split_by_hash = {}
    for split in ("train", "validation"):
        for shard in manifest["splits"][split]["shards"]:
            for line in (first / shard["path"]).read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                split_by_hash.setdefault(record["document_hash"], set()).add(split)
    duplicate_hash = hashlib.sha256(b"document-3").hexdigest()
    assert len(split_by_hash[duplicate_hash]) == 1
    assert sum(info["documents"] for info in manifest["splits"].values()) == len(texts)


def test_explicit_splits_and_resumable_access(tmp_path):
    train, validation = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    write_jsonl(train, ["alpha", "beta", "gamma"])
    write_jsonl(validation, ["delta", "epsilon"])
    output = tmp_path / "prepared"
    manifest = prepare(
        output,
        train_input=train,
        validation_input=validation,
        shard_documents=2,
    )

    dataset = TokenizedDataset(output, "train")
    complete = list(dataset.iter_documents())
    first, cursor = next(dataset.iter_documents())
    resumed = [(first, cursor), *dataset.iter_documents(cursor)]
    assert resumed == complete
    assert len(complete) == manifest["splits"]["train"]["documents"] == 3
    assert complete[-1][1] == {
        "manifest_sha256": dataset.start_cursor()["manifest_sha256"],
        "split": "train",
        "doc": 3,
        "offset": 0,
    }
    assert TokenizedDataset(output, "validation").document_count == 2


def test_context_windows_cover_long_documents_and_never_cross_boundaries(tmp_path):
    train, validation = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    texts = ["abcdefghij", "klm", "n"]
    write_jsonl(train, texts)
    write_jsonl(validation, ["validation"])
    output = tmp_path / "prepared"
    prepare(output, train_input=train, validation_input=validation, shard_documents=1)

    dataset = TokenizedDataset(output, "train")
    windows = list(dataset.iter_windows(context_length=4))
    token_pairs = []
    pairs_by_document = {}
    for window, cursor in windows:
        assert len(window["input_ids"]) == len(window["target_ids"])
        assert 1 <= len(window["input_ids"]) <= 4
        pairs = list(zip(window["input_ids"], window["target_ids"]))
        token_pairs.extend(pairs)
        pairs_by_document.setdefault(window["document_hash"], []).extend(pairs)
        assert cursor["manifest_sha256"] == dataset.start_cursor()["manifest_sha256"]
        assert cursor["split"] == "train"
        assert set(cursor) == {"manifest_sha256", "split", "doc", "offset"}

    expected = [(ord(left), ord(right)) for text in texts for left, right in zip(text, text[1:])]
    assert token_pairs == expected
    assert len(pairs_by_document) == 2


def test_context_window_cursor_resumes_inside_document_exactly(tmp_path):
    train, validation = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    write_jsonl(train, ["abcdefghijklmnop", "qrst"])
    write_jsonl(validation, ["valid"])
    output = tmp_path / "prepared"
    prepare(output, train_input=train, validation_input=validation)
    dataset = TokenizedDataset(output, "train")

    complete = list(dataset.iter_windows(context_length=5))
    first, cursor = complete[0]
    assert cursor["doc"] == 0
    assert cursor["offset"] == 6
    saved_cursor = json.loads(json.dumps(cursor))
    resumed = [(first, saved_cursor), *dataset.iter_windows(context_length=5, cursor=saved_cursor)]
    assert resumed == complete


@pytest.mark.parametrize("texts,context_length", [
    (["a", "bc"], 3),
    (["abcd", "abcde"], 3),
    (["abcdef"], 5),
])
def test_context_window_boundaries_preserve_each_predictable_token(
    tmp_path, texts, context_length
):
    train, validation = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    write_jsonl(train, texts)
    write_jsonl(validation, ["valid"])
    output = tmp_path / "prepared"
    prepare(output, train_input=train, validation_input=validation)
    dataset = TokenizedDataset(output, "train")

    windows = list(dataset.iter_windows(context_length=context_length))
    actual = {}
    for window, _ in windows:
        actual.setdefault(window["document_hash"], []).extend(
            zip(window["input_ids"], window["target_ids"])
        )
    expected = {
        hashlib.sha256(text.encode("utf-8")).hexdigest(): [
            (ord(left), ord(right)) for left, right in zip(text, text[1:])
        ]
        for text in texts
    }
    assert actual == {key: value for key, value in expected.items() if value}


def test_context_window_rejects_out_of_range_cursor(tmp_path):
    train, validation = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    write_jsonl(train, ["long-document"])
    write_jsonl(validation, ["valid"])
    output = tmp_path / "prepared"
    prepare(output, train_input=train, validation_input=validation)
    dataset = TokenizedDataset(output, "train")
    cursor = {**dataset.start_cursor(), "offset": len("long-document")}

    with pytest.raises(ValueError, match="cursor"):
        next(dataset.iter_windows(context_length=4, cursor=cursor))


def test_verify_cli_reports_valid_and_corrupt_shards(tmp_path):
    train, validation = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    write_jsonl(train, ["alpha"])
    write_jsonl(validation, ["beta"])
    output = tmp_path / "prepared"
    manifest = prepare(output, train_input=train, validation_input=validation)
    command = [sys.executable, "-m", "scripts.verify_data", str(output)]
    assert "manifest and shards verified" in subprocess.check_output(command, text=True)
    shard = output / manifest["splits"]["train"]["shards"][0]["path"]
    shard.write_text("corrupt", encoding="utf-8")
    assert subprocess.run(command, capture_output=True).returncode != 0


def test_explicit_overlap_is_rejected_without_leaving_partial_output(tmp_path):
    train, validation = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    write_jsonl(train, ["same", "train-only"])
    write_jsonl(validation, ["same", "valid-only"])
    output = tmp_path / "prepared"

    with pytest.raises(ValueError, match="both explicit splits"):
        prepare(output, train_input=train, validation_input=validation)
    assert not output.exists()
    assert list(tmp_path.glob(".prepared.*")) == []


def test_blob_metadata_and_invalid_lines_are_rejected(tmp_path):
    source = tmp_path / "metadata-only.jsonl"
    source.write_text('{"blob_id":"abc123"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="blob_id metadata is not fetched"):
        prepare(tmp_path / "prepared", input_path=source)


def test_shard_tampering_and_wrong_split_cursor_are_rejected(tmp_path):
    source = tmp_path / "documents.jsonl"
    write_jsonl(source, ["one", "two", "three", "four"])
    output = tmp_path / "prepared"
    manifest = prepare(output, input_path=source, validation_fraction=0.5, seed=9)
    dataset = TokenizedDataset(output, "train")
    cursor = dataset.start_cursor()
    with pytest.raises(ValueError, match="cursor"):
        next(TokenizedDataset(output, "validation").iter_documents(cursor))

    shard_path = output / manifest["splits"]["train"]["shards"][0]["path"]
    shard_path.write_text(shard_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="shard hash mismatch"):
        TokenizedDataset(output, "train")


def test_jsonl_documents_are_not_silently_dropped(tmp_path):
    source = tmp_path / "documents.jsonl"
    source.write_text('{"text":"kept"}\n\n', encoding="utf-8")

    with pytest.raises(ValueError, match="invalid UTF-8 JSONL"):
        prepare(tmp_path / "prepared", input_path=source)
    assert not (tmp_path / "prepared").exists()
