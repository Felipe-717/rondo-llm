import hashlib
import json
import sys

import pytest

from rondo.data import prepare_jsonl, validate_dataset
from scripts import acquire_data as acq


SHA = "741998987a281c7f2bdeb0cecb39ae57446e71df"


class FakeTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return [ord(character) for character in text]


def make_rows(count, prefix="doc"):
    return [
        {"id": f"{prefix}-{index:06d}", "text": f"{prefix} body {index} with distinct words {index * 7919}"}
        for index in range(count)
    ]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def base_args(output, *extra):
    return ["--revision", SHA, "--output-dir", str(output), "--max-documents", "100", *extra]


def test_dry_run_does_not_open_source_or_write(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("dry-run must not open the source")

    monkeypatch.setattr(acq, "open_stream", fail)
    output = tmp_path / "out"

    assert acq.main(base_args(output)) == 0
    assert not output.exists()


@pytest.mark.parametrize("revision", ["main", "v1.0", SHA.upper(), SHA[:39], SHA + "0", "refs/heads/main"])
def test_rejects_revisions_that_are_not_full_commit_shas(tmp_path, revision):
    output = tmp_path / "out"
    with pytest.raises(SystemExit):
        acq.main(["--revision", revision, "--output-dir", str(output), "--max-documents", "10"])
    assert not output.exists()


def test_requires_a_document_or_byte_cap(tmp_path):
    with pytest.raises(SystemExit):
        acq.main(["--revision", SHA, "--output-dir", str(tmp_path / "out")])


def test_rejects_non_positive_caps_and_bad_fraction(tmp_path):
    for extra in (["--max-documents", "0"], ["--max-bytes", "-1"],
                  ["--max-documents", "5", "--validation-fraction", "1"]):
        with pytest.raises(SystemExit):
            acq.main(["--revision", SHA, "--output-dir", str(tmp_path / "out"), *extra])


def test_download_without_datasets_package_fails_clearly(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", None)
    output = tmp_path / "out"

    assert acq.main(base_args(output, "--download")) == 2
    assert not (output / "train.jsonl").exists()


def test_download_path_passes_pinned_revision_to_source(tmp_path, monkeypatch):
    calls = []

    def fake_open(repo, config, revision):
        calls.append((repo, config, revision))
        return iter(make_rows(30))

    monkeypatch.setattr(acq, "open_stream", fake_open)
    output = tmp_path / "out"

    assert acq.main(base_args(output, "--download")) == 0
    assert calls == [(acq.DEFAULT_REPO, acq.DEFAULT_CONFIG, SHA)]
    assert (output / "acquisition_manifest.json").is_file()


def test_split_is_deterministic_disjoint_and_order_independent(tmp_path):
    rows = make_rows(400)
    first, second, reordered = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    kwargs = dict(validation_fraction=0.5, max_documents=None, max_bytes=None,
                  arguments={}, repo="r", config="c", revision=SHA)

    acq.acquire(rows, first, **kwargs)
    acq.acquire(rows, second, **kwargs)
    acq.acquire(list(reversed(rows)), reordered, **kwargs)

    for name in (acq.TRAIN_NAME, acq.VALIDATION_NAME):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    train_ids = {record["id"] for record in read_jsonl(first / acq.TRAIN_NAME)}
    validation_ids = {record["id"] for record in read_jsonl(first / acq.VALIDATION_NAME)}
    assert train_ids and validation_ids
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids | validation_ids == {row["id"] for row in rows}
    assert {record["id"] for record in read_jsonl(reordered / acq.TRAIN_NAME)} == train_ids
    assert {record["id"] for record in read_jsonl(reordered / acq.VALIDATION_NAME)} == validation_ids


def test_exact_duplicates_are_dropped_after_normalization(tmp_path):
    rows = [
        {"id": "a", "text": "Hola  mundo"},
        {"id": "b", "text": "Hola mundo"},
        {"id": "c", "text": "Hola\tmundo "},
        {"id": "d", "text": "otro documento"},
        {"id": "e", "text": "   "},
        {"id": "f"},
        {"id": "", "text": "sin id"},
    ]
    manifest = acq.acquire(rows, tmp_path, validation_fraction=0.5, max_documents=None, max_bytes=None,
                           arguments={}, repo="r", config="c", revision=SHA)

    counts = manifest["counts"]
    assert counts["rows_read"] == 7
    assert counts["duplicates"] == 2
    assert counts["invalid"] == 3
    assert sum(counts["written"].values()) == 2
    texts = [record["text"] for name in (acq.TRAIN_NAME, acq.VALIDATION_NAME)
             for record in read_jsonl(tmp_path / name)]
    assert sorted(texts) == ["Hola  mundo", "otro documento"]


def test_manifest_hashes_match_files_and_contain_no_text(tmp_path):
    rows = make_rows(40)
    manifest = acq.acquire(rows, tmp_path, validation_fraction=0.5, max_documents=None, max_bytes=None,
                           arguments={"max_documents": 40}, repo="r", config="c", revision=SHA)

    on_disk = json.loads((tmp_path / acq.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert on_disk == manifest
    assert manifest["revision"] == SHA and manifest["license"].startswith("ODC-By")
    for name in (acq.TRAIN_NAME, acq.VALIDATION_NAME):
        data = (tmp_path / name).read_bytes()
        info = manifest["files"][name]
        assert info["bytes"] == len(data)
        assert info["sha256"] == hashlib.sha256(data).hexdigest()
        assert info["documents"] == len(data.splitlines())
    assert not any(path.name.startswith(".") and path.name.endswith(".tmp") for path in tmp_path.iterdir())
    serialized = (tmp_path / acq.MANIFEST_NAME).read_text(encoding="utf-8")
    assert all(row["text"] not in serialized for row in rows)


def test_refuses_existing_outputs_without_overwrite(tmp_path, monkeypatch):
    output = tmp_path / "out"
    output.mkdir()
    (output / acq.TRAIN_NAME).write_text("old\n", encoding="utf-8")
    monkeypatch.setattr(acq, "open_stream", lambda repo, config, revision: iter(make_rows(10)))

    with pytest.raises(SystemExit):
        acq.main(base_args(output, "--download"))
    assert (output / acq.TRAIN_NAME).read_text(encoding="utf-8") == "old\n"

    assert acq.main(base_args(output, "--download", "--overwrite")) == 0
    assert (output / acq.TRAIN_NAME).read_text(encoding="utf-8") != "old\n"


def test_max_documents_bounds_rows_read(tmp_path):
    manifest = acq.acquire(make_rows(100), tmp_path, validation_fraction=0.5, max_documents=10,
                           max_bytes=None, arguments={}, repo="r", config="c", revision=SHA)

    assert manifest["counts"]["rows_read"] == 10
    assert sum(manifest["counts"]["written"].values()) == 10


def test_max_bytes_is_a_strict_cap(tmp_path):
    rows = [{"id": f"d{index}", "text": f"{index:010d}"} for index in range(10)]
    manifest = acq.acquire(rows, tmp_path, validation_fraction=0.5, max_documents=None, max_bytes=35,
                           arguments={}, repo="r", config="c", revision=SHA)

    assert sum(manifest["bytes_of_text"].values()) == 30
    assert sum(manifest["counts"]["written"].values()) == 3


def test_output_is_accepted_by_prepare_jsonl_and_validated(tmp_path):
    source = tmp_path / "acquired"
    acq.acquire(make_rows(60), source, validation_fraction=0.5, max_documents=None, max_bytes=None,
                arguments={}, repo="r", config="c", revision=SHA)

    prepared = prepare_jsonl(
        tmp_path / "prepared",
        train_input=source / acq.TRAIN_NAME,
        validation_input=source / acq.VALIDATION_NAME,
        tokenizer=FakeTokenizer(),
        tokenizer_name="test/fake-tokenizer",
        tokenizer_revision="test-revision-1",
        shard_documents=7,
    )

    written = json.loads((source / acq.MANIFEST_NAME).read_text(encoding="utf-8"))["counts"]["written"]
    assert prepared["splits"]["train"]["documents"] == written["train"]
    assert prepared["splits"]["validation"]["documents"] == written["validation"]
    assert validate_dataset(tmp_path / "prepared") == prepared
