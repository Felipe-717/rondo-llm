from collections import Counter
import json
import random

import pytest
import torch
from torch import nn

from rondo.data import TOKENIZER_NAME, TOKENIZER_REVISION, prepare_jsonl
from rondo.mix import MixState, mix_samples
from rondo.model import RondoLM
from scripts import acquire_data, train_prepared as trainer
from scripts.acquire_spanish import BOOK_LANGUAGE, clean_documents, damaged_ocr, sibling_hashes
from scripts.train_spanish import DEFAULT_MIX, parse_mix, plan_sources


TEXT = "Esta es una frase suficientemente clara para el lector. " * 10


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        return [ord(c) % 16 for c in text]


def cleaned(rows, stage):
    return list(clean_documents(rows, stage, Counter()))


def test_edu_keeps_only_high_scores():
    rows = [{"id": str(score), "text": TEXT, "int_score": score} for score in (2, 3, 5)]
    rows.append({})  # placeholder yielded for skipped low-score row groups
    assert [row["id"] for row in cleaned(rows, "edu")] == ["3", "5"]


def test_books_language_type_and_ocr():
    book = {"file_id": "1", "complete_text": TEXT, BOOK_LANGUAGE: "spa", "Tipo de documento": "Texto impreso"}
    assert cleaned([book], "books") == [{"id": "1", "text": TEXT}]
    assert not cleaned([{**book, BOOK_LANGUAGE: "nan"}], "books")
    assert not cleaned([{**book, "Tipo de documento": "Música impresa"}], "books")
    assert not cleaned([{**book, "complete_text": "#@! " * 100}], "books")
    assert damaged_ocr("D E S B O U R R E E S y a la " * 20)
    assert not damaged_ocr(TEXT)


def test_english_is_not_filtered_as_spanish():
    assert len(cleaned([{"id": "1", "text": TEXT, "language": "en"}], "en")) == 1


def test_later_sources_skip_texts_already_acquired(tmp_path):
    rows = [{"id": "a", "text": TEXT}, {"id": "b", "text": TEXT + " otra"}]
    common = dict(validation_fraction=0.5, max_documents=None, max_bytes=None, arguments={},
                  repo="r", config="c", revision="v")
    acquire_data.acquire(rows[:1], tmp_path / "web", **common)
    manifest = acquire_data.acquire(rows, tmp_path / "edu", exclude_hashes=sibling_hashes(tmp_path / "edu"), **common)
    assert manifest["counts"]["duplicates"] == 1
    assert sum(manifest["counts"]["written"].values()) == 1


def test_parse_mix():
    assert parse_mix(["web=45", "edu=20", "wiki=15", "books=10", "en=10"]) == DEFAULT_MIX
    assert list(DEFAULT_MIX) == ["web", "edu", "wiki", "books", "en"]
    for bad in (["web=45"], ["web=1", "web=2"], ["web=0", "wiki=1"], ["web", "wiki=1"], ["web=1.5", "wiki=1"]):
        with pytest.raises(ValueError):
            parse_mix(bad)


def test_n_source_mix_hits_ratio_within_bound_and_resumes():
    rng = random.Random(0)
    weights = {"web": 45, "edu": 20, "wiki": 15, "books": 10, "en": 10}
    windows = {name: [[i] * rng.randint(1, 9) for i in range(2000)] for name in weights}

    def stream(name, start):
        for i in range(start or 0, len(windows[name])):
            yield name, windows[name][i], i + 1

    def streams(state):
        return {name: stream(name, state.cursors[name]) for name in windows}

    full = MixState(weights=dict(weights))
    expected = []
    for sample in mix_samples(streams(full), state=full):
        expected.append(sample)
        assert full.report()["within_bound"]
    report = full.report()
    total = sum(report["tokens"].values())
    for name, weight in weights.items():
        assert abs(report["tokens"][name] - weight * total / 100) <= report["error_bound_tokens"]

    state = MixState(weights=dict(weights))
    iterator = mix_samples(streams(state), state=state)
    prefix = [next(iterator) for _ in range(333)]
    saved = MixState.from_dict(json.loads(json.dumps(state.to_dict())))
    assert prefix + list(mix_samples(streams(saved), state=saved)) == expected
    with pytest.raises(ValueError):
        list(mix_samples({"web": iter(())}, state=MixState(weights=dict(weights))))


def test_three_source_training_matches_plan_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "_runtime_revisions", lambda: {"torch": "test"})
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"context_length": 4, "loops": 3, "ngram_memory": False}))
    names = ["web", "edu", "wiki"]
    for which in names:
        train, val = tmp_path / f"{which}.jsonl", tmp_path / f"{which}-val.jsonl"
        train.write_text("".join(json.dumps({"text": which + str(i) + "x" * (i % 3)}) + "\n" for i in range(32)))
        val.write_text(json.dumps({"text": "val" + which}) + "\n")
        prepare_jsonl(tmp_path / which, train_input=train, validation_input=val, tokenizer=Tokenizer(),
                      tokenizer_name=TOKENIZER_NAME, tokenizer_revision=TOKENIZER_REVISION)
    sources = {name: (tmp_path / name / "manifest.json", weight) for name, weight in zip(names, (3, 2, 1))}
    plan = plan_sources(sources, 4, 3, 60)
    assert set(plan["by_source"]) == set(names) and plan["target_met"]
    options = dict(total_steps=plan["steps"], accum_steps=3, device="cpu", mix_sources=sources,
                   model_factory=lambda _: RondoLM(16, 8, 2, gdn_modules=[nn.Identity() for _ in range(6)], loops=3),
                   optimizer_factory=lambda m, **kw: torch.optim.AdamW(m.parameters(), lr=0.001))
    first = sources["web"][0]
    full, part = tmp_path / "full.pt", tmp_path / "part.pt"
    result = trainer.train_prepared(config, first, full, **options)
    assert result["trained_tokens"] == plan["tokens"] and result["mix"]["tokens"] == plan["by_source"]
    trainer.train_prepared(config, first, part, max_run_steps=plan["steps"] - 2, **options)
    trainer.train_prepared(config, first, part, resume=True, **options)
    a, b = (torch.load(path, weights_only=True) for path in (full, part))
    assert a["cursor"] == b["cursor"]
    assert b["metadata"]["architecture_config"]["mixture"]["weights"] == {"web": 3, "edu": 2, "wiki": 1}
    for name, tensor in a["model"].items():
        torch.testing.assert_close(tensor, b["model"][name], rtol=0, atol=0)
    with pytest.raises(ValueError, match="first mix source"):
        trainer.train_prepared(config, sources["edu"][0], tmp_path / "x.pt", **options)
