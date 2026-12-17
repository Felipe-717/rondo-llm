from collections import Counter
import json

import pytest
import torch
from torch import nn

from rondo.data import TOKENIZER_NAME, TOKENIZER_REVISION, prepare_jsonl
from rondo.depth import mixed_depths, validate_cycle
from rondo.model import RondoLM
from scripts import acquire_data, acquire_spanish, sft, train_prepared as trainer
from scripts.acquire_spanish import SOURCES, clean_chat, clean_documents
from scripts.audit_spanish import overlaps, phrases
from scripts.compare_pilots import compare_schedules
from scripts.prepare_spanish import diverse_rows, sample_document, verify_documents
from scripts.sft import split_examples
from scripts.train_spanish import plan_mix


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        return [ord(c) % 16 for c in text]

    def __call__(self, text, **kwargs):
        return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_equal_work_cycles_rotate_and_reject_a_different_budget():
    wide, deep = [1, 3, 3, 2, 3, 3], [2, 2, 3, 2, 3, 3]
    plan = {"mixed_depth_steps": 148, "accum_steps": 3, "config": {"loops": 3}, "depth_cycle": wide}
    compare_schedules({**plan, "depth_cycle": deep}, plan)
    for cycle in (wide, deep):
        validate_cycle(cycle, 3)
        grid = [mixed_depths(step, 3, 3, cycle) for step in range(148)]
        assert list(map(sum, grid)) == [7, 8] * 74
        assert Counter(k for row in grid for k in row) == Counter(cycle * 74)
        assert grid[0] != grid[2]
    with pytest.raises(ValueError, match="different total loop count"):
        compare_schedules({**plan, "depth_cycle": [1, 2, 3]}, plan)
    for invalid in ([], [3], [1, 2], [False, 3], [2, 4]):
        with pytest.raises(ValueError):
            validate_cycle(invalid, 3)


def test_pilot_sampling_is_bounded_and_skips_prior_documents(tmp_path):
    tokenizer = Tokenizer()
    assert sample_document("árboles", tokenizer, 2, 3) == "bol"
    rows = [{"id": str(i), "text": str(i) + "¿Qué? " * 180} for i in range(12)]
    path = tmp_path / "web.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    data = list(diverse_rows(path, 3, tokenizer, buffer_size=4))
    assert data == list(diverse_rows(path, 3, tokenizer, buffer_size=4))
    assert {r["id"] for r in data} == {str(i) for i in range(3, 12)}
    assert all(len(row["text"]) == 513 for row in data)


def test_contamination_ignores_case_spacing_and_canonical_accents():
    sentence = "En Bogotá el día comenzó con sol pero la tarde terminó con lluvia"
    reference = set(phrases(sentence))
    assert len(reference) == 1
    assert overlaps("Inicio. " + sentence.replace("Bogotá", "BOGOTA\u0301,  ") + ".", reference)
    assert not overlaps(sentence.rsplit(" ", 1)[0], reference)


def test_reject_different_spacing_with_same_vocabulary(monkeypatch):
    class OtherTokenizer(Tokenizer):
        def __len__(self):
            return 49152

        def encode(self, text, **kwargs):
            return {"<|im_start|>": [1], "<|im_end|>": [2]}.get(text, [34, 32, 34, 36, 256, 37, 32, 32, 20107])

    monkeypatch.setattr(acquire_spanish, "load_local_tokenizer", OtherTokenizer)
    with pytest.raises(ValueError, match="encoding differs"):
        acquire_spanish.training_tokenizer()


def test_sft_cannot_silently_truncate_after_tokenizer_drift(tmp_path, monkeypatch):
    cfg, data, source, output = (tmp_path / name for name in ("config", "data", "base", "sft.pt"))
    cfg.write_text(json.dumps({"context_length": 64}))
    data.write_text(json.dumps({"messages": [{"role": "user", "content": "abc"},
                                             {"role": "assistant", "content": "x" * 70}]}))
    source.write_bytes(b"test")
    monkeypatch.setattr(sft, "load_model_for_inference", lambda *args: nn.Identity())
    monkeypatch.setattr(sft, "load_local_tokenizer", Tokenizer)
    args = sft.parser_for("sft").parse_args(["--config", str(cfg), "--data", str(data),
           "--pretrained", str(source), "--output", str(output), "--device", "cpu",
           "--val-fraction", "0", "--full-context-only"])
    with pytest.raises(ValueError, match="over-context"):
        sft.train(args)
    assert not output.exists()


@pytest.mark.parametrize("duplicate", [True, False])
def test_preparation_rejects_cross_source_overlap_or_tampering(tmp_path, duplicate):
    for stage in ("web", "wiki"):
        repo, rev, config, license_text, _ = SOURCES[stage]
        prefix = "web" if duplicate else stage
        rows = ({"id": str(i), "text": f"{prefix} {i}"} for i in range(20))
        acquire_data.acquire(rows, tmp_path / stage, validation_fraction=0.5, max_bytes=None,
                             max_documents=20, arguments={}, repo=repo, config=config,
                             revision=rev, license_text=license_text)
    if duplicate:
        with pytest.raises(ValueError, match="duplicate"):
            verify_documents(tmp_path)
    else:
        assert len(verify_documents(tmp_path)) == 2
        (tmp_path / "wiki" / "train.jsonl").write_text("changed")
        with pytest.raises(ValueError, match="corrupt"):
            verify_documents(tmp_path)


def test_alia_filter_separate_prompt_and_no_truncated_pairs():
    prompt = [{"role": "user", "content": "¿Qué es?"}]
    answer = [{"role": "assistant", "content": "Es un río."}]
    sft = {"lang": "es", "messages": prompt + answer, "dataset_name": "fineweb-edu_qa"}
    dpo = {"lang": "es", "prompt": prompt, "chosen": answer,
           "rejected": [{"role": "assistant", "content": "Es una planta."}]}
    rows = [dict(sft, lang="ca"), dict(sft, dataset_name="self-identity"), sft, sft,
            dict(sft, messages=[{"role": "user", "content": "m" * 200}] + answer)]
    stats = Counter()
    clean = list(clean_chat(rows, "sft", Tokenizer(), 100, stats))
    assert clean == [{"messages": sft["messages"]}]
    assert stats == {"scanned": 5, "language": 1, "excluded_task": 1, "duplicate": 1, "over_context": 1}
    pairs = list(clean_chat([dict(dpo, rejected=answer), dpo], "dpo", Tokenizer(), 100, Counter()))
    assert pairs == [{"prompt": prompt, "chosen": "Es un río.", "rejected": "Es una planta."}]
    assert not list(clean_chat([dpo], "dpo", Tokenizer(), 30, Counter()))
    other = {"messages": [{"role": "user", "content": "   ¿QUÉ ES? "}] + answer}
    rows = clean + pairs + [other] + [{"messages": [{"role": "user", "content": str(i)}]} for i in range(16)]
    train, val = split_examples(rows, 0.5)
    assert all(row in train for row in rows[:3]) or all(row in val for row in rows[:3])


def test_document_filter():
    valid = dict(id="1", language="spa", language_score=0.94, text="un texto " * 45)
    rows = [valid, dict(valid, language="en"), dict(valid, language_score=0.3),
            dict(valid, text="corto"), dict(valid, text=("repetición " * 6 + "\n") * 8)]
    counts = Counter()
    assert list(clean_documents(rows, "web", counts)) == [{"id": "1", "text": valid["text"]}]
    assert counts == {"scanned": 5, "language": 2, "short_or_malformed": 1, "repeated_lines": 1}


@pytest.mark.parametrize("cycle", [None, [2, 2, 3, 2, 3, 3]])
def test_mixed_resume_across_switch_matches_plan_and_full_run(tmp_path, monkeypatch, cycle):
    monkeypatch.setattr(trainer, "_runtime_revisions", lambda: {"torch": "test"})
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"context_length": 4, "loops": 3, "ngram_memory": False}))
    for which in ["web", "wiki"]:
        train, val = tmp_path / f"{which}.jsonl", tmp_path / f"{which}-val.jsonl"
        train.write_text("".join(json.dumps({"text": which + str(i) + "x" * (i % 3)}) + "\n"
                                 for i in range(32)))
        val.write_text(json.dumps({"text": "val" + which}) + "\n")
        prepare_jsonl(tmp_path / which, train_input=train, validation_input=val, tokenizer=Tokenizer(),
                      tokenizer_name=TOKENIZER_NAME, tokenizer_revision=TOKENIZER_REVISION)
    first, second = (tmp_path / source / "manifest.json" for source in ("web", "wiki"))
    plan = plan_mix(first, second, 4, 3, 55, 0.2)
    steps = plan["steps"]
    assert steps >= 5
    options = dict(total_steps=steps, mixed_depth_steps=3, depth_cycle=cycle, accum_steps=3, device="cpu",
                   secondary_manifest_path=second, secondary_fraction=0.2, log_every=1, eval_every=1,
                   model_factory=lambda _: RondoLM(16, 8, 2, gdn_modules=[nn.Identity() for _ in range(6)],
                                                   loop_balance=True, loops=3),
                   optimizer_factory=lambda m, **kw: torch.optim.AdamW(m.parameters(), lr=0.001))
    full, part, log = tmp_path / "full.pt", tmp_path / "part.pt", tmp_path / "run.jsonl"
    result = trainer.train_prepared(config, first, full, log_file=tmp_path / "all", **options)
    assert result["trained_tokens"] == plan["tokens"] and result["mix"]["tokens"] == plan["by_source"]
    trainer.train_prepared(config, first, part, max_run_steps=steps - 2, log_file=log, **options)
    with pytest.raises(ValueError, match="metadata"):
        trainer.train_prepared(config, first, part, log_file=log, resume=True,
                               **{**options, "mixed_depth_steps": 1})
    with pytest.raises(ValueError, match="metadata"):
        trainer.train_prepared(config, first, part, log_file=log, resume=True,
                               **{**options, "depth_cycle": [1, 3, 3, 2, 3, 3]})
    trainer.train_prepared(config, first, part, resume=True, log_file=log, **options)
    a, b = (torch.load(path, weights_only=True) for path in (full, part))
    assert b["metadata"]["hash_version"] == 0
    assert a["cursor"] == b["cursor"]
    for name, tensor in a["model"].items():
        torch.testing.assert_close(tensor, b["model"][name], rtol=0, atol=0)
    records = [json.loads(line) for line in log.read_text().splitlines()]
    depths = [r["microbatch_loops"] for r in records if r["type"] == "train"]
    assert depths[:-3] == [[1, 1, 1]] * (steps - 3)
    expected = [[2, 2, 3], [3, 3, 2], [3, 2, 2]] if cycle else [[1, 2, 3], [2, 3, 1], [3, 1, 2]]
    assert depths[-3:] == expected
    assert [r["loops"] for r in records if r["type"] == "val"] == [1] * (steps - 3) + [3] * 3
