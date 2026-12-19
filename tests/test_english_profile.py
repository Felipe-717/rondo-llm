from collections import Counter
from decimal import Decimal
import json
import operator
import os
import shutil
import subprocess
from types import SimpleNamespace
import re
import sys

import pytest

from rondo.chat import encode_conversation
from scripts import acquire_spanish as acq, eval_stages, grpo, prepare_spanish, sft
from scripts.build_reasoning_sft import generate
from scripts.train_spanish import ENGLISH_MIX, parse_mix, plan_batches


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        return list(text.encode())


def chat(question, answer):
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


@pytest.mark.skipif(not shutil.which("bash"), reason="recipe requires bash")
def test_recipe_defaults_and_replay(tmp_path):
    def recipe(stage, profile="en", **extra):
        env = {k: v for k, v in os.environ.items() if k in ("PATH", "SystemRoot", "SYSTEMROOT", "HOME", "TEMP")}
        env.update(PROFILE=profile, CHAT_DATA=tmp_path.as_posix(), REASONING=tmp_path.as_posix(),
                   RUN=(tmp_path / "run").as_posix(), **extra)
        cmd = 'function python() { echo "$@"; }; export -f python; bash scripts/rondo_es.sh "$1"'
        return subprocess.check_output(["bash", "-c", cmd, "test", stage], env=env, text=True)

    assert "--target-tokens 1000000000 --mix edu-en=45 dclm=25 cosmo=15 wiki-en=10 math=5" in recipe("plan")
    assert "--mix web=45 edu=20 wiki=15 books=10 en=10" in recipe("plan", "es")
    assert "--max-rows 42 --max-bytes 123" in recipe("edu-en", EDU_EN_ROWS="42", EDU_EN_BYTES="123")
    assert "--profile en" in recipe("prepare")
    assert "--max-examples 8000" in recipe("sft-data")
    assert "--margin 1" in recipe("dpo-data")
    assert "orca-en.jsonl --max-rows 200035 --max-examples 25000 --holdout 500" in recipe("orca-en")
    with pytest.raises(subprocess.CalledProcessError):
        recipe("orca-en", "es")
    assert "--lang en" in recipe("eval-stages")
    assert "scripts.eval_english" in recipe("bench")
    for name in ("train", "validation", "sft", "gsm-en", "gsm-en.validation", "test"):
        (tmp_path / (name + ".jsonl")).write_text(name + "\n", encoding="utf-8", newline="\n")
    command = recipe("sft-reasoning")
    assert "sft-mix.jsonl" in command and "--verify-chat orca-en" not in command
    assert (tmp_path / "sft-mix.jsonl").read_text().splitlines() == ["train", "sft", "gsm-en"]
    assert (tmp_path / "sft-validation.jsonl").read_text().splitlines() == ["validation", "gsm-en.validation"]
    for name in ("orca-en", "orca-en.validation"):
        (tmp_path / (name + ".jsonl")).write_text(name + "\n", encoding="utf-8", newline="\n")
    command = recipe("sft-reasoning")
    assert "--verify-chat orca-en" in command and "--steps 12333" in command
    assert (tmp_path / "sft-mix.jsonl").read_text().splitlines() == ["train", "sft", "gsm-en", "orca-en"]
    assert (tmp_path / "sft-validation.jsonl").read_text().splitlines() == [
        "validation", "gsm-en.validation", "orca-en.validation"]
    for i, name in enumerate(("grpo", "gsm-en", "orca-en")):
        rows = [dict(messages=chat(f"{name} {j}", str(i)), answer=i) for j in range(3)]
        (tmp_path / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                   encoding="utf-8", newline="\n")
    command = recipe("grpo", GRPO_STEPS="4")
    assert "grpo-validation.jsonl" in command and "grpo-mix.jsonl" in command
    pool = sft.read_examples(tmp_path / "grpo-mix.jsonl")
    # All synthetic rows, real sources capped at GRPO_STEPS / 4 each.
    assert [r["answer"] for r in pool] == [0, 0, 0, 1, 2]
    assert all(type(r["answer"]) is int for r in pool)
    (tmp_path / "orca-en.jsonl").unlink()
    (tmp_path / "gsm-en.jsonl").unlink()
    recipe("grpo")
    assert sft.read_examples(tmp_path / "grpo-mix.jsonl") == pool[:3]


def test_grpo_checks_answers_before_sampling(tmp_path):
    args = grpo.parser().parse_args([
        "--config", "config", "--sft", "sft", "--output", "output", "--log-file", "log",
        "--data", str(tmp_path / "pool"), "--validation", str(tmp_path / "val"), "--steps", "1"])
    args.data.write_text('{"answer": 1}\n{"answer": "2"}\n', encoding="utf-8", newline="\n")
    args.validation.write_text('{"answer": 3}\n', encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="integer answer"):
        grpo.train(args)


def test_parquet_train_only_and_parent_column(monkeypatch):
    files = ["fineweb-edu-dedup/train-0.parquet", "fineweb-edu-dedup/test-0.parquet",
             "cosmopedia-v2/train-0.parquet"]
    repo, revision = acq.SOURCES["edu-en"][:2]

    class FakeHub:
        def __init__(self, token):
            assert token is False

        def list_repo_files(self, name, **kwargs):
            assert name == repo and kwargs == dict(repo_type="dataset", revision=revision)
            return files

        def open(self, path, *args, **kwargs):
            from io import BytesIO
            assert path == f"datasets/{repo}@{revision}/{files[0]}"
            return BytesIO()

    class Parquet:
        schema_arrow = SimpleNamespace(names=["text", "metadata"])
        num_row_groups = 1

        def __init__(self, handle):
            pass

        def iter_batches(self, *, columns, **kwargs):
            assert columns == ["text", "metadata"]
            yield SimpleNamespace(to_pylist=lambda: [dict(text="x"*320, metadata={"int_score": 3})])

    pq = SimpleNamespace(ParquetFile=Parquet)
    monkeypatch.setitem(sys.modules, "pyarrow", SimpleNamespace(parquet=pq))
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", pq)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=FakeHub, HfFileSystem=FakeHub))
    assert len(list(acq.clean_documents(acq.parquet_rows("edu-en"), "edu-en", Counter()))) == 1


def test_sources_and_required_mix(tmp_path):
    assert parse_mix("edu-en=45 dclm=25 cosmo=15 wiki-en=10 math=5".split()) == ENGLISH_MIX
    assert tuple(ENGLISH_MIX) == prepare_spanish.REQUIRED["en"]
    assert prepare_spanish.REQUIRED["es"] == ("web", "wiki")
    with pytest.raises(FileNotFoundError, match="edu-en"):
        prepare_spanish.verify_documents(tmp_path, "en")
    text = "This is an English document. " * 20
    rows = [{"text": text, "metadata": {"int_score": x}, "int_score": x} for x in (2, 3, 4)]
    assert acq.SOURCES["cosmo"][-1] == ["text"]
    assert "metadata" in acq.SOURCES["edu-en"][-1]
    for source, count in zip(ENGLISH_MIX, [2, 3, 3, 3, 1]):
        result = list(acq.clean_documents(rows, source, Counter()))
        assert len(result) == count
        assert {r["id"] for r in result} == {acq.acquire_data.text_hash(text)}
        assert len(acq.SOURCES[source][1]) == 40
    assert not list(acq.clean_documents([{"text": text, "int_score": 5}], "edu-en", Counter()))


def test_english_cap_never_rounds_up_or_changes_spanish():
    samples = [("a", [1, 2, 3], None), ("b", [1, 2], None)] * 3
    def plan(target, hard_cap):
        return plan_batches(samples, 2, 3, target, ("a", "b"), hard_cap=hard_cap)

    assert plan(9, False)["tokens"] == 10
    assert plan(9, True)["by_source"] == {"a": 3, "b": 2}
    assert plan(9, True)["target_met"] and plan(10, True)["tokens"] == 10
    assert not plan(4, True)["target_met"] and not plan(16, True)["target_met"]


def test_sft_longest_complete_prefix_and_context():
    system = [{"role": "system", "content": "Be brief."}]
    prefix = system + chat("a", "b") + chat("c", "d")
    length = len(encode_conversation(Tokenizer(), prefix, 999)[0])
    prefix[-1]["content"] += "x" * (512 - length)
    rows = [{"messages": m} for m in [prefix + chat("e", "f"), chat("z", "x" * 512),
                                      chat("one", "turn"), chat("ONE", "again"), [prefix[1], prefix[1]]]]
    stats = Counter()
    assert list(acq.clean_chat(rows, "sft-en", Tokenizer(), 512, stats)) == [
        {"messages": prefix}, {"messages": chat("one", "turn")}]
    assert stats == dict(scanned=5, over_context=1, shortened=1, duplicate=1, invalid=1)


def test_margin_and_complete_branches():
    def pair(a, b, margin=1):
        return dict(chosen=chat("Q", a), rejected=chat("Q", b), score_chosen=3+margin, score_rejected=3)
    rows = [pair("a", "b", .9), pair("a", " a "), pair("a", "x"*512), pair("x"*512, "b"), pair("a", "b")]
    stats = Counter()
    assert list(acq.clean_chat(rows, "dpo-en", Tokenizer(), 512, stats)) == [
        dict(prompt=chat("Q", "a")[:1], chosen="a", rejected="b")]
    assert stats == dict(scanned=5, margin=1, invalid=1, over_context=2)
    assert not list(acq.clean_chat(rows, "dpo-en", Tokenizer(), 512, Counter(), margin=2))


@pytest.mark.parametrize("solution, expected", [
    ("Result = 45\nSo, the result Yoongi got is 45.", 45),
    ("186 + 618 = 804\nThe sum is 804.", 804),
    ("If Jungkook is in 5th place, then 4 people crossed the finish line faster than him.", None),
    ("x = 450\nThe answer is 45.", None),
    ("x = 45.5\nThe answer is 45.", None),
    ("x = 2\nDividing by 2 gives 0.5.", None),
    ("x = 3\nThe result is 3/4.", None),
    ("x = 3 / 4\nThe result is 3.", None),
    ("x = -1,000\nThe result is -1,000.", -1000),
])
def test_orca_answer(solution, expected):
    assert acq.orca_answer(solution) == expected


def test_orca_chat_limit_and_panel():
    panel = sft.read_examples(eval_stages.PROMPTS_EN)[0]["prompt"].removesuffix(eval_stages.SUFFIX_EN)
    solution = "Result = 45\nThe result is 45."
    size = len(encode_conversation(Tokenizer(), chat("Q", solution + "\nAnswer: 45"), 999)[0])
    question = "Q" * (401 - size)
    rows = [dict(question=q, answer=solution) for q in (panel, question + "Q", question)]
    stats = Counter()
    assert list(acq.clean_chat(rows, "orca-en", Tokenizer(), 512, stats)) == [
        dict(messages=chat(question, solution + "\nAnswer: 45"), answer=45)]
    assert stats == dict(scanned=3, duplicate=1, over_context=1)


@pytest.mark.parametrize("stage", ["sft-en", "dpo-en", "gsm-en", "orca-en"])
def test_acquire_train_and_holdout(monkeypatch, tmp_path, stage):
    def fake(source):
        for i in range(20):
            q = f"{source} {i}"
            if source == "gsm-en":
                yield dict(question=q, answer="Subtract <<3-4=-1>>one.\n#### -1,000")
            elif source == "orca-en":
                yield dict(question=q, answer="Result = 45\nThe result is 45.")
            elif source == "dpo-en":
                yield dict(chosen=chat(q, "yes"), rejected=chat(q, "no"), score_chosen=4, score_rejected=3)
            else:
                yield dict(messages=chat(q, "ok"))

    monkeypatch.setattr(acq, "parquet_rows", fake)
    monkeypatch.setattr(acq, "training_tokenizer", Tokenizer)
    path = tmp_path / "out.jsonl"
    if stage == "orca-en":
        for i, name in enumerate(("sft", "sft.validation", "gsm-en", "gsm-en.validation")):
            sibling = dict(messages=chat(f"orca-en {i}", "prior"))
            (tmp_path / (name + ".jsonl")).write_text(json.dumps(sibling) + "\n", encoding="utf-8", newline="\n")
    monkeypatch.setattr(sys, "argv", ["acquire", stage, "--max-examples", "10", "--max-rows", "20",
                                     "--holdout", "5", "--output", str(path), "--download"])
    acq.main()
    val = path.with_suffix(".validation.jsonl")
    for file in (path, val):
        manifest = prepare_spanish.verify_source(file, stage)
        assert manifest["split"] == ("train_prefs" if stage == "dpo-en" else "train")
    train, validation = map(sft.read_examples, (path, val))
    assert (len(train), len(validation)) == (10, 5)
    assert not set(map(sft.prompt_key, train)).intersection(map(sft.prompt_key, validation))
    if stage == "orca-en":
        assert all(r["answer"] == 45 for r in train + validation)
        assert not {f"orca-en {i}" for i in range(4)}.intersection(map(sft.prompt_key, train + validation))
    if stage == "sft-en":
        assert sum(sft.prompt_key(r).startswith("everyday") for r in train) == 2
    if stage == "gsm-en":
        assert all(r["answer"] == -1000 and r["messages"][-1]["content"] == "Subtract one.\nAnswer: -1000"
                   for r in train + validation)


def test_panel_and_gsm_exclusion():
    panel = sft.read_examples(eval_stages.PROMPTS_EN)
    assert [r["answer"] for r in panel] == [
        37+28, 104-59, 13*7, 168/12, (16+8)*3, 90-4*12, 360/4, (84-12)/9,
        9*14-17, 143-18*5, 15*4+8, 24*6-14, 87-23+16, 200*40/100, 36+8*7, 4*(11+5)]
    assert len(sft.read_examples(eval_stages.PROMPTS_EN.with_name("eval_chat_en.jsonl"))) == 8
    rows = [dict(question=r["prompt"].removesuffix(eval_stages.SUFFIX_EN), answer="Work #### 1") for r in panel]
    assert not list(acq.clean_chat(rows, "gsm-en", Tokenizer(), 512, Counter()))
    assert grpo.reward("Answer: -1,234", -1234) == 1.05
    assert eval_stages.extract_answer("Answer: +0.5") == (Decimal(".5"), True)
    assert eval_stages.extract_answer("Answer: 1\nmore") == (None, False)


def test_independent_english_arithmetic():
    ops = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
    suffix = eval_stages.SUFFIX_EN
    prompts = {r["prompt"].removesuffix(suffix) for r in sft.read_examples(eval_stages.PROMPTS_EN)}
    counts = {"train": 600, "validation": 80, "test": 80, "grpo": 100, "grpo-validation": 8}
    families, depths = {}, set()
    for split, row in generate(Tokenizer(), counts, 42, "en"):
        family = row["family"]
        assert families.setdefault(family, split) == split
        prompt = row["messages"][0]["content"].removesuffix(suffix)
        assert prompt not in prompts
        prompts.add(prompt)
        assert len(encode_conversation(Tokenizer(), row["messages"], 999)[0]) <= 512
        nums = list(map(int, re.findall(r"\d+", prompt)))
        if family == "calculation":
            expr = prompt.removeprefix("Calculate ").rstrip(".").replace("×", "*").replace("÷", "/")
            assert re.fullmatch(r"[\d()+*/ .%-]+|[0-9]+% of [0-9]+", expr)
            expected = nums[1]*nums[0]/100 if "%" in expr else eval(expr, {"__builtins__": {}})
        else:
            expected = nums[0] * nums[1] if family in ("product", "nursery", "farm") else nums[0]
            for verb, n in re.findall(r"(\w+) (\d+) ", prompt):
                if verb in "add earn receives deposit return plant grow rescue admit buy bake".split():
                    expected += int(n)
                if verb in "ship spend away withdraw drain break borrow remove sell adopt out cut".split():
                    expected -= int(n)
            if "members" in prompt:
                expected /= nums[-1]
            if "%" in prompt:
                expected = expected * nums[-1] / 100
            if "milliliters" in prompt:
                expected *= 1000
        *steps, final = row["messages"][-1]["content"].splitlines()
        depths.add(len(steps))
        for step in steps:
            a, op, b, eq, result = step.split()
            assert eq == "=" and ops[op](Decimal(a), Decimal(b)) == Decimal(result)
        assert int(result) == expected == row["answer"]
        assert final == f"Answer: {expected:.0f}"
    assert set(families.values()) == set(counts) and depths == set(range(1, 7))
