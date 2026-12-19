import math

import pytest
import torch

from scripts import eval_english as bench


class Tiny:
    def __call__(self, ids):
        # P(same token) = 3/4, P(switch) = 1/4
        return torch.nn.functional.one_hot(ids, 2).float() * math.log(3)


class Tokenizer:
    eos_token_id = 0

    def encode(self, text, *, add_special_tokens):
        return [ord(c) % 2 for c in text]

    def decode(self, ids):
        return "Answer: 7" if not ids else "wrong"


def test_manual_conditional_loglikelihood():
    batch = [([0, 1, 1], [1]), ([1, 0], [1, 1]), ([0, 0, 1, 0, 1], [0, 1, 1])]
    result = bench.score_batch(Tiny(), batch, "cpu")
    assert [r[0] for r in result] == pytest.approx([math.log(.75), math.log(.25*.75), math.log(.25*.25*.75)])
    assert [r[1] for r in result] == [True, False, False]


def test_shared_left_crop_and_common_suffix():
    for n in (510, 511):
        pairs = [("x" * (n-1) + "a", "a"), ("x" * (n-1) + "a", "bb")]
        encoded, trimmed = bench.encode_options(Tokenizer(), pairs)
        assert trimmed == (n == 511)
        assert encoded[0][0] == encoded[1][0] == [0] * 509 + [1]
        assert encoded[1][1] == [0, 0]
    assert bench.encode_options(Tokenizer(), [("a", "z" * 512)]) == ([], True)
    assert bench.choices("winogrande", dict(sentence="The _ ran.", option1="dog", option2="cat", answer="2")) == (
        [("The dog", " ran."), ("The cat", " ran.")], 1)


def test_all_tasks_in_memory():
    arc = dict(question="Why?", choices=dict(text=["b", "a"], label=["1", "2"]), answerKey="1")
    fixtures = {
        "hellaswag": dict(activity_label="X", ctx_a="It", ctx_b="is", endings=["bad", "ok"], label="0"),
        "arc_easy": arc, "arc_challenge": arc,
        "piqa": dict(goal="Test", sol1="a", sol2="b", label=1),
        "siqa": dict(context="Test", question="Why?", answerA="aa", answerB="bb", answerC="cc", label="2"),
        "boolq": dict(passage="Info", question="Is it", answer=True),
        "winogrande": dict(sentence="The _ eats.", option1="dog", option2="cat", answer="1"),
        "mmlu": dict(subject="physics", question="Q", choices=list("abcd"), answer=1),
        "gsm8k": dict(question="3 + 4?", answer="Seven.\n#### 7"),
        "lambada": dict(text="b bb"),
    }
    assert set(fixtures) == set(bench.TASKS)
    assert sum(t[-1] for t in bench.TASKS.values()) == 1666
    for task, row in fixtures.items():
        report = bench.evaluate(task, [row], Tiny(), Tokenizer(), "cpu", batch_size=2)
        assert report["n"] == 1 and report["trimmed"] == 0 and report["indices"] == [0]
        assert report["seconds"] >= 0 and report["acc"] in (0, 1)
        if task in ("arc_easy", "arc_challenge", "piqa", "hellaswag"):
            assert report["acc_norm"] in (0, 1)
        if task in ("gsm8k", "lambada"):
            assert report["acc"] == 1
    assert bench.evaluate("lambada", [{"text": "b ba"}], Tiny(), Tokenizer(), "cpu")["acc"] == 0
    assert bench.final_integer("Work\nAnswer: -1,200") == -1200
    for invalid in ["Answer: 1.5", "Answer: 7 then 8", "42\nother"]:
        assert bench.final_integer(invalid) is None


def test_mmlu_macro_and_sampling():
    # The model chooses B (tied with D), two hits in one subject, none in the other.
    row = dict(question="q", choices=list("abcd"), answer=1, subject="one")
    rows = [row] * 9 + [dict(row, subject="two", answer=0)]
    report = bench.evaluate("mmlu", rows, Tiny(), Tokenizer(), "cpu")
    assert report["n"] == 3 and report["acc"] == .5
    assert report["indices"] == bench.indices("mmlu", rows, 0)
    assert len(bench.indices("boolq", range(200), 2)) == 128
    assert bench.indices("boolq", range(200), 2) != bench.indices("boolq", range(200), 3)
