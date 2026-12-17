import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from rondo.chat import encode_conversation, encode_prompt
from rondo.factory import build_production_model
from rondo.model import RondoLM, SequenceBlock
from rondo.optim import parameter_groups
from scripts.compare_loops import compare, paired_interval
from scripts.evaluate_belebele import encode_question, scores, summarize
from scripts.sft import batch_response_logp
from scripts.train_spanish import plan_batches, variant_config


def tiny(balanced=True):
    torch.manual_seed(31)
    return RondoLM(21, 8, 2, gdn_modules=[nn.Linear(8, 8, bias=False) for _ in range(6)],
                   loops=3, loop_balance=balanced, ffn_hidden=24)


def test_sparse_assistant_projection_matches_full_logits_and_gradients():
    examples = [([1, 2, 3, 4, 5], [-100, -100, 3, 4, -100]), ([2, 1, 3], [-100, -100, 3])]
    sparse, full = tiny(), tiny()
    got, counts = batch_response_logp(sparse, examples, "cpu", loops=2)
    assert counts == [2, 1]
    expected = []
    for ids, labels in examples:
        logits = full(torch.tensor([ids[:-1]]), loops=2)
        expected.append(-nn.functional.cross_entropy(logits[0], torch.tensor(labels[1:]), reduction="sum"))
    expected = torch.stack(expected)
    torch.testing.assert_close(got, expected)
    (-got.sum()).backward()
    (-expected.sum()).backward()
    for a, b in zip(sparse.parameters(), full.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-5, rtol=1e-5)


def test_chat_prompt_matches_sft_prefix_even_with_bpe_boundary_merges():
    class ChunkTokenizer:
        def encode(self, text, *, add_special_tokens):
            return [len(text)]

    tokenizer = ChunkTokenizer()
    messages = [{"role": "user", "content": "¿Qué?"}, {"role": "assistant", "content": "Esto."},
                {"role": "user", "content": "Otra pregunta"}]
    prompt = encode_prompt(tokenizer, messages)
    ids, labels = encode_conversation(tokenizer, messages + [{"role": "assistant", "content": "Sí."}], 64)
    assert ids[:len(prompt)] == prompt
    assert labels[len(prompt)] == len("Sí.")


@pytest.mark.parametrize("budget", [1, 2, 3])
def test_initial_balanced_matches_plain_and_preserves_causality(budget):
    model = tiny()
    plain = tiny(False)
    ids = torch.randint(0, 21, (2, 8))
    changed = ids.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % 21
    output = model(ids, loops=budget)
    torch.testing.assert_close(output, plain(ids, loops=budget), rtol=0, atol=0)
    torch.testing.assert_close(output[:, :5], model(changed, loops=budget)[:, :5])
    torch.testing.assert_close(output[:, -1:], model(ids, loops=budget, last_only=True))
    output.square().mean().backward()
    start = budget * (budget - 1) // 2
    for index, parameter in enumerate(model.loop_balance):
        if start <= index < start + budget:
            assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
        else:
            assert parameter.grad is None
    assert all(any(p is q for q in parameter_groups(model)["adamw"]) for p in model.loop_balance)
    assert model.loops == 3


def test_gain_sum_and_distinct_budgets():
    model = tiny()
    ids = torch.randint(0, 21, (1, 4))
    original = model(ids, loops=2)
    with torch.no_grad():
        model.loop_balance[4].fill_(0.75)
    observed = []
    hooks = [block.register_forward_pre_hook(lambda mod, args: observed.append(args[1]))
             for block in model.core]
    model(ids)
    for hook in hooks:
        hook.remove()
    assert len(observed) == 12
    assert (observed[7] > 1).all() and (observed[4] < 1).all()
    for i in range(0, 12, 4):
        torch.testing.assert_close(sum(observed[i:i + 4]), torch.full((8,), 4.0))
    torch.testing.assert_close(original, model(ids, loops=2))
    for k in (0, 1.5, True, 4):
        with pytest.raises(ValueError, match="loops"):
            model(ids, loops=k)


def test_mixer_gain_keeps_small_corrections_under_autocast():
    class LowPrecisionUpdate(nn.Module):
        def forward(self, x):
            return torch.ones_like(x, dtype=torch.bfloat16)

    block = SequenceBlock(8, LowPrecisionUpdate())
    nn.init.zeros_(block.ffn.down.weight)
    gain = torch.full((8,), 1.001, requires_grad=True)
    assert (gain.bfloat16() == 1).all()
    output = block(torch.zeros(1, 2, 8), gain)
    torch.testing.assert_close(output, gain.expand_as(output), rtol=0, atol=0)
    output.sum().backward()
    torch.testing.assert_close(gain.grad, torch.full_like(gain, 2.0))


@pytest.mark.parametrize("size", ["pilot", "196m", "500m"])
def test_optional_memory_removed_from_state(size, monkeypatch):
    config = json.loads((Path(__file__).parents[1] / "configs" / f"rondo-es-{size}.json").read_text())
    monkeypatch.setitem(sys.modules, "rondo.fla_gdn", types.SimpleNamespace(FLAGDN=lambda *_: nn.Identity()))
    with torch.device("meta"):
        model = build_production_model(config)
        plain = build_production_model({**variant_config(config, "mixed"), "loop_mode": "add"})
    assert config["width"] // config["n_heads"] == 64
    assert model.memory is None and not any(k.startswith("memory.") for k in model.state_dict())
    assert model.lm_head.weight is model.token_embedding.weight
    assert model.core[0].ffn.down.in_features == config["ffn_hidden"]
    # Block AttnRes: 33 depth reads (prelude 4, core 3 x 8, coda 4, output 1), each a query and a norm weight.
    assert config["loop_mode"] == "attnres"
    assert sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in plain.parameters()) == 66 * config["width"]
    assert variant_config(config, "x1")["loops"] == 1
    for key, value in [("loop_balance", 1), ("ngram_memory", 0), ("ffn_hidden", False)]:
        with pytest.raises(ValueError):
            build_production_model({**config, key: value})


def test_plan_uses_full_groups_and_does_not_count_incomplete_tail():
    rows = [("primary", [0] * 4, None), ("secondary", [0] * 3, None), ("primary", [0], None)]
    plan = plan_batches(rows, 2, 4, 8)
    assert plan == dict(steps=1, tokens=7, target_met=False, padding_fraction=0.125,
                        by_source={"primary": 4, "secondary": 3})
    assert plan_batches(rows, 2, 4, 6)["target_met"]


def test_compare_uses_all_tokens_and_pairs_by_document():
    model = tiny(False).eval()
    windows = [
        {"input_ids": [2, 4], "target_ids": [4, 8], "document_hash": "a"},
        {"input_ids": [8], "target_ids": [10], "document_hash": "a"},
        {"input_ids": [2], "target_ids": [6], "document_hash": "b"},
    ]
    rows = compare(model, windows, [1, 2, 3], 2, "cpu")
    assert [r["loops"] for r in rows] == [3, 1, 2]
    for row in rows:
        assert (row["tokens"], row["documents"], row["windows"]) == (4, 2, 3)
        assert row["delta_nll"] == pytest.approx(row["loss"] - rows[0]["loss"])
        manual = sum(nn.functional.cross_entropy(
            model(torch.tensor([w["input_ids"]]), loops=row["loops"])[0],
            torch.tensor(w["target_ids"]), reduction="sum").item() for w in windows)
        assert row["loss"] == pytest.approx(manual / 4)
    assert paired_interval(np.array([2, 4]), np.array([1, 2])) == [2, 2]
    with pytest.raises(ValueError, match="no n-gram"):
        compare(model, windows, [1], 1, "cpu", ablate_memory=True)
    with pytest.raises(ValueError, match="no loop balance"):
        compare(model, windows, [1], 1, "cpu", ablate_balance=True)
    balanced = tiny().eval()
    params = balanced.loop_balance
    with torch.no_grad():
        params[3].fill_(1.5)
    rows = compare(balanced, windows, [3], 2, "cpu", ablate_balance=True)
    assert balanced.loop_balance is params
    assert [x["loop_balance"] for x in rows] == [True, False]
    assert rows[0]["loss"] != rows[1]["loss"]
    assert rows[1]["loss"] == compare(model, windows, [3], 2, "cpu")[0]["loss"]


def test_belebele_only_scores_the_answer_and_keeps_a_common_prefix():
    class CharTokenizer:
        def encode(self, text, *, add_special_tokens):
            return [ord(c) % 21 for c in text]

    row = dict(dialect="spa_Latn", flores_passage="mucho " * 20, question="¿Qué?",
               correct_answer_num="2", mc_answer1="sí", mc_answer2="no", mc_answer3="sí o no", mc_answer4="otra")
    item = encode_question(row, CharTokenizer(), 64)
    prefix, answers, label, truncated = item
    assert label == 1 and truncated and len(prefix) + max(map(len, answers)) == 65
    model = tiny().eval()
    actual = scores(model, [item], "cpu", 64, loops=2)
    for col, answer in enumerate(answers):
        ids = torch.tensor([prefix + answer[:-1]])
        expected = -nn.functional.cross_entropy(model(ids, loops=2)[0, -len(answer):], torch.tensor(answer))
        assert actual[0, col] == pytest.approx(expected.item(), rel=1e-5)
    result = summarize(np.array([1., 0., 1.]), np.array([0, 1, 0]), np.array([0., 1., 0.]))
    assert result["passages"] == 2 and result["accuracy"] == pytest.approx(2 / 3)
    assert result["delta_vs_first"] == pytest.approx(1 / 3)
