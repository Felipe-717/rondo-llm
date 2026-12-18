from collections import Counter
from decimal import Decimal
import json
import operator
import re
from types import SimpleNamespace

import pytest
import torch

from rondo import inference
from rondo.chat import encode_conversation
from rondo.data import TOKENIZER_REVISION
from scripts import eval_stages, grpo, sft
from scripts.acquire_spanish import clean_chat
from scripts.build_reasoning_sft import SUFFIX, generate
from scripts.sample import sample_tokens


class Tokenizer:
    eos_token_id = 0

    def encode(self, text, *, add_special_tokens):
        return [3 + x % 2 for x in text.encode()]

    def decode(self, ids):
        return "".join("7" if x == 3 else "8" for x in ids)


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor([-15., -15., -15., 0.1, 0.]))

    def forward(self, ids, loops=2):
        assert loops == 2
        return self.bias.expand(*ids.shape, -1).clone()


def test_answer_and_reward():
    assert eval_stages.extract_answer("Paso 3\nRespuesta: -2,50.") == (Decimal("-2.5"), True)
    for text in ("", "Respuesta: 7 y 8", "Respuesta: 7\nfin", "1 + 6 = 7", "Respuesta: 7/9"):
        assert grpo.reward(text, 7) == 0
    assert grpo.reward("7", 7) == 1
    assert grpo.reward("Respuesta: 7", 7) == 1.05
    assert grpo.reward("Respuesta: 8", 7, True) == pytest.approx(-0.05)
    assert grpo.advantages(torch.ones(8)).eq(0).all()
    torch.testing.assert_close(grpo.advantages(torch.tensor([0., 1.])), torch.tensor([-1., 1.]))


def test_independent_arithmetic_and_splits():
    ops = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
    counts = {"train": 600, "validation": 80, "test": 80}
    prompts = {r["prompt"].removesuffix(SUFFIX) for r in sft.read_examples(eval_stages.PROMPTS)}
    families, depths, suffixed = {}, set(), 0
    for split, row in generate(Tokenizer(), counts, 42):
        assert families.setdefault(row["family"], split) == split
        messages = row["messages"]
        prompt = messages[0]["content"]
        suffixed += prompt.endswith(SUFFIX)
        prompt = prompt.removesuffix(SUFFIX)
        assert prompt not in prompts
        prompts.add(prompt)
        assert len(encode_conversation(Tokenizer(), messages, 10000)[0]) <= 512
        *steps, final = messages[1]["content"].splitlines()
        depths.add(len(steps))
        numbers = [int(n) for n in re.findall(r"\d+", prompt)]
        if row["family"] == "calculo":
            if "%" in prompt:
                expected = Decimal(numbers[1]) * numbers[0] / 100
            else:
                expected = eval(prompt.removeprefix("Calcula ").rstrip(".").replace("×", "*").replace("÷", "/"))
        else:
            multiplied = row["family"] in ("producto", "vivero", "granja")
            expected = numbers[0] * numbers[1] if multiplied else numbers[0]
            for verb, amount in re.findall(r"(\w+) (\d+) ", prompt):
                if verb in ("Salen", "Gasto", "Entrega", "Retiran", "Prestan", "Talan", "Adoptan", "rompen", "Venden"):
                    expected -= int(amount)
                elif verb in ("Llegan", "Cobro", "Recibe", "Ingresan", "Entran", "Devuelven", "Plantan",
                              "Rescatan", "Siembran", "Compran"):
                    expected += int(amount)
            if "socios" in prompt:
                expected /= int(re.search(r"entre (\d+)", prompt)[1])
            if "%" in prompt:
                expected = expected * int(re.search(r"(\d+) %", prompt)[1]) / 100
            if "mililitros" in prompt:
                expected *= 1000
        assert expected == row["answer"]
        results = []
        for step in steps:
            left, op, right, equal, result = step.split()
            # Operands come from the question (percent as a fraction, litres to ml) or earlier lines.
            allowed = {*map(Decimal, numbers), *(Decimal(n) / 100 for n in numbers), Decimal(1000), *results}
            assert equal == "=" and Decimal(left) in allowed and Decimal(right) in allowed
            assert ops[op](Decimal(left), Decimal(right)) == Decimal(result)
            results.append(Decimal(result))
        assert results[-1] == row["answer"] and final == f"Respuesta: {row['answer']}"
    assert depths == set(range(1, 7))
    assert set(families.values()) == set(counts) and "calculo" in families
    assert 0.3 < suffixed / sum(counts.values()) < 0.7


def test_gsm_filter():
    stats = Counter()
    rows = [{"question": q, "answer": a} for q, a in [
        ("¿Cuánto?", "Sumo <<3+4=7>>7.\n#### 7"), ("a" * 520, "x #### 42"), ("b", "#### 5")]]
    result = list(clean_chat(rows, "gsm-es", Tokenizer(), 512, stats))
    assert result[0]["messages"][-1]["content"] == "Sumo 7.\nRespuesta: 7"
    assert len(result) == 1 and stats["over_context"] == stats["invalid"] == 1


def test_fixed_answers():
    assert [r["answer"] for r in sft.read_examples(eval_stages.PROMPTS)] == [
        37+28, 104-59, 13*7, 168/12, (16+8)*3, 90-4*12, 360/4, (84-12)/9,
        9*14-17, 143-18*5, 15*4+8, 24*6-14, 87-23+16, 200*40/100, 36+8*7, 4*(11+5)]


def test_flat_group_does_not_even_apply_weight_decay():
    model = Tiny()
    opt = torch.optim.AdamW(model.parameters(), lr=0.1)
    args = SimpleNamespace(device="cpu", group_size=4, max_new_tokens=1, temperature=1., beta=1., clip=0.2)
    row = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "9"}],
           "answer": 9}
    with torch.no_grad():
        model.bias[:3] = -1000
    before = model.bias.detach().clone()
    metrics = grpo.run_group(model, Tiny(), Tokenizer(), row, {"context_length": 64, "loops": 2, "vocab_size": 5},
                             args, opt)
    assert metrics["zero_variance"] == 1 and not opt.state
    assert torch.equal(model.bias, before)


def test_clipping_and_kl_limit_drift():
    def drift(beta, clip):
        logits = torch.nn.Parameter(torch.zeros(2))
        ref = logits.detach().log_softmax(0)
        opt = torch.optim.SGD([logits], lr=0.05)
        for _ in range(30):
            opt.zero_grad()
            loss, _ = grpo.grpo_loss(logits.log_softmax(0), ref, ref, torch.tensor([1., -1.]), beta, clip)
            loss.backward()
            opt.step()
        return (logits.softmax(0) - ref.exp()).abs().max().item()
    assert 0 < drift(20, 0.2) < drift(0, 0.2) < drift(0, 1.0)


def test_sampling_penalty_and_repetition():
    model = Tiny()
    with torch.no_grad():
        model.bias[3:] = torch.tensor([2., 1.9])
    assert sample_tokens(model, [1], 5, 2, 0, 5, set(), "cpu", repetition_penalty=2) == [3, 4]
    assert eval_stages.repeated([1, 2, 3, 4] * 2)
    assert not eval_stages.repeated([1, 2, 3, 4, 1])


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(inference, "build_production_model", lambda cfg: Tiny())
    for module in (eval_stages, grpo, sft):
        monkeypatch.setattr(module, "load_local_tokenizer", Tokenizer)
    config = {"context_length": 512, "loops": 2, "vocab_size": 5}
    (tmp_path / "config").write_text(json.dumps(config))
    torch.save({"format": "rondo-sft-1", "model": Tiny().state_dict(),
                "metadata": {"config": config, "tokenizer_revision": TOKENIZER_REVISION}}, tmp_path / "sft")
    return tmp_path


def test_grpo_step_and_blind_eval(setup):
    root = setup
    for split in ("train", "validation"):
        row = {"messages": [{"role": "user", "content": split}, {"role": "assistant", "content": "7"}],
               "answer": 7}
        (root / split).write_text(json.dumps(row))
    args = grpo.parser().parse_args(["--sft", str(root / "sft"), "--config", str(root / "config"),
        "--data", str(root / "train"), "--validation", str(root / "validation"), "--device", "cpu",
        "--output", str(root / "grpo"), "--log-file", str(root / "log"), "--max-new-tokens", "1",
        "--group-size", "16", "--steps", "1", "--lr-adamw", "0.01"])
    grpo.train(args)
    train, val = sft.read_examples(root / "log")
    assert train["zero_variance"] == 0 and val["type"] == "val"
    assert 0 < train["accuracy"] < 1 and train["kl"] >= 0
    assert torch.load(root / "grpo", weights_only=True)["model"]["bias"][3] > Tiny().bias[3]
    checkpoints = [(name, root / name) for name in ("sft", "grpo")]
    out = root / "results"
    metrics = eval_stages.evaluate(SimpleNamespace(config=root / "config", prompts=eval_stages.PROMPTS,
        validation=root / "validation", checkpoint=checkpoints, output=out, device="cpu", seed=1,
        temperature=0.8, max_new_tokens=2, top_k=5, repetition_penalty=1))
    assert len(metrics) == 4 and all(m["chat_nll"] > 0 for m in metrics)
    blind = sft.read_examples(out / "blind.jsonl")
    assert len(blind) == 4 * len(sft.read_examples(eval_stages.PROMPTS))
    assert all("stage" not in row for row in blind)
    assert set(json.loads((out / "key.json").read_text()).values()) == {"sft", "grpo"}


def test_dpo_warmup_and_validation(setup):
    root = setup
    for split in ("train", "validation"):
        (root / split).write_text(json.dumps({"prompt": [{"role": "user", "content": split}],
                                              "chosen": "b", "rejected": "a"}))
    args = sft.parser_for("dpo").parse_args(["--sft", str(root / "sft"), "--config", str(root / "config"),
        "--data", str(root / "train"), "--validation", str(root / "validation"), "--device", "cpu",
        "--output", str(root / "dpo"), "--log-file", str(root / "log"), "--epochs", "2",
        "--eval-every", "2", "--log-every", "1"])
    sft.train(args, mode="dpo")
    first, second, val = sft.read_examples(root / "log")
    assert first["adamw_lr"] == 2.5e-6 and second["adamw_lr"] == 5e-6
    assert val["type"] == "val" and val["reward_margin"] > 0 and val["reward_accuracy"] == 1
