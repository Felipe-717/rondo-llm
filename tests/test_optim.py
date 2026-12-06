import pytest
import torch
from torch import nn

from rondo.checkpoint import load_checkpoint, save_checkpoint
from rondo.optim import build_optimizer, build_wsd_scheduler, parameter_groups


class ToyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(8, 4)
        self.hidden = nn.Linear(4, 4)
        self.memory = nn.Module()
        self.memory.embedding = nn.Embedding(8, 4)
        self.memory.projection = nn.Linear(4, 4, bias=False)
        self.norm = nn.LayerNorm(4)
        self.lm_head = nn.Linear(4, 8, bias=False)
        self.lm_head.weight = self.token_embedding.weight


def test_parameter_groups_cover_unique_tied_parameters():
    model = ToyLM()
    groups = parameter_groups(model)
    ids = {name: {id(parameter) for parameter in parameters} for name, parameters in groups.items()}

    assert id(model.hidden.weight) in ids["muon"]
    assert id(model.hidden.bias) in ids["adamw"]
    assert id(model.token_embedding.weight) in ids["adamw"]
    assert id(model.memory.embedding.weight) in ids["adamw"]
    assert id(model.memory.projection.weight) in ids["adamw"]
    assert id(model.norm.weight) in ids["adamw"]
    assert id(model.norm.bias) in ids["adamw"]
    assert ids["muon"].isdisjoint(ids["adamw"])
    assert ids["muon"] | ids["adamw"] == {
        id(parameter) for parameter in model.parameters()
    }
    assert sum(
        id(parameter) == id(model.token_embedding.weight)
        for parameters in groups.values()
        for parameter in parameters
    ) == 1


def test_muon_is_required_without_silent_fallback(monkeypatch):
    monkeypatch.setattr(torch.optim, "Muon", None, raising=False)
    with pytest.raises(RuntimeError, match="No AdamW fallback"):
        build_optimizer(ToyLM(), muon_lr=0.02, adamw_lr=3e-4)


def _metadata():
    return {
        "metadata_version": 1,
        "architecture_config": {"width": 4},
        "tokenizer_revision": "test-tokenizer",
        "hash_version": 1,
        "fla_revision": "test-fla",
        "dependency_revisions": {"torch": torch.__version__},
        "dtype": "float32",
        "dataset_identity": {"name": "synthetic", "revision": "test"},
    }


def _train_step(model, optimizer, scheduler):
    optimizer.zero_grad(set_to_none=True)
    sum(parameter.square().sum() for parameter in model.parameters()).backward()
    optimizer.step()
    scheduler.step()


def _assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for first, second in zip(left, right):
            _assert_nested_equal(first, second)
    else:
        assert left == right


def test_optimizer_and_wsd_checkpoint_round_trip(tmp_path, monkeypatch):
    def test_muon(parameters, *, lr, weight_decay):
        return torch.optim.SGD(
            parameters, lr=lr, weight_decay=weight_decay, momentum=0.9
        )

    monkeypatch.setattr(torch.optim, "Muon", test_muon, raising=False)
    model = ToyLM()
    optimizer = build_optimizer(model, muon_lr=0.02, adamw_lr=3e-4)
    scheduler = build_wsd_scheduler(
        optimizer, total_steps=8, warmup_steps=2, decay_steps=2, min_lr_ratio=0.1
    )
    for _ in range(3):
        _train_step(model, optimizer, scheduler)

    checkpoint = tmp_path / "training.pt"
    save_checkpoint(
        checkpoint,
        model,
        optimizer,
        scheduler=scheduler,
        metadata=_metadata(),
        cursor={"step": 3},
    )

    resumed_model = ToyLM()
    resumed_optimizer = build_optimizer(
        resumed_model, muon_lr=0.02, adamw_lr=3e-4
    )
    resumed_scheduler = build_wsd_scheduler(
        resumed_optimizer, total_steps=8, warmup_steps=2, decay_steps=2,
        min_lr_ratio=0.1,
    )
    cursor = load_checkpoint(
        checkpoint,
        resumed_model,
        resumed_optimizer,
        scheduler=resumed_scheduler,
        expected_metadata=_metadata(),
    )

    assert cursor == {"step": 3}
    _assert_nested_equal(model.state_dict(), resumed_model.state_dict())
    _assert_nested_equal(optimizer.state_dict(), resumed_optimizer.state_dict())
    _assert_nested_equal(scheduler.state_dict(), resumed_scheduler.state_dict())

    _train_step(model, optimizer, scheduler)
    _train_step(resumed_model, resumed_optimizer, resumed_scheduler)
    _assert_nested_equal(model.state_dict(), resumed_model.state_dict())
    _assert_nested_equal(optimizer.state_dict(), resumed_optimizer.state_dict())
    _assert_nested_equal(scheduler.state_dict(), resumed_scheduler.state_dict())


def test_wsd_warms_stays_stable_then_decays():
    parameter = nn.Parameter(torch.ones(()))
    optimizer = torch.optim.AdamW([parameter], lr=1.0)
    scheduler = build_wsd_scheduler(
        optimizer, total_steps=10, warmup_steps=2, decay_steps=2, min_lr_ratio=0.1
    )
    rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(9):
        parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])

    assert rates[:2] == [0.5, 1.0]
    assert rates[2:8] == [1.0] * 6
    assert rates[8] == pytest.approx(0.55)
    assert rates[9] == pytest.approx(0.1)
