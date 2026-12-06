import sys
import types
import json

import pytest
import torch
from torch import nn

from rondo.factory import build_production_model
from scripts.count_production import count_parameters, main


CONFIG = dict(vocab_size=31, width=8, n_heads=2, loops=3, context_length=16,
              bigram_buckets=17, trigram_buckets=19, memory_dim=5)


def test_factory_and_actual_unique_count(monkeypatch, tmp_path, capsys):
    class FakeFLAGDN(nn.Module):
        def __init__(self, width, heads):
            super().__init__()
            self.projection = nn.Linear(width, width + heads, bias=False)

        def forward(self, x):
            return self.projection(x)[..., :x.shape[-1]]

    monkeypatch.setitem(sys.modules, "rondo.fla_gdn", types.SimpleNamespace(FLAGDN=FakeFLAGDN))
    with torch.device("meta"):
        model = build_production_model(CONFIG)
    mixers = [block.mixer for block in (*model.prelude, *model.core[:3], model.coda[0])]
    assert len({id(mixer) for mixer in mixers}) == 6
    assert all(isinstance(mixer, FakeFLAGDN) for mixer in mixers)
    assert model.lm_head.weight is model.token_embedding.weight
    assert model.loops == CONFIG["loops"]
    assert model.memory.bigram_embedding.weight.shape == (17, 5)
    counts = count_parameters(model)
    assert counts["embeddings"] == 31 * 8
    assert counts["memory"] == sum(p.numel() for p in model.memory.parameters())
    assert counts["head"] == 0
    assert sum(counts.values()) == sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.memory.gate.bias.requires_grad_(False)
    assert sum(count_parameters(model).values()) == sum(counts.values()) - 1
    path = tmp_path / "config.json"
    path.write_text(json.dumps(CONFIG), encoding="utf-8")
    monkeypatch.setattr("scripts.count_production.importlib.import_module", lambda name: None)
    monkeypatch.setattr(sys, "argv", ["count_production", "--config", str(path)])
    main()
    output = capsys.readouterr().out
    assert f"unique trainable total: {sum(counts.values()):,}" in output
    assert "context length: 16" in output
    assert f"AdamW two FP32 states estimate: {sum(counts.values()) * 8:,} bytes" in output


@pytest.mark.parametrize("key,value", [("loops", 0), ("memory_dim", True), ("n_heads", 3), ("context_length", 0)])
def test_invalid_config(key, value):
    with pytest.raises(ValueError):
        build_production_model({**CONFIG, key: value})
