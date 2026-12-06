import json
import subprocess
import sys
from pathlib import Path

import pytest

from rondo.gdn import ReferenceGDN
from rondo.memory import HashedNgramMemory
from rondo.model import RondoLM
from scripts.count_params import count_params


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("width,heads,memory_dim,loops", [(8, 2, 5, 1), (18, 3, 7, 4)])
def test_counts_match_tiny_model(width, heads, memory_dim, loops):
    config = dict(vocab_size=31, width=width, n_heads=heads, loops=loops,
                  context_length=16, bigram_buckets=17, trigram_buckets=19,
                  memory_dim=memory_dim)
    model = RondoLM(config["vocab_size"], width, heads, loops=loops,
                    gdn_modules=[ReferenceGDN(width, heads) for _ in range(6)],
                    memory=HashedNgramMemory(width, 17, 19, memory_dim))
    counts = count_params(config)
    assert counts["embeddings"] == model.token_embedding.weight.numel()
    assert counts["memory"] == sum(p.numel() for p in model.memory.parameters())
    assert counts["head"] == 0
    assert sum(counts.values()) == sum(p.numel() for p in model.parameters())


def test_200m_config_and_cli():
    path = ROOT / "configs" / "rondo-200m.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    counts = count_params(config)
    total = sum(counts.values())
    assert 195_000_000 <= total <= 205_000_000
    assert 0.045 <= counts["memory"] / total <= 0.055
    output = subprocess.check_output([sys.executable, str(ROOT / "scripts" / "count_params.py"),
                                      "--config", str(path)], text=True)
    assert f"unique total: {total:,}" in output
    assert "context length: 512" in output


@pytest.mark.parametrize("key,value", [("loops", 0), ("memory_dim", True), ("n_heads", 7)])
def test_invalid_config(key, value):
    config = dict(vocab_size=31, width=16, n_heads=4, loops=3, context_length=16,
                  bigram_buckets=17, trigram_buckets=19, memory_dim=8)
    config[key] = value
    with pytest.raises(ValueError):
        count_params(config)
