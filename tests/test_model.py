import torch
from torch import nn

from rondo.model import RondoLM


def make_model(loops=3):
    return RondoLM(
        vocab_size=31,
        width=16,
        n_heads=4,
        gdn_modules=[nn.Identity() for _ in range(6)],
        loops=loops,
    )


def test_future_tokens_do_not_change_prefix_logits():
    torch.manual_seed(0)
    model = make_model().eval()
    tokens = torch.randint(0, 31, (2, 7))
    changed = tokens.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % 31

    with torch.no_grad():
        logits = model(tokens)
        changed_logits = model(changed)

    torch.testing.assert_close(logits[:, :4], changed_logits[:, :4])


def test_core_blocks_are_reused_and_embeddings_are_tied():
    model = make_model(loops=3)
    calls = [0] * len(model.core)
    hooks = [
        block.register_forward_hook(lambda _module, _inputs, _output, i=i: calls.__setitem__(i, calls[i] + 1))
        for i, block in enumerate(model.core)
    ]

    model(torch.randint(0, 31, (1, 5)))
    for hook in hooks:
        hook.remove()

    assert calls == [3] * len(model.core)
    assert model.lm_head.weight is model.token_embedding.weight
