import torch
import torch.nn.functional as F

from rondo.gdn import ReferenceGDN
from rondo.memory import HashedNgramMemory
from rondo.model import RondoLM


def make_model():
    return RondoLM(16, 8, 2, gdn_modules=[ReferenceGDN(8, 2) for _ in range(6)],
                   memory=HashedNgramMemory(8, 32, 32), loops=2)


def test_hybrid_prefix_and_checkpoint(tmp_path):
    torch.manual_seed(2)
    model = make_model().eval()
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    modified = torch.tensor([[1, 2, 3, 8, 9]])
    with torch.no_grad():
        logits = model(tokens)
        torch.testing.assert_close(logits[:, :3], model(modified)[:, :3])
    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)
    restored = make_model().eval()
    restored.load_state_dict(torch.load(path, weights_only=True))
    with torch.no_grad():
        torch.testing.assert_close(logits, restored(tokens))


def test_hybrid_learns_synthetic_batch():
    torch.manual_seed(7)
    model = make_model()
    tokens = torch.tensor([[1, 2, 3, 4, 1, 2, 3, 4]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    losses = []
    for _ in range(40):
        optimizer.zero_grad()
        logits = model(tokens[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, 16), tokens[:, 1:].reshape(-1))
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5
