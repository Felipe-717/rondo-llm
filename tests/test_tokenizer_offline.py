import json
import os

import pytest
import torch
import torch.nn.functional as F

from rondo.data import TokenizedDataset, load_local_tokenizer, prepare_jsonl
from rondo.gdn import ReferenceGDN
from rondo.memory import HashedNgramMemory
from rondo.model import RondoLM


@pytest.mark.skipif(os.environ.get("RONDO_REAL_TOKENIZER") != "1", reason="requires pinned tokenizer cached locally")
def test_cached_tokenizer_prepares_and_resumes_synthetic_documents(tmp_path):
    tokenizer = load_local_tokenizer()
    assert len(tokenizer) == 49152
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    train.write_text("".join(json.dumps({"text": text}) + "\n" for text in
                             ("Rondo aprende patrones.", "Una prueba de datos.")), encoding="utf-8")
    validation.write_text(json.dumps({"text": "Validación independiente."}) + "\n", encoding="utf-8")
    output = tmp_path / "prepared"
    prepare_jsonl(output, train_input=train, validation_input=validation)
    dataset = TokenizedDataset(output, "train")
    first, cursor = next(dataset.iter_documents())
    remainder = list(dataset.iter_documents(cursor))
    assert tokenizer.decode(first["input_ids"]) == "Rondo aprende patrones."
    assert len(remainder) == 1
    model = RondoLM(len(tokenizer), 8, 2, gdn_modules=[ReferenceGDN(8, 2) for _ in range(6)],
                    memory=HashedNgramMemory(8, 32, 32), loops=1)
    tokens = torch.tensor([first["input_ids"]])
    logits = model(tokens[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, len(tokenizer)), tokens[:, 1:].reshape(-1))
    loss.backward()
    assert torch.isfinite(loss)
