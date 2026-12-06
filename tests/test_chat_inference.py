import json

import pytest
import torch

from rondo import chat, inference
from rondo.data import TOKENIZER_NAME, TOKENIZER_REVISION, load_local_tokenizer


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        return [ord(c) + 10 for c in text]


def test_assistant_mask_and_truncation():
    messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Yes"}]
    ids, labels = chat.encode_conversation(Tokenizer(), messages, 100)
    assert [x for x in labels if x != -100] == [ord(c) + 10 for c in "Yes"] + [2]
    assert chat.encode_conversation(Tokenizer(), messages, 3) is None
    assert chat.encode_prompt(Tokenizer(), messages)[-len("assistant\n")-1] == 1
    with pytest.raises(ValueError):
        chat.encode_conversation(Tokenizer(), [{"role": "bad", "content": "x"}], 100)


def test_pinned_tokenizer_chat_tokens():
    tokenizer = load_local_tokenizer()
    assert tokenizer.encode("<|im_start|>", add_special_tokens=False) == [1]
    assert tokenizer.encode("<|im_end|>", add_special_tokens=False) == [2]


def test_inference_validates_metadata(tmp_path, monkeypatch):
    config = {"width": 2}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    model = torch.nn.Linear(2, 2)
    monkeypatch.setattr(inference, "build_production_model", lambda _: torch.nn.Linear(2, 2))
    checkpoint = tmp_path / "model.pt"
    payload = {"format_version": 2, "model": model.state_dict(), "metadata": {
        "architecture_config": {"model": config}, "tokenizer_revision": TOKENIZER_NAME + "@" + TOKENIZER_REVISION}}
    torch.save(payload, checkpoint)
    loaded = inference.load_model_for_inference(checkpoint, path, "cpu")
    assert not loaded.training
    torch.testing.assert_close(loaded.weight, model.weight)
    payload["metadata"]["tokenizer_revision"] = "wrong"
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="tokenizer"):
        inference.load_model_for_inference(checkpoint, path, "cpu")


@pytest.mark.parametrize("format_name", ["rondo-sft-1", "rondo-dpo-1"])
def test_inference_post_training_formats(tmp_path, monkeypatch, format_name):
    config = {"width": 2}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    model = torch.nn.Linear(2, 2)
    monkeypatch.setattr(inference, "build_production_model", lambda _: torch.nn.Linear(2, 2))
    checkpoint = tmp_path / "model.pt"
    torch.save({"format": format_name, "model": model.state_dict(), "metadata": {
        "config": config, "tokenizer_revision": TOKENIZER_REVISION}}, checkpoint)
    loaded = inference.load_model_for_inference(checkpoint, path, "cpu")
    assert not loaded.training
    torch.testing.assert_close(loaded.weight, model.weight)
