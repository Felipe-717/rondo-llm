import json

import pytest

from scripts.plot_training import plot, read_log, summarize


def test_read_and_summary(tmp_path):
    log = tmp_path / "log.jsonl"
    rows = [{"type": "train", "step": 1, "loss": 3.0, "trained_tokens": 10, "elapsed_s": 2},
            {"type": "other"}, {"type": "train", "step": 2, "loss": 2.0, "trained_tokens": 20, "elapsed_s": 4},
            {"type": "val", "step": 2, "val_loss": 2.2, "val_ppl": 9.0}]
    log.write_text("\n" + "\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    records = read_log(log)
    summary = summarize(records)
    assert summary["min_loss"] == 2.0
    assert summary["final_val_loss"] == 2.2
    assert summary["mean_tokens_per_sec"] == 5


def test_plot(tmp_path):
    pytest.importorskip("matplotlib")
    records = [{"type": "train", "step": 1, "loss": 3.0, "elapsed_s": 1}]
    plot(records, tmp_path)
    assert (tmp_path / "loss.png").exists()
    assert (tmp_path / "summary.json").exists()
