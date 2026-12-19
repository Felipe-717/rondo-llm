"""scripts/pod_en.sh orchestration with a fake recipe: no GPU, network or datasets."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
FAKE_RECIPE = r"""#!/usr/bin/env bash
set -euo pipefail
stage=$1; shift
echo "$stage $* mb=${MICRO_BATCH:-} accum=${ACCUM_STEPS:-} target=${TARGET:-}" >> "$ROOT/calls.log"
case "$stage" in
  train)
    if [[ "$MICRO_BATCH" == 32 ]]; then echo "torch.OutOfMemoryError: CUDA out of memory" >&2; exit 1; fi
    mkdir -p "$RUN"
    echo '{"step": 1, "tokens_per_sec": 20000.0, "peak_mem_gb": 9.5}' >> "$RUN/train.jsonl"
    touch "$RUN/pretrain.pt" ;;
  orca-en)
    mkdir -p "$CHAT_DATA"
    printf '%s\n' '{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "1 + 1 = 2\nAnswer: 2"}], "answer": 2}' > "$CHAT_DATA/orca-en.jsonl"
    echo '{"filters": {"scanned": 3}, "train": 1}' ;;
  grpo) mkdir -p "$RUN"; touch "$RUN/grpo.pt" ;;
esac
"""


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32",
                    reason="needs GNU bash, df, tar and sha256sum (run in WSL or on the pod)")
def test_all_phases_probe_skip_and_resume(tmp_path):
    scripts = tmp_path / "repo" / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy(REPO / "scripts" / "pod_en.sh", scripts)
    (scripts / "rondo_es.sh").write_text(FAKE_RECIPE, encoding="utf-8", newline="\n")
    (scripts / "runpod_pipeline.sh").write_text("echo pipeline \"$@\" >> \"$ROOT/calls.log\"\n",
                                                encoding="utf-8", newline="\n")
    root = tmp_path / "root"
    env = {**os.environ, "ROOT": str(root), "MICRO_BATCHES": "32 16", "MIN_FREE_GB": "0"}

    def run():
        return subprocess.run(["bash", str(scripts / "pod_en.sh"), "all"], env=env, text=True,
                              capture_output=True, check=True).stdout

    out = run()
    assert "FINISHED all" in out and "micro-batch 32: out of memory" in out
    assert (root / "batch.env").read_text().split() == ["MICRO_BATCH=16", "ACCUM_STEPS=4"]
    summary = (root / "smoke-summary.txt").read_text()
    assert "20000.0" in summary and "about 13.9 h" in summary and '"scanned": 3' in summary
    assert "answer = 2" in (root / "orca-review.md").read_text()
    assert (root / "rondo-en-export.tar").is_file()
    calls = (root / "calls.log").read_text().splitlines()
    assert any(c.startswith("train  mb=16 accum=4 target=4000000") for c in calls)
    assert any(c.startswith("train  mb=16 accum=4 target=1000000000") for c in calls)
    assert calls[-1].startswith("bench ")

    # A rerun skips finished stages; an interrupted pretraining resumes from its checkpoint.
    (root / "logs" / "full-train.done").unlink()
    before = len(calls)
    out = run()
    calls = (root / "calls.log").read_text().splitlines()[before:]
    assert [c.split(" mb=")[0] for c in calls] == ["train --resume"]
    assert "skip full-sft (done)" in out


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32", reason="needs GNU bash")
def test_smoke_refuses_full_run_when_too_slow(tmp_path):
    root = tmp_path / "root"
    run = root / "smoke" / "run"
    run.mkdir(parents=True)
    (run / "train.jsonl").write_text('{"tokens_per_sec": 5000.0}\n')
    (root / "batch.env").write_text("MICRO_BATCH=8\nACCUM_STEPS=8\n")
    env = {**os.environ, "ROOT": str(root), "MAX_HOURS": "30", "MIN_FREE_GB": "0"}
    result = subprocess.run(["bash", str(REPO / "scripts" / "pod_en.sh"), "summary"], env=env,
                            text=True, capture_output=True)
    assert result.returncode != 0 and "exceeds MAX_HOURS=30" in result.stderr
