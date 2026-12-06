import subprocess
import sys


def test_local_smoke_runs_end_to_end():
    result = subprocess.run([sys.executable, "-m", "scripts.smoke_local"],
                            capture_output=True, text=True, check=True)
    assert "training_tokens=224" in result.stdout
    assert "checkpoint=save and reload passed" in result.stdout
