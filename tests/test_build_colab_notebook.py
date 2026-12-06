import ast
import base64
import hashlib
import io
import json
import re
import zipfile

import pytest

from scripts import build_colab_notebook as builder

ROOT = builder.ROOT
NOTEBOOK = ROOT / "notebooks" / "rondo_colab_t4.ipynb"
FORBIDDEN_ARCHIVE_PREFIXES = ("data/", "runs/", "tmp/", "dist/", "hf-home/", ".venv", ".local-deps",
                              ".triton-cache", ".pytest_cache")
LOCAL_MARKERS = ("felip", "C:\\", "Users\\", "/home/", "file://")


def _load_notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _cell_source(notebook, cell_id):
    for cell in notebook["cells"]:
        if cell["id"] == cell_id:
            return "".join(cell["source"])
    raise KeyError(cell_id)


def _embedded_zip(notebook):
    source = _cell_source(notebook, "c06-code")
    declared = re.search(r"EMBEDDED_CODE_SHA256 = '([0-9a-f]{64})'", source).group(1)
    block = re.search(r"EMBEDDED_CODE_B64 = '''\n(.*?)\n'''", source, re.S).group(1)
    return declared, base64.b64decode("".join(block.split()), validate=True)


def test_notebook_is_valid_nbformat():
    nbformat = pytest.importorskip("nbformat")
    nbformat.validate(nbformat.reads(NOTEBOOK.read_text(encoding="utf-8"), as_version=4))


def test_committed_notebook_is_regenerated_by_builder():
    text, _ = builder.render_notebook(ROOT)
    assert NOTEBOOK.read_text(encoding="utf-8") == text, "run: python scripts/build_colab_notebook.py"


def test_builder_output_is_deterministic():
    assert builder.build_code_zip(ROOT) == builder.build_code_zip(ROOT)
    assert builder.render_notebook(ROOT) == builder.render_notebook(ROOT)


def test_embedded_zip_extracts_and_sha256_matches(tmp_path):
    declared, data = _embedded_zip(_load_notebook())
    assert hashlib.sha256(data).hexdigest() == declared
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.testzip() is None
        archive.extractall(tmp_path)
    for relative in ("rondo/fla_gdn.py", "scripts/train_prepared.py", "scripts/verify_data.py",
                     "configs/rondo-fla-200m.json", "tests/test_fla_gdn.py", "requirements-torch29.txt"):
        assert (tmp_path / relative).is_file(), relative


def test_embedded_zip_holds_code_only_in_fixed_order():
    _, data = _embedded_zip(_load_notebook())
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
    assert names == sorted(names)
    assert not [name for name in names if name.startswith(FORBIDDEN_ARCHIVE_PREFIXES)]
    assert not [name for name in names if "__pycache__" in name or name.endswith(".pyc")]
    assert "scripts/package_colab.py" not in names
    assert "scripts/build_colab_notebook.py" not in names


def test_no_local_paths_in_notebook_text_or_embedded_code():
    notebook = _load_notebook()
    for cell in notebook["cells"]:
        if cell["id"] == "c06-code":
            continue
        source = "".join(cell["source"])
        for marker in LOCAL_MARKERS:
            assert marker not in source, (cell["id"], marker)
    _, data = _embedded_zip(notebook)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in archive.namelist():
            content = archive.read(name).decode("utf-8")
            for marker in LOCAL_MARKERS:
                assert marker not in content, (name, marker)


def test_code_cells_parse_ignoring_magics():
    for cell in _load_notebook()["cells"]:
        if cell["cell_type"] == "code":
            source = "\n".join(line for line in "".join(cell["source"]).splitlines()
                               if not line.startswith(("%", "!")))
            ast.parse(source, filename=cell["id"])


def test_cell_ids_are_unique_and_gates_are_present():
    notebook = _load_notebook()
    ids = [cell["id"] for cell in notebook["cells"]]
    assert len(ids) == len(set(ids))
    text = "".join("".join(cell["source"]) for cell in notebook["cells"])
    for gate in ("VERSION GATE PASSED", "DATA GATE PASSED", "FLA tests", "FIT GATE PASSED",
                 "RESUME GATE PASSED", "TRAINING DONE", "results.json"):
        assert gate in text, gate


def test_data_and_tokenizer_are_pinned_and_downloaded_inside_colab():
    text = NOTEBOOK.read_text(encoding="utf-8")
    assert "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9" in text
    assert "741998987a281c7f2bdeb0cecb39ae57446e71df" in text
    assert "--max-bytes" in text and "50000000" in text
    assert "--max-documents" in text and "40000" in text
    assert "--validation-fraction" in text and "0.02" in text
    for marker in ("EXPECTED_ZIP_SHA256", "MyDrive/rondo-llm.zip", "package_colab"):
        assert marker not in text


def test_notebook_size_within_limit():
    assert NOTEBOOK.stat().st_size <= builder.NOTEBOOK_BYTE_LIMIT
