"""Build notebooks/rondo_colab_t4.ipynb with the project code embedded as a deterministic zip.

Run from the repository root: python scripts/build_colab_notebook.py [--output PATH]
The notebook is the only file uploaded to Colab. Its code cell carries the zip as base64, checks
its sha256 and extracts it to /content/rondo-llm. The zip holds code only (rondo/, scripts/, configs/,
tests/test_fla_gdn.py and requirements). Data and the tokenizer are downloaded inside Colab.
"""

import argparse
import base64
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "notebooks" / "rondo_colab_t4.ipynb"
NOTEBOOK_BYTE_LIMIT = 400 * 1024
ZIP_DATE_TIME = (1980, 1, 1, 0, 0, 0)
EXCLUDED_SCRIPTS = frozenset({"package_colab.py", "build_colab_notebook.py"})
TEST_FILES = ("tests/test_fla_gdn.py",)
REQUIREMENTS = "requirements-torch29.txt"
# A local wheel path is not portable and must not reach the notebook; the notebook installs pinned
# versions from the index instead, so this line is not needed in Colab.
LOCAL_REQUIREMENT_PREFIXES = ("torch @ file://",)
BASE64_LINE_LENGTH = 76


def code_files(root):
    """Return {archive name: bytes} for the code bundle, sorted by name."""
    root = Path(root)
    files = {}
    for directory, pattern in (("rondo", "*.py"), ("scripts", "*.py"), ("configs", "*.json")):
        for path in sorted((root / directory).glob(pattern)):
            if directory == "scripts" and path.name in EXCLUDED_SCRIPTS:
                continue
            files[path.relative_to(root).as_posix()] = path.read_bytes()
    for name in TEST_FILES:
        files[name] = (root / name).read_bytes()
    lines = (root / REQUIREMENTS).read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [line for line in lines if not line.startswith(LOCAL_REQUIREMENT_PREFIXES)]
    files[REQUIREMENTS] = "".join(kept).encode("utf-8")
    return dict(sorted(files.items()))


def build_code_zip(root):
    """Return the deterministic zip bytes: sorted names, fixed timestamps and permissions."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in code_files(root).items():
            info = zipfile.ZipInfo(name, date_time=ZIP_DATE_TIME)
            info.external_attr = 0o644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return buffer.getvalue()


def _base64_block(data):
    encoded = base64.b64encode(data).decode("ascii")
    return "\n".join(encoded[i:i + BASE64_LINE_LENGTH] for i in range(0, len(encoded), BASE64_LINE_LENGTH))


CELLS = [
    ("markdown", "t01-intro", r"""
# Rondo FLA candidate: gated Colab T4 run

Gated preflight and short training stretch for the FLA candidate `configs/rondo-fla-200m.json` on a Colab T4 (sm75). The T4 has no native BF16, so the default precision is `fp16` (CUDA autocast with GradScaler). Nothing here has been run on Colab yet: every number the notebook prints is measured by the run that executes it.

**Upload only this notebook.** The project code is embedded in it as a deterministic zip (@@ZIP_BYTES@@ bytes, sha256 `@@ZIP_SHA256@@`). The Hugging Face data and the tokenizer are downloaded inside Colab. Google Drive is used only for checkpoints, logs, the prepared-data cache and `results.json`.

Before running:
1. Upload `rondo_colab_t4.ipynb` to Colab.
2. Set the runtime to GPU (T4).
3. Run the sections in order. Section 2 installs the pinned packages and needs a runtime restart. After the restart, run section 0 and section 0b again (this extracts the code again), then section 2b.
4. After a disconnect, run again from section 0 and section 0b. The code in `/content/rondo-llm` is lost if the VM is recycled; the prepared-data cache on Drive is reused only if it verifies.

Each gate stops the notebook with an explicit message. Precision, config and steps are only changed by you, in the parameters cell.
"""),
    ("markdown", "t02-params", r"""
## 0. Parameters and helpers
"""),
    ("code", "c03-params", r"""
import json
import os
import subprocess
import sys
import time

# Editable parameters. Flags used below are the real ones of scripts/train_prepared.py (--help).
PRECISION = 'fp16'                           # T4 (sm75) has no native BF16; the gates reject bf16 without native support
CONFIG_NAME = 'configs/rondo-fla-200m.json' # context_length (512) is read from this file
FIT_STEPS = 2                                # section 5: fit gate
RESUME_CHECK_STEPS = 4                       # section 6: 2 capped steps, then resume to 4
STEPS = 200                                  # section 7: total optimizer steps (LR schedule horizon)
CHUNK_STEPS = 50                             # section 7: optimizer steps per trainer process
CHECKPOINT_EVERY = 25                        # section 7: checkpoint interval in steps

# Paths. Code lives in PROJECT (re-extracted by section 0b). Tokenizer and data live outside PROJECT.
PROJECT = '/content/rondo-llm'
CONFIG = os.path.join(PROJECT, CONFIG_NAME)
HF_HOME = '/content/hf-home'
DATA_ROOT = '/content/data'
ACQUIRED_DIR = DATA_ROOT + '/acquired/fineweb-edu-sample-10BT'
DATA_DIR = DATA_ROOT + '/fineweb-edu-50mb-prepared'
MANIFEST = os.path.join(DATA_DIR, 'manifest.json')
WORK = '/content/work'                       # local scratch for the fit gate checkpoint
DRIVE_RESULTS = '/content/drive/MyDrive/rondo-llm-results'
DRIVE_DATA_CACHE = DRIVE_RESULTS + '/data-cache/fineweb-edu-sample-10BT-prepared'
TRAIN_CKPT = DRIVE_RESULTS + '/checkpoints/train-' + PRECISION + '-' + str(STEPS) + 'steps.pt'

# Pinned data and tokenizer identities (section 3).
DATA_REPO = 'HuggingFaceFW/fineweb-edu'
DATA_CONFIG = 'sample-10BT'
DATA_REVISION = '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9'
DATA_LICENSE = 'ODC-By-1.0'
DATA_MAX_BYTES = 50000000                    # cap on UTF-8 bytes of written text
DATA_MAX_DOCUMENTS = 40000                   # cap on rows read from the source
DATA_VALIDATION_FRACTION = 0.02
TOKENIZER_NAME = 'HuggingFaceTB/SmolLM-135M'
TOKENIZER_REVISION = '741998987a281c7f2bdeb0cecb39ae57446e71df'
TOKENIZER_FILES = ['config.json', 'merges.txt', 'special_tokens_map.json', 'tokenizer.json',
                   'tokenizer_config.json', 'vocab.json']

# Environment for every trainer and test process. TRITON_F32_DEFAULT=ieee is the measured parity
# setting; the trainer refuses to train or resume without it.
ENV = dict(os.environ)
ENV.update({
    'TRITON_F32_DEFAULT': 'ieee',
    'HF_HUB_OFFLINE': '1',
    'HF_HOME': HF_HOME,
    'PYTHONUNBUFFERED': '1',
})

# Runs the real trainer CLI in a child process. The wrapper only adds CUDA peak-memory reporting at exit.
WRAPPER = '''
import atexit, runpy, sys
import torch

def _report():
    if torch.cuda.is_available():
        print('gpu_peak_allocated_bytes=%d' % torch.cuda.max_memory_allocated(), flush=True)
        print('gpu_peak_reserved_bytes=%d' % torch.cuda.max_memory_reserved(), flush=True)

atexit.register(_report)
sys.argv = ['scripts/train_prepared.py'] + sys.argv[1:]
runpy.run_path('scripts/train_prepared.py', run_name='__main__')
'''

def run_trainer(args, log_name):
    # Runs scripts/train_prepared.py with the given flags, streams output to Drive, parses key=value fields.
    os.makedirs(DRIVE_RESULTS + '/logs', exist_ok=True)
    cmd = [sys.executable, '-c', WRAPPER, '--config', CONFIG] + args
    start = time.time()
    lines = []
    with open(DRIVE_RESULTS + '/logs/' + log_name, 'w', encoding='utf-8') as log:
        process = subprocess.Popen(cmd, cwd=PROJECT, env=ENV, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end='')
            log.write(line)
            lines.append(line)
        code = process.wait()
    fields = {}
    for token in ''.join(lines).split():
        if '=' in token:
            key, value = token.split('=', 1)
            fields.setdefault(key, value)
    return {'returncode': code, 'seconds': round(time.time() - start, 2), 'fields': fields,
            'oom': 'out of memory' in ''.join(lines).lower()}
"""),
    ("markdown", "t05-drive", r"""
## 0b. Drive and embedded code

Mounts Drive (checkpoints, logs, data cache, results). Extracts the embedded code to `/content/rondo-llm` after checking its sha256. Safe to re-run: it replaces only `/content/rondo-llm`; the tokenizer and data live outside it.
"""),
    ("code", "c06-code", r"""
import base64
import hashlib
import io
import shutil
import zipfile

from google.colab import drive

drive.mount('/content/drive')
os.makedirs(DRIVE_RESULTS, exist_ok=True)
free_gib = shutil.disk_usage('/content/drive/MyDrive').free / 2**30
print('Drive free GiB: %.1f' % free_gib)
if free_gib < 6:
    print('WARNING: under 6 GiB free on Drive; a 196M checkpoint with optimizer state is roughly 2 GB')

# Code only: rondo/, scripts/, configs/, tests/test_fla_gdn.py and the requirements file, built by
# scripts/build_colab_notebook.py. The sha256 below is checked before extraction.
EMBEDDED_CODE_SHA256 = '@@ZIP_SHA256@@'
EMBEDDED_CODE_B64 = '''
@@ZIP_B64@@
'''
code_zip = base64.b64decode(''.join(EMBEDDED_CODE_B64.split()))
assert hashlib.sha256(code_zip).hexdigest() == EMBEDDED_CODE_SHA256, (
    'embedded code sha256 mismatch: the notebook text was altered or truncated; upload the notebook again')
if os.path.isdir(PROJECT):
    shutil.rmtree(PROJECT)
os.makedirs(PROJECT)
with zipfile.ZipFile(io.BytesIO(code_zip)) as archive:
    archive.extractall(PROJECT)
os.chdir(PROJECT)
print('extracted code to', PROJECT, '| files', sum(len(files) for _, _, files in os.walk(PROJECT)),
      '| sha256 ok', EMBEDDED_CODE_SHA256)
"""),
    ("markdown", "t07-gpu", r"""
## 1. GPU inspection

Uses `nvidia-smi` so no torch import happens before the pinned install.
"""),
    ("code", "c08-gpu", r"""
gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
                     capture_output=True, text=True)
assert gpu.returncode == 0, 'nvidia-smi failed: no GPU. Set Runtime > Change runtime type > T4 GPU.'
print('GPU (name, memory, driver):', gpu.stdout.strip())
if 'T4' not in gpu.stdout:
    print('WARNING: this is not a T4; the measurements below describe this GPU')
"""),
    ("markdown", "t09-install", r"""
## 2. Pinned install

Versions come from `requirements-torch29.txt` (torch 2.9.1 cu128, triton 3.5.1, flash-linear-attention 0.5.2, transformers 5.24.0, tokenizers 0.23.3). The local-wheel line for torch in that file is not included in the embedded copy. `datasets` is not in that file: it is pinned to 3.6.0, the version measured locally with `scripts/acquire_data.py`, and its version is recorded in `results.json`.

After this cell, **restart the runtime** (Runtime > Restart session). Then run section 0 and section 0b again (the code is extracted again), then section 2b.
"""),
    ("code", "c10-install", r"""
%pip install -q --extra-index-url https://download.pytorch.org/whl/cu128 torch==2.9.1
%pip install -q triton==3.5.1 flash-linear-attention==0.5.2 transformers==5.24.0 tokenizers==0.23.3 pytest datasets==3.6.0
"""),
    ("markdown", "t11-verify", r"""
## 2b. Verify versions after the restart

Stops if the Python, torch, CUDA build, triton or FLA versions differ, if `torch.optim.Muon` is missing (there is no AdamW fallback), if the embedded code is not extracted, or if BF16 is requested on a GPU without native BF16.
"""),
    ("code", "c12-verify", r"""
import importlib.metadata as metadata
import sys

import torch

assert os.path.isfile(os.path.join(PROJECT, 'scripts', 'verify_data.py')), 'run section 0b first (it extracts the code)'
print('python', sys.version.split()[0], '| torch', torch.__version__, '| cuda build', torch.version.cuda)
print('gpu', torch.cuda.get_device_name(0), '| capability', torch.cuda.get_device_capability(0),
      '| memory GiB', round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2))
print('native bf16', torch.cuda.is_bf16_supported(including_emulation=False))
print('triton', metadata.version('triton'), '| flash-linear-attention', metadata.version('flash-linear-attention'),
      '| transformers', metadata.version('transformers'), '| tokenizers', metadata.version('tokenizers'),
      '| datasets', metadata.version('datasets'))
assert sys.version_info[:2] == (3, 12), 'Python 3.12 is the measured version; use a runtime with it'
assert torch.__version__.split('+')[0] == '2.9.1', 'torch must be 2.9.1; restart the runtime after the install'
assert (torch.version.cuda or '').startswith('12.8'), 'expected the cu128 build'
assert metadata.version('triton') == '3.5.1', 'triton must be 3.5.1'
assert metadata.version('flash-linear-attention') == '0.5.2', 'flash-linear-attention must be 0.5.2'
assert hasattr(torch.optim, 'Muon'), 'torch.optim.Muon is missing: stop here, there is no AdamW fallback'
assert torch.cuda.is_available(), 'CUDA is not available'
if PRECISION == 'bf16':
    assert torch.cuda.is_bf16_supported(including_emulation=False), 'BF16 is not native on this GPU; use PRECISION = fp16'
print('VERSION GATE PASSED')
"""),
    ("markdown", "t13-tokenizer", r"""
## 3. Tokenizer

Downloads only the six tokenizer and config files that `rondo.data.load_local_tokenizer` reads, at the pinned SmolLM-135M revision, into `HF_HOME`. This is a small network download without model weights. The offline probe then loads the tokenizer with `local_files_only` (`HF_HUB_OFFLINE=1`) and checks the vocabulary size of 49,152.
"""),
    ("code", "c14-tokenizer", r"""
from huggingface_hub import snapshot_download

snapshot_path = snapshot_download(repo_id=TOKENIZER_NAME, revision=TOKENIZER_REVISION,
                                  allow_patterns=TOKENIZER_FILES, cache_dir=HF_HOME + '/hub')
print('tokenizer snapshot', snapshot_path)
missing = [name for name in TOKENIZER_FILES if not os.path.isfile(os.path.join(snapshot_path, name))]
assert not missing, 'tokenizer files missing after download: %s' % missing

probe_code = '''
from rondo.data import load_local_tokenizer
tokenizer = load_local_tokenizer()
assert len(tokenizer) == 49152, len(tokenizer)
print('tokenizer ok', len(tokenizer), tokenizer.decode(tokenizer.encode('Rondo aprende patrones.')))
'''
probe = subprocess.run([sys.executable, '-c', probe_code], cwd=PROJECT, env=ENV, capture_output=True, text=True)
print(probe.stdout)
print(probe.stderr[-2000:])
assert probe.returncode == 0, 'tokenizer load failed from HF_HOME (offline)'
"""),
    ("markdown", "t14-data-warning", r"""
## 3b. Data: FineWeb-Edu sample (real network download, about 50 MB of text)

This is **not** a local test file. The next cells open the Hugging Face dataset `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, at the pinned revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, and write about **50 MB of UTF-8 text** (cap 50,000,000 bytes, at most 40,000 rows). Source license: ODC-By 1.0 (dataset card metadata); Common Crawl terms also apply. Check the intended use against those terms yourself.

The reference counts from the local run, informative only: 10,590 rows read, 10,381 train documents (10,833,614 tokens), 207 validation documents. The number of bytes transferred from Hugging Face is not measured; the cap applies to the written text.

The download is skipped if a copy that verifies is already cached on Drive.
"""),
    ("code", "d15-cache", r"""
import shutil

DATA_FROM_CACHE = False
if os.path.isdir(DRIVE_DATA_CACHE):
    if os.path.isdir(DATA_DIR):
        shutil.rmtree(DATA_DIR)
    shutil.copytree(DRIVE_DATA_CACHE, DATA_DIR)
    cached = subprocess.run([sys.executable, '-m', 'scripts.verify_data', DATA_DIR], cwd=PROJECT, env=ENV,
                            capture_output=True, text=True)
    cached_ok = False
    if cached.returncode == 0 and 'manifest and shards verified' in cached.stdout:
        with open(MANIFEST, encoding='utf-8') as manifest_file:
            cached_ok = json.load(manifest_file).get('source_provenance', {}).get('revision') == DATA_REVISION
    if cached_ok:
        DATA_FROM_CACHE = True
        print('reused the verified data cache from Drive:', DRIVE_DATA_CACHE)
    else:
        print('cached data did not verify and will be rebuilt:', cached.stderr[-500:])
        shutil.rmtree(DATA_DIR)
else:
    print('no data cache on Drive: the download below runs')
"""),
    ("code", "d16-acquire", r"""
if not DATA_FROM_CACHE:
    if os.path.isdir(ACQUIRED_DIR):
        shutil.rmtree(ACQUIRED_DIR)          # partial or stale output from an earlier attempt
    download_env = dict(ENV)
    download_env.pop('HF_HUB_OFFLINE', None)  # this step needs the network
    download_env['HF_HUB_DISABLE_XET'] = '1'  # the xet transfer backend can stall in Colab; use plain HTTP
    download_env['HF_HUB_ETAG_TIMEOUT'] = '30'
    download_env['HF_HUB_DOWNLOAD_TIMEOUT'] = '60'
    # Output is live (no capture) so progress bars and errors show while it runs; a hung stream is killed at the timeout.
    try:
        acquire = subprocess.run([
            sys.executable, '-u', 'scripts/acquire_data.py', '--repo', DATA_REPO, '--config', DATA_CONFIG,
            '--revision', DATA_REVISION, '--output-dir', ACQUIRED_DIR,
            '--max-bytes', str(DATA_MAX_BYTES), '--max-documents', str(DATA_MAX_DOCUMENTS),
            '--validation-fraction', str(DATA_VALIDATION_FRACTION), '--download',
        ], cwd=PROJECT, env=download_env, timeout=600)
    except subprocess.TimeoutExpired:
        raise AssertionError('acquisition exceeded 600 s and was killed; rerun this cell, and report the output above if it repeats')
    assert acquire.returncode == 0, 'acquisition failed (exit %d); read the output above' % acquire.returncode
"""),
    ("code", "d17-prepare", r"""
if not DATA_FROM_CACHE:
    if os.path.isdir(DATA_DIR):
        shutil.rmtree(DATA_DIR)
    prepare = subprocess.run([
        sys.executable, '-m', 'scripts.prepare_data',
        '--train-input', ACQUIRED_DIR + '/train.jsonl', '--validation-input', ACQUIRED_DIR + '/validation.jsonl',
        '--output', DATA_DIR, '--source-name', DATA_REPO + ':' + DATA_CONFIG,
        '--source-revision', DATA_REVISION, '--source-license', DATA_LICENSE,
    ], cwd=PROJECT, env=ENV, capture_output=True, text=True)
    print(prepare.stdout[-3000:])
    print(prepare.stderr[-3000:])
    assert prepare.returncode == 0, 'prepare_data failed (exit %d); read the output above' % prepare.returncode
"""),
    ("code", "d18-verify", r"""
import hashlib

check = subprocess.run([sys.executable, '-m', 'scripts.verify_data', DATA_DIR], cwd=PROJECT, env=ENV,
                       capture_output=True, text=True)
print(check.stdout)
print(check.stderr[-2000:])
assert check.returncode == 0 and 'manifest and shards verified' in check.stdout, 'dataset verification failed'
with open(MANIFEST, 'rb') as manifest_file:
    manifest_bytes = manifest_file.read()
data_manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
data_manifest = json.loads(manifest_bytes.decode('utf-8'))
assert data_manifest['source_provenance']['revision'] == DATA_REVISION, 'prepared data is not from the pinned revision'
splits = data_manifest['splits']
print('local reference, informative only (not asserted): train documents %d (ref 10381), train tokens %d '
      '(ref 10833614), validation documents %d (ref 207)'
      % (splits['train']['documents'], splits['train']['tokens'], splits['validation']['documents']))
if not DATA_FROM_CACHE:
    if os.path.isdir(DRIVE_DATA_CACHE):
        shutil.rmtree(DRIVE_DATA_CACHE)
    shutil.copytree(DATA_DIR, DRIVE_DATA_CACHE)
    print('verified data copied to the Drive cache:', DRIVE_DATA_CACHE)
print('DATA GATE PASSED | from_drive_cache', DATA_FROM_CACHE, '| prepared manifest sha256', data_manifest_sha256)
"""),
    ("markdown", "t15-fla", r"""
## 4. FLA tests

Runs `tests/test_fla_gdn.py` with `TRITON_F32_DEFAULT=ieee`. The BF16 tests in `tests/test_fla_bf16.py` are deliberately not included in the notebook: on a T4 they are expected to skip because the GPU has no native BF16.
"""),
    ("code", "c16-fla", r"""
tests = subprocess.run([sys.executable, '-m', 'pytest', 'tests/test_fla_gdn.py', '-q', '-rs'],
                       cwd=PROJECT, env=ENV, capture_output=True, text=True)
print(tests.stdout[-6000:])
print(tests.stderr[-2000:])
assert tests.returncode == 0, 'FLA tests failed on this GPU; read the output above'
"""),
    ("markdown", "t17-fit", r"""
## 5. Fit gate

Runs `FIT_STEPS` optimizer steps with the real trainer (native Muon, fp16 GradScaler, context from the config) and reports peak GPU memory.

If the GPU runs out of memory, the gate stops and changes nothing. The trainer has no batch-size or window flag: the context length comes from the config file, so a smaller context needs a separate config file chosen by you (set `CONFIG_NAME`). Do not treat any change as automatic.
"""),
    ("code", "c18-fit", r"""
with open(CONFIG, encoding='utf-8') as config_file:
    CONTEXT = json.load(config_file)['context_length']
fit_ckpt = WORK + '/fit-check.pt'
os.makedirs(WORK, exist_ok=True)
if os.path.exists(fit_ckpt):
    os.remove(fit_ckpt)
fit = run_trainer(['--manifest', MANIFEST, '--checkpoint', fit_ckpt, '--steps', str(FIT_STEPS),
                   '--precision', PRECISION], 'fit.log')
if fit['oom']:
    raise RuntimeError('OUT OF MEMORY in the fit gate. Nothing was changed automatically. Manual options: '
                       'copy configs/rondo-fla-200m.json to a new config with a lower context_length, '
                       'set CONFIG_NAME to it, and rerun from section 5.')
assert fit['returncode'] == 0, 'fit gate failed with exit code %d; read the log above' % fit['returncode']
fit_fields = fit['fields']
assert fit_fields.get('stop_reason') == 'planned_steps', fit_fields
assert fit_fields.get('step') == '%d/%d' % (FIT_STEPS, FIT_STEPS), fit_fields
fit_peak = int(fit_fields.get('gpu_peak_allocated_bytes', 0))
summary = ('FIT GATE PASSED: context %d, precision %s, skipped_steps %s, last_loss %s, '
           'peak allocated %.2f GiB, %.1f s (includes setup and compile)')
print(summary % (CONTEXT, PRECISION, fit_fields.get('skipped_steps', 'n/a'), fit_fields.get('last_loss'),
                 fit_peak / 2**30, fit['seconds']))
os.remove(fit_ckpt)
"""),
    ("markdown", "t19-resume", r"""
## 6. Resume gate

Runs 2 steps with `--max-run-steps 2`, then resumes with `--resume` to `RESUME_CHECK_STEPS` on the same `--steps` horizon. The checkpoint is written to Drive, so this also checks Drive read-back. The check confirms the resumed run completes; it does not compare losses bit for bit.
"""),
    ("code", "c20-resume", r"""
res_ckpt = DRIVE_RESULTS + '/checkpoints/resume-check-' + PRECISION + '.pt'
os.makedirs(os.path.dirname(res_ckpt), exist_ok=True)
if os.path.exists(res_ckpt):
    os.remove(res_ckpt)
common = ['--manifest', MANIFEST, '--checkpoint', res_ckpt, '--steps', str(RESUME_CHECK_STEPS),
          '--precision', PRECISION]
first = run_trainer(common + ['--max-run-steps', '2'], 'resume-first.log')
assert first['returncode'] == 0 and first['fields'].get('stop_reason') == 'run_cap', ('capped run failed', first['fields'])
resumed = run_trainer(common + ['--resume'], 'resume-second.log')
assert resumed['returncode'] == 0, 'resume failed with exit code %d; read the log above' % resumed['returncode']
assert resumed['fields'].get('stop_reason') == 'planned_steps', resumed['fields']
assert resumed['fields'].get('step') == '%d/%d' % (RESUME_CHECK_STEPS, RESUME_CHECK_STEPS), resumed['fields']
print('RESUME GATE PASSED: capped at step 2, resumed to step %d from the Drive checkpoint' % RESUME_CHECK_STEPS)
os.remove(res_ckpt)
"""),
    ("markdown", "t21-train", r"""
## 7. Training stretch (resumable from Drive)

Trains `STEPS` optimizer steps in chunks of `CHUNK_STEPS`. Each chunk is a separate trainer process ending with a checkpoint on Drive (the trainer writes atomically). If Colab disconnects, re-run this cell after sections 0 and 0b: it resumes from the last saved checkpoint. A progress file on Drive keeps token accounting for this session.

Tokens/s here = trained tokens divided by the wall-clock time of all chunks. That includes model build, data cursor recount, compilation and checkpoint writes, so it is not steady-state throughput.
"""),
    ("code", "c22-train", r"""
import math

os.makedirs(os.path.dirname(TRAIN_CKPT), exist_ok=True)
PROGRESS = TRAIN_CKPT + '.progress.json'
if os.path.exists(TRAIN_CKPT) and not os.path.exists(PROGRESS):
    raise RuntimeError('checkpoint without a progress file: token accounting would be wrong; inspect Drive first')

def read_progress():
    if not os.path.exists(PROGRESS):
        return 0
    with open(PROGRESS, encoding='utf-8') as progress_file:
        return json.load(progress_file)['trained_tokens']

train_summary = {'steps': 0, 'trained_tokens': 0, 'seconds': 0.0, 'peak_allocated_bytes': 0,
                 'skipped_steps': 0, 'last_loss': None, 'stop_reason': None, 'chunks': 0}
for chunk in range(math.ceil(STEPS / CHUNK_STEPS) + 2):
    before = read_progress()
    resume_flag = ['--resume'] if os.path.exists(TRAIN_CKPT) else []
    run = run_trainer(['--manifest', MANIFEST, '--checkpoint', TRAIN_CKPT, '--steps', str(STEPS),
                       '--checkpoint-every', str(CHECKPOINT_EVERY), '--max-run-steps', str(CHUNK_STEPS),
                       '--precision', PRECISION] + resume_flag, 'train-chunk-%02d.log' % chunk)
    if run['returncode'] != 0:
        raise RuntimeError('training chunk %d failed (exit %d, out of memory: %s). The last saved checkpoint '
                           'is kept on Drive; re-run this cell to resume.' % (chunk, run['returncode'], run['oom']))
    fields = run['fields']
    after = int(fields['trained_tokens'])
    with open(PROGRESS, 'w', encoding='utf-8') as progress_file:
        json.dump({'trained_tokens': after}, progress_file)
    train_summary['steps'] += int(fields['run_steps'])
    train_summary['trained_tokens'] += after - before
    train_summary['seconds'] += run['seconds']
    train_summary['peak_allocated_bytes'] = max(train_summary['peak_allocated_bytes'],
                                                int(fields.get('gpu_peak_allocated_bytes', 0)))
    train_summary['skipped_steps'] = int(fields.get('skipped_steps', 0))
    train_summary['last_loss'] = fields.get('last_loss')
    train_summary['stop_reason'] = fields.get('stop_reason')
    train_summary['chunks'] += 1
    print('chunk %d: stop_reason=%s step=%s' % (chunk, fields.get('stop_reason'), fields.get('step')))
    if fields.get('stop_reason') == 'planned_steps':
        break
    if fields.get('stop_reason') != 'run_cap':
        raise RuntimeError('training ended early: %s' % fields.get('stop_reason'))
else:
    raise RuntimeError('training did not reach planned_steps within the chunk limit')
summary = ('TRAINING DONE: steps this session %d, trained tokens this session %d, '
           'seconds %.1f, skipped_steps %d')
print(summary % (train_summary['steps'], train_summary['trained_tokens'], train_summary['seconds'],
                 train_summary['skipped_steps']))
"""),
    ("markdown", "t23-results", r"""
## 8. Results record

Writes `results.json` to Drive. Only runs after sections 3 to 7 completed. Validation loss is recorded as not measured: no evaluation script exists for the FLA checkpoint (`scripts/evaluate_data.py` reads only the 16-token local reference checkpoint).
"""),
    ("code", "c24-results", r"""
import datetime

assert 'fit_peak' in globals() and 'train_summary' in globals() and 'data_manifest_sha256' in globals(), \
    'run sections 3 to 7 first'
gpu_now = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
                         capture_output=True, text=True).stdout.strip()
versions_code = '''
import importlib.metadata as m, json, sys, torch
print(json.dumps({'python': sys.version.split()[0], 'torch': torch.__version__,
                  'cuda_build': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
                  'triton': m.version('triton'), 'flash_linear_attention': m.version('flash-linear-attention'),
                  'transformers': m.version('transformers'), 'tokenizers': m.version('tokenizers'),
                  'datasets': m.version('datasets')}))
'''
versions = subprocess.run([sys.executable, '-c', versions_code], cwd=PROJECT, env=ENV, capture_output=True, text=True)
assert versions.returncode == 0, versions.stderr[-1000:]
with open(CONFIG, 'rb') as config_file:
    config_sha256 = hashlib.sha256(config_file.read()).hexdigest()
acquisition_path = os.path.join(ACQUIRED_DIR, 'acquisition_manifest.json')
acquisition_counts = None
if os.path.isfile(acquisition_path):
    with open(acquisition_path, encoding='utf-8') as acquisition_file:
        acquisition_counts = json.load(acquisition_file)['counts']
train_seconds = train_summary['seconds']
results = {
    'recorded_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'environment': json.loads(versions.stdout),
    'gpu_inspection': gpu_now,
    'precision': PRECISION,
    'config': CONFIG_NAME,
    'config_sha256': config_sha256,
    'embedded_code_sha256': EMBEDDED_CODE_SHA256,
    'data': {
        'repo': DATA_REPO, 'config': DATA_CONFIG, 'revision': DATA_REVISION, 'license': DATA_LICENSE,
        'from_drive_cache': DATA_FROM_CACHE, 'prepared_manifest_sha256': data_manifest_sha256,
        'acquisition_counts': acquisition_counts,
    },
    'tokenizer': {'name': TOKENIZER_NAME, 'revision': TOKENIZER_REVISION},
    'fit_peak_allocated_bytes': fit_peak,
    'train': dict(train_summary,
                  tokens_per_second_including_setup_and_checkpoints=(
                      train_summary['trained_tokens'] / train_seconds if train_seconds else None)),
    'gates_passed': ['code', 'version', 'tokenizer', 'data', 'fla_tests', 'fit', 'resume', 'train'],
    'validation_loss': None,
    'validation_note': 'Not measured: no evaluation script exists for the FLA checkpoint.',
    'checkpoint_drive_path': TRAIN_CKPT,
}
with open(DRIVE_RESULTS + '/results.json', 'w', encoding='utf-8') as results_file:
    json.dump(results, results_file, indent=2)
print(json.dumps(results, indent=2))
"""),
]


def render_notebook(root=ROOT):
    """Return (notebook text, code zip bytes) for the project at ``root``."""
    zip_bytes = build_code_zip(root)
    substitutions = {
        "@@ZIP_SHA256@@": hashlib.sha256(zip_bytes).hexdigest(),
        "@@ZIP_B64@@": _base64_block(zip_bytes),
        "@@ZIP_BYTES@@": str(len(zip_bytes)),
    }
    cells = []
    for kind, cell_id, text in CELLS:
        source = text.strip("\n")
        for placeholder, value in substitutions.items():
            source = source.replace(placeholder, value)
        cell = {"cell_type": kind, "id": cell_id, "metadata": {}, "source": (source + "\n").splitlines(keepends=True)}
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)
    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"name": "rondo_colab_t4.ipynb", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(notebook, indent=1, sort_keys=True, ensure_ascii=False) + "\n", zip_bytes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    text, zip_bytes = render_notebook(ROOT)
    size = len(text.encode("utf-8"))
    if size > NOTEBOOK_BYTE_LIMIT:
        raise SystemExit(f"notebook is {size} bytes, above the {NOTEBOOK_BYTE_LIMIT} byte limit")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    print(f"notebook={args.output.resolve()} bytes={size} cells={len(CELLS)}")
    print(f"embedded_code_zip bytes={len(zip_bytes)} files={len(code_files(ROOT))}")
    print(f"embedded_code_sha256={hashlib.sha256(zip_bytes).hexdigest()}")


if __name__ == "__main__":
    main()
