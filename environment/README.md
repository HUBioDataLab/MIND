# Environment

This directory pins the software environment of MIND.

| File | Purpose |
|---|---|
| `lock.txt` | Exact version of every package the code needs (direct and transitive, plus `pytest`). The reference that `tools/env_check.py` compares against. |
| `environment.yml` | The same package set as a conda environment description (Python 3.11, all packages installed through pip). FlashAttention 2 is a separate step, see below. |
| `../requirements.txt` | Direct requirements only. Equal to the lock except for six packages (`pytorch-lightning`, `transformers`, `huggingface-hub`, `tokenizers`, `biopython`, `requests`), whose pins are patched releases newer than the lock. |

## Assumptions

- Linux, x86_64, Python 3.11 (`rdkit-pypi` and the FlashAttention wheel below are built for
  CPython 3.11).
- An NVIDIA GPU of Ampere generation or newer for training (FlashAttention 2 and bf16). The
  CPU-only unit tests and `make env-check` need no GPU.
- An NVIDIA driver that supports CUDA 12.8 (driver 570 or newer on Linux). The CUDA runtime
  libraries come from the `nvidia-*-cu12` wheels pinned in the lock; no system CUDA toolkit is
  needed unless FlashAttention is built from source (then `nvcc` 12.8 and a C++ compiler are
  required).
- Network access to PyPI, `download.pytorch.org` and `data.pyg.org` while creating the
  environment.

## Create the environment

```bash
# 1. Conda environment with Python 3.11 and pip
conda create -n mind python=3.11 pip -y
conda activate mind

# 2. PyTorch, then FlashAttention 2: the wheel is built for torch 2.7, CUDA 12 and the cxx11 ABI
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.0.post2/flash_attn-2.8.0.post2%2Bcu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"

# 3. Every other package at its locked version
pip install -r environment/lock.txt
```

`conda env create -f environment/environment.yml` creates the same environment without
FlashAttention; run step 2 (the `pip install` of the wheel) inside it afterwards.

The wheel file name encodes the build it matches. The lock header records the sha256 of the
wheel that was used for the pinned environment; compare it with `sha256sum` on the downloaded
file. If no matching wheel is available (other Python, torch or CUDA version), build from
source against the installed torch:

```bash
pip install ninja
pip install flash-attn==2.8.0.post2 --no-build-isolation
```

The source build takes a long time and needs `nvcc` 12.8 on `PATH`.

PyG compiled extensions (`torch_scatter`, `torch_sparse`, `torch_cluster`, `pyg-lib`) are
published per torch and CUDA build; the lock points at the matching wheel index
(`torch-2.7.0+cu128`). Another torch or CUDA version needs a different index and different
pins.

## Verify

```bash
# Packages, versions and third-party imports against the lock (CPU, read-only)
make env-check
python tools/env_check.py --import-check   # also imports every module (catches binary mismatches)

# CUDA build of torch and the visible architectures (on a GPU machine)
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_arch_list())"

# Unit tests
make test-unit
```

`tools/env_check.py` exit codes: `0` no findings (or `--warn`), `1` findings in strict mode
(the default), `2` unreadable lock, missing scan root or invalid arguments. It reports locked packages that are
missing or installed at another version, third-party modules imported at module level by the
repository that are missing or belong to a distribution absent from the lock, and a Python
minor version that differs from the lock header. Imports inside functions and optional
`try`/`except ImportError` imports are not reported; the lock still contains their packages.
In a Git work tree only the tracked files are scanned, so untracked local scripts are ignored;
in an exported tree without Git metadata (`git archive`) every `.py` file is scanned except
hidden and local output directories. Import classification treats every module or package name found in the directory of a
scanned file, or in a parent directory up to the scan root, as local, whether or not it is tracked; an untracked
sibling file can therefore change how an import is classified. Optional imports are not verified.

`bitsandbytes` prints a notice that it was compiled without GPU support when no GPU is
visible; this is expected on a CPU-only machine and is not a mismatch.

## Updating the lock

After changing the working environment, regenerate `lock.txt` and `environment.yml` together
(same set, same versions), keep `requirements.txt` consistent with the direct pins, and run
`make env-check` and `make test-unit`. `tests/test_env_check.py` checks that the three files
agree.
