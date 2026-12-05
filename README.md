# Jabarti-Neo
Reimagining the Jabarti bilingual LLM from scratch—bridging foundational autoregressive modeling with modern LLM advancements in PyTorch

---

## 1. Prerequisites

- **Python 3.10+** (the project is developed on Python 3.14)
- **[uv](https://docs.astral.sh/uv/)**, the recommended package and environment manager
- **Git**

Install `uv` if you don't have it yet:

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Check that it works:

```bash
uv --version
```

---

## 2. Clone the repository

```bash
git clone <repo-url> Jabarti-Neo
cd Jabarti-Neo
```

All commands below are run from the repository root (the folder that contains `pyproject.toml`).

---

## 3. Create and activate the virtual environment

### Option A: uv (recommended)

```bash
# Create .venv in the project root (uv downloads Python 3.14 if you don't have it)
uv venv --python 3.14

# Install the project and all dependencies listed in pyproject.toml
uv sync
```

Activate the environment:

```powershell
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

```bash
# Windows (Git Bash)
source .venv/Scripts/activate

# macOS / Linux
source .venv/bin/activate
```

> If PowerShell blocks the activation script, run this once:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

> You don't have to activate the environment if you use `uv run`: for example,
> `uv run python scripts/ch03-build-tokenizer/01_clean_corpus.py` always runs inside `.venv`.

### Option B: plain pip

```bash
python -m venv .venv
# activate it (see the commands above), then:
python -m pip install --upgrade pip
pip install -e .
```

Deactivate the environment at any time with:

```bash
deactivate
```

---

## 4. Adding or removing libraries

Dependencies are declared in `pyproject.toml` under `[project].dependencies`.
**Always add libraries through the commands below** so that `pyproject.toml` stays the single source of truth.

### With uv

```bash
# Add a library (updates pyproject.toml and uv.lock, then installs it)
uv add numpy

# Add with a version constraint
uv add "transformers>=4.40"

# Add a development-only tool (linters, notebooks, ...)
uv add --dev ruff jupyter

# Remove a library
uv remove numpy

# Re-sync .venv after pulling changes from teammates
uv sync
```

### With pip

1. Add the library to `dependencies` in `pyproject.toml`, for example:
   ```toml
   dependencies = [
       ...
       "numpy>=1.26",
   ]
   ```
2. Reinstall the project:
   ```bash
   pip install -e .
   ```

> **PyTorch with GPU (CUDA):** the default `torch` wheel may be CPU-only on Windows.
> For a CUDA build, install it from the PyTorch index, for example:
> ```bash
> uv pip install torch --index-url https://download.pytorch.org/whl/cu124
> ```
> Pick the right CUDA version for your machine at https://pytorch.org/get-started/locally/.

---

## 5. Downloading the dataset

The corpus is the public Hugging Face dataset
[`bakrianoo/jabarti-llm-dataset`](https://huggingface.co/datasets/bakrianoo/jabarti-llm-dataset).
You don't need to download it by hand: `01_clean_corpus.py` fetches these files with `huggingface_hub`:

| Split          | File in the dataset repo                          |
|----------------|---------------------------------------------------|
| `phase1_train` | `pretrain/phase1_train-00000-of-00001.parquet`    |
| `phase1_eval`  | `pretrain/phase1_eval-00000-of-00001.parquet`     |
| `phase2_train` | `pretrain/phase2_train-00000-of-00001.parquet`    |
| `phase2_eval`  | `pretrain/phase2_eval-00000-of-00001.parquet`     |
| `ft_train`     | `finetune/train-00000-of-00001.parquet`           |
| `ft_eval`      | `finetune/eval-00000-of-00001.parquet`            |

Downloads are cached in `~/.cache/huggingface/hub`, so running the script again doesn't download the files again.

Optional: log in to Hugging Face for faster downloads and higher rate limits:

```bash
hf auth login
```

Optional: download the whole dataset manually with the CLI:

```bash
hf download bakrianoo/jabarti-llm-dataset --repo-type dataset --local-dir data/jabarti
```

To store the cache somewhere else (for example, on a bigger drive), set `HF_HOME` before running the scripts:

```powershell
$env:HF_HOME = "D:\hf_cache"      # PowerShell
```
```bash
export HF_HOME=/path/to/hf_cache  # bash
```

---

## 6. Running the pipeline (Chapter 3: tokenizer)

Run the scripts in order from the repository root, with the venv active (or prefix each one with `uv run`):

```bash
# Step 1: download, filter, and clean the corpus
#   writes scripts/ch03-build-tokenizer/output/*_filtered.parquet and *_clean.parquet
python scripts/ch03-build-tokenizer/01_clean_corpus.py

# Step 2: train the bilingual (Arabic + English) BPE tokenizer
#   reads output/phase1_train_clean.parquet and output/phase2_train_clean.parquet
#   writes scripts/ch03-build-tokenizer/tokenizer.json
python scripts/ch03-build-tokenizer/02_build_tokenizer.py
```

---

## 7. Project layout

```
Jabarti-Neo/
├── pyproject.toml                 # project metadata + dependencies
├── scripts/
│   └── ch03-build-tokenizer/
│       ├── cleaning.py            # shared text cleaning / normalization
│       ├── 01_clean_corpus.py     # download + filter + clean the dataset
│       ├── 02_build_tokenizer.py  # train the BPE tokenizer
│       └── output/                # generated parquet files
└── .venv/                         # local virtual environment (not committed)
```

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'cleaning'` | Run the script by its path (`python scripts/ch03-build-tokenizer/01_clean_corpus.py`) so its own folder is on the import path. |
| `ModuleNotFoundError` for a third-party library | The venv isn't active, or dependencies aren't installed. Activate `.venv` and run `uv sync` (or `pip install -e .`). |
| PowerShell won't run `Activate.ps1` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Hugging Face download is slow or rate-limited | `hf auth login` |
| Wrong Python version in the venv | Delete `.venv` and recreate it: `uv venv --python 3.14`, then `uv sync`. |
