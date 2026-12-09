# Kaggle setup

Tested on 8 December 2026 by running Unsloth's `Kaggle-Qwen2.5_(3B)-GRPO.ipynb` for all 250 steps (about 1.5 hours on a T4).

## Session settings

- **Settings → Accelerator → GPU T4 x2.** Not P100: vLLM and Unsloth need compute capability 7.0+.
- **Settings → Internet → On.** This needs a phone-verified Kaggle account.

## Cell 1: install (5–10 minutes)

Copied from Unsloth's notebook. It installs the versions pinned in `requirements.txt`.

```python
%%capture
import os
os.environ["UNSLOTH_VLLM_STANDBY"] = "1"
!pip install --upgrade -qqq uv
try: import numpy, PIL; _numpy = f'numpy=={numpy.__version__}'; _pil = f'pillow=={PIL.__version__}'
except: _numpy = "numpy"; _pil = "pillow"
!uv pip install -qqq --upgrade vllm==0.11.2 {_numpy} {_pil} torchvision bitsandbytes xformers unsloth
!uv pip install -qqq triton "huggingface_hub>=0.34.0" "datasets==4.3.0"
!uv pip install -qqq --no-deps --upgrade "torchao>=0.16.0,<0.18.0"
!uv pip install transformers==4.57.6
!uv pip install --no-deps trl==0.22.2
!uv pip install -qqq sqlglot wandb
```

## Cell 2: fix the broken `packaging` library (required)

The install leaves `packaging` half-upgraded, and loading the model then fails with
`ImportError: cannot import name '_adapt_possessive' from 'packaging.version'`.
Removing the broken copy makes Python fall back to the system's working `packaging 24.0`:

```python
import sys
!{sys.executable} -m pip uninstall -y packaging
!{sys.executable} -c "import packaging, packaging.version, packaging.specifiers; print('OK', packaging.__version__)"
```

It must print `OK 24.0`. Then **Run → Restart & clear cell outputs**, and continue from the cell after this one. Don't rerun cells 1–2.

## Warnings you can ignore

- Red pip "dependency conflicts" during the install.
- `bottleneck` version, PEFT "Transformers < 5.6 is deprecated", and `torchcodec` warnings when Unsloth loads.
- `Pydantic serializer warnings`, the FlashInfer / `libcuda.so` notice, and "Not an error, but …" lines from vLLM.

A real error ends in a line like `ImportError: …`, `RuntimeError: …` or `ValueError: …`, and stops the cell.

## What the test run showed

- 3B model, 8 samples per question, answers capped at 200 tokens: **about 22 seconds per step**. Our 1.5B model should be faster.
- The reward stays near 0 for the first ~100 steps, then rises. This is normal for GRPO.
- Sessions stop after 12 hours. For long runs, use **Save Version → Save & Run All (Commit)** and save checkpoints to `/kaggle/working`.

- ## T4 GPUs: use the Triton attention backend

On T4 GPUs (Kaggle), vLLM's default FlashInfer backend fails to compile
(error: `/usr/bin/ld: cannot find -lcuda`). Run this **before importing vllm**:

```python
import os
os.environ["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
```

Check the log: it should say `Using AttentionBackendEnum.TRITON_ATTN backend`.
If vLLM already crashed, restart the session first.
