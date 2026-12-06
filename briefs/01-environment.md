# Brief 01: environment and GPU fine-tuning smoke test

Run this in one fresh session. Stop when the report is written; do not start any later work.

## Goal

Show that LoRA fine-tuning of the chosen vision-language model runs on this machine's GPU, and download the public handwriting datasets.

## Machine facts (measured 2026-12-06)

- AMD Radeon RX 9070 XT, 15.8 GB, under WSL2 (Ubuntu 24.04) with ROCm 7.2.1.
- PyTorch `2.9.1+rocm7.2.1` sees the GPU and supports bf16. A small conv + transformer training loop ran on it.
- The wheels are in the home directory: `~/torch-2.9.1+rocm7.2.1.lw.gitff65f5bc-cp312-cp312-linux_x86_64.whl` and `~/triton-3.5.1+rocm7.2.1.gita272dfa8-cp312-cp312-linux_x86_64.whl`.
- WSL has 8 CPU threads and 23 GB of RAM.
- The Windows drive is not mounted and Windows programs are not on the path.

## Rules

- `~/lab/venv721` belongs to another project. Do not install into it or change it.
- Create `.venv` in this repo (Python 3.12) and install torch and triton from the two local wheels.
- pip must never replace that torch build. After every install, check that `torch.__version__` still contains `rocm7.2.1`; if it does not, reinstall from the wheel and install the offending package with `--no-deps`.
- If torchvision is needed, use AMD's wheel built for ROCm 7.2.1 and this torch version, installed with `--no-deps`. If none exists, go without it and use the slow image processors.
- Install only what the tasks need. No bitsandbytes and no flash-attn.
- Take model loading code, minimum library versions, and license terms from the model's own card. Do not guess them.
- Keep everything under this repo. `data/`, `models/`, and `runs/` are ignored by git and must stay uncommitted.
- Keep machine paths and usernames out of committed files.

## Tasks

1. **Environment.** Build `.venv` as above. Write the installed versions to `requirements.txt` (list the two local wheels by file name, not by path).

2. **Smoke test.** Write `scripts/smoke_finetune.py`:
   - Load `Qwen/Qwen3.5-2B` in bf16 on the GPU. Freeze the vision tower. Attach a LoRA (rank 16) to the language model's attention projections.
   - The model card says its Gated DeltaNet layers use fast kernels (`flash-linear-attention`, `causal-conv1d`) and fall back silently to slower, more memory-hungry operations without them. Try to install them for this GPU, spend no more than 20 minutes on it, and record which path the run used.
   - Make a toy task in code: 64 training images of random digit strings rendered with PIL at about 1024 by 448 pixels, each with the target `{"text": "<digits>"}`, and 8 held-out images.
   - Train 50 steps at batch size 1 or 2, then generate on the 8 held-out images.
   - Record the loss at steps 1, 25, and 50, peak GPU memory, seconds per training step, generation tokens per second, how many of the 8 outputs parse as JSON and match, and every ROCm or MIOpen warning.
   - It passes if all 50 steps finish without error, the loss falls, peak GPU memory stays under 14 GB, and generation works.
   - If plain PEFT fails for a reason specific to this GPU stack, try AMD's documented Unsloth route for Radeon under WSL once. If that fails too, try `Qwen/Qwen3-VL-2B-Instruct` once. Record the error text of each failed attempt and stop there.

3. **Datasets.** While the smoke test runs, download into `data/raw/` from each dataset's official source: NIST Special Database 19, the CVL database, CVL Digit Strings, and GNHK. Read each license page first. IAM needs a registration; skip it and say so. Write `datasets.md` with one row per dataset: name, official URL, license as stated on its page, download size, and SHA-256 of each archive.

## Output

Write `reports/01-environment.md` once, when everything above is finished:

- Pass or fail for the smoke test, with the recorded numbers.
- The exact library versions that worked.
- Anything that had to be worked around.
- Questions for the project owner, in plain language, only if a decision is needed.

Commit `requirements.txt`, `scripts/smoke_finetune.py`, `datasets.md`, and `reports/01-environment.md` to `main` and push. Then stop.
