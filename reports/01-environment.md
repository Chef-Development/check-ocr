# Report 01: environment and GPU fine-tuning smoke test

## Result

- **Smoke test: PASS** on `Qwen/Qwen3.5-2B`. The fallback model (`Qwen3-VL-4B-Instruct`) was not needed.
- **Datasets: NIST SD19 and CVL downloaded. GNHK could not be downloaded** from its official source. IAM was skipped (registration needed).

## Smoke test numbers

Run: `python scripts/smoke_finetune.py`. LoRA rank 16 (alpha 32) on `q_proj`, `k_proj`, `v_proj`, `o_proj` of the language model, vision tower frozen, bf16, batch size 2, 50 steps, learning rate 2e-4, AdamW. 64 training images and 8 held-out images (1024 x 448 px, 6 to 9 random digits). The target is `{"text": "<digits>"}`. Each image becomes 448 image tokens; a full example is 498 tokens.

| Measure | Value |
| --- | --- |
| Trainable parameters | 1,474,560 of 2,214,716,224 |
| Loss at step 1 / 25 / 50 | 1.055 / 1.077 / 0.140 |
| Mean loss, steps 1-5 / 21-30 / 46-50 | 0.489 / 0.406 / 0.193 |
| Peak GPU memory | 12.55 GB (limit 14 GB) |
| Seconds per training step | 2.66 mean over steps 2-50 (6.12 for step 1) |
| Generation speed | 2.4 tokens per second (batch of 1, greedy, 8 images) |
| Held-out outputs that parse as JSON | 8 of 8 |
| Held-out outputs that match the digits exactly | 4 of 8 |

Notes on reading these numbers:

- The loss at a single step is one batch of 2 and is noisy. Step 25 happened to land on a hard batch (1.08), so the means over several steps are the fairer view: the loss clearly fell.
- Exact match is 4 of 8 after only 50 steps on a toy task. The smoke test does not require it, and it says nothing about check accuracy.
- Generation is slow because the model's linear-attention layers run on a plain PyTorch fallback (see below). It will matter for evaluation time.

All four pass conditions held: 50 steps finished without error, the loss fell, peak memory stayed under 14 GB, and generation worked.

### ROCm and MIOpen warnings

- No MIOpen messages appeared.
- Two PyTorch warnings: `Using AOTriton backend for Efficient Attention forward...` and `...backward...` (from `attention.hip` and `attention_backward.hip`). They are informational; the experimental AOTriton attention path works.
- Not ROCm warnings, but worth knowing: transformers printed that `chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule` and `causal_conv1d_update` "fall back to their reference PyTorch implementation" because `flash-linear-attention` and `causal_conv1d` are not installed. This is correct but slower. I did not install them (the brief limits installs, and they may not build for ROCm). 18 of the model's 24 layers are of this kind.

Full logs are in `runs/smoke/` (not committed).

## Versions that worked

Exact list in `requirements.txt`. The main ones:

| Package | Version |
| --- | --- |
| Python | 3.12.3 |
| torch | 2.9.1+rocm7.2.1.lw.gitff65f5bc (local wheel) |
| triton | 3.5.1+rocm7.2.1.gita272dfa8 (local wheel) |
| torchvision | 0.24.0+rocm7.2.1.gitb919bd0c (AMD wheel, `--no-deps`) |
| transformers | 5.26.0 |
| peft | 0.22.0 |
| accelerate | 1.16.0 |
| pillow | 13.0.0 |

`torch.__version__` still contained `rocm7.2.1` after every install.

## Workarounds and decisions

1. **torchvision.** AMD publishes torchvision wheels for ROCm 7.2.1 at `repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1/`. The one matching torch 2.9.1 is 0.24.0. The file name there has `%2B` in place of `+`; I renamed it before installing. Installed with `--no-deps`.
2. **Model loading code.** The Qwen3.5-2B card has no `transformers` loading snippet, only serving commands. It says the latest `transformers` is required and that torchvision and pillow must be installed. The model's `config.json` names `Qwen3_5ForConditionalGeneration`, so I load it with `AutoModelForImageTextToText` and `AutoProcessor`. The card lists the license as Apache-2.0.
3. **Hub kernels disabled.** With default settings, transformers 5 tries to download prebuilt kernel binaries from the Hugging Face Hub when the model is switched to training mode. I pass `use_kernels=False` so nothing executable is fetched.
4. **`mm_token_type_ids`.** The processor returns this extra tensor, and the model refuses to run without it (it is needed for multimodal position encoding). The batch code in `scripts/smoke_finetune.py` keeps it. Later training code must do the same.
5. **Chat template.** I call the template with `enable_thinking=False` so the model answers directly.
6. **LoRA coverage.** In this model only 6 of the 24 layers have standard attention (`q/k/v/o_proj`); the other 18 use linear attention with differently named projections (`in_proj_qkv` and others). As the brief asked, the LoRA covers only the standard attention projections, so it touches 6 layers. If accuracy is poor later, widening the LoRA to the other projections and the MLPs is the first thing to try.
7. **Cleanup.** `gdown` (tried for GNHK) was installed and then removed again, with its dependencies.

## Datasets

Details and hashes are in `datasets.md`.

- **NIST SD19:** five 2nd-edition archives (3.03 GB). All pass a zip integrity test. The page states no license for the data.
- **CVL:** both archives (5.43 GB). MD5 matches the official Zenodo record. Licensed **non-commercial research only**.
- **GNHK:** not downloaded. The official page now redirects to the Goodnotes home page, the GitHub repository holds only the README, license and paper, and the two Google Drive folders linked from the page's 2023 archived copy are empty. The license (CC-BY-4.0) is clear. I did not use unofficial mirrors.
- **IAM:** skipped, registration required.

## Questions for the project owner

1. **Is this product commercial?** The CVL database may be used for non-commercial research only. If the check reader will be sold, or used inside a business, a model trained on CVL data may not be allowed. Should CVL be used only for experiments, or left out of the training data?
2. **NIST SD19 has no stated license** on its page. It is a US government release and widely used, but nothing on the page grants specific terms. Are you comfortable using it, or should someone check with NIST (data@nist.gov)?
3. **GNHK:** do you have a copy from somewhere, or should I ask the authors (the README gives a contact)? Otherwise we continue without it. NIST and CVL give digits and words but little free-form handwriting in the wild, so this is a real gap.
