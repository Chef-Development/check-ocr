"""GPU smoke test: LoRA fine-tune a small vision-language model on a toy digit-reading task.

Usage:
    python scripts/smoke_finetune.py [--model Qwen/Qwen3.5-2B] [--steps 50] [--batch-size 2]

Writes results to runs/smoke/<model-name>/results.json and prints a summary.
The test passes if all steps finish, the loss falls, peak GPU memory stays under 14 GB,
and generation works. It also times generation of exactly 150 new tokens (batch of 1,
cache on), about the length of one check's output.

On WSL2, set HSA_ENABLE_DXG_DETECTION=1 or torch will not see the GPU.
"""

import argparse
import json
import os
import random
import re
import sys
import time
import traceback
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(REPO / "models" / "hf"))

import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

PROMPT = "Read the digits in the image. Answer with JSON only, in the form {\"text\": \"<digits>\"}."
IMG_W, IMG_H = 1024, 448
PEAK_MEM_LIMIT_GB = 14.0
LONG_GEN_TOKENS = 150  # about one check's output
LONG_GEN_RUNS = 3
GPU_WARNING_PATTERN = re.compile(r"rocm|miopen|hip|amdgpu|hsa|triton", re.I)


def make_image(digits: str, rng: random.Random) -> Image.Image:
    img = Image.new("RGB", (IMG_W, IMG_H), (rng.randint(225, 255),) * 3)
    draw = ImageDraw.Draw(img)
    for _ in range(rng.randint(3, 8)):  # background scribbles
        xy = [rng.randint(0, IMG_W) for _ in range(2)] + [rng.randint(0, IMG_W) for _ in range(2)]
        xy = [xy[0], rng.randint(0, IMG_H), xy[2], rng.randint(0, IMG_H)]
        draw.line(xy, fill=(rng.randint(170, 220),) * 3, width=rng.randint(1, 3))
    size = rng.randint(150, 200)
    font = ImageFont.load_default(size=size)
    box = draw.textbbox((0, 0), digits, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    if tw > IMG_W - 40:  # shrink to fit
        font = ImageFont.load_default(size=int(size * (IMG_W - 40) / tw))
        box = draw.textbbox((0, 0), digits, font=font)
        tw, th = box[2] - box[0], box[3] - box[1]
    x = rng.randint(20, max(20, IMG_W - tw - 20)) - box[0]
    y = rng.randint(20, max(20, IMG_H - th - 20)) - box[1]
    ink = rng.randint(0, 60)
    draw.text((x, y), digits, font=font, fill=(ink, ink, ink + rng.randint(0, 40)))
    return img


def make_dataset(n: int, seed: int):
    rng = random.Random(seed)
    items = []
    for _ in range(n):
        digits = "".join(rng.choice("0123456789") for _ in range(rng.randint(6, 9)))
        items.append((make_image(digits, rng), digits))
    return items


def build_prompt(processor, image):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def encode_train(processor, image, digits, device):
    prompt = build_prompt(processor, image)
    answer = json.dumps({"text": digits}) + "<|im_end|>\n"
    full = processor(text=[prompt + answer], images=[image], return_tensors="pt")
    prompt_len = processor(text=[prompt], images=[image], return_tensors="pt")["input_ids"].shape[1]
    labels = full["input_ids"].clone()
    labels[:, :prompt_len] = -100
    full["labels"] = labels
    return full


def collate(encodings, pad_id):
    """Right-pad a list of single-example encodings into one batch."""
    max_len = max(e["input_ids"].shape[1] for e in encodings)
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    has_mm = "mm_token_type_ids" in encodings[0]  # needed for multimodal RoPE
    if has_mm:
        batch["mm_token_type_ids"] = []
    for e in encodings:
        pad = max_len - e["input_ids"].shape[1]
        batch["input_ids"].append(torch.nn.functional.pad(e["input_ids"], (0, pad), value=pad_id))
        batch["attention_mask"].append(torch.nn.functional.pad(e["attention_mask"], (0, pad), value=0))
        batch["labels"].append(torch.nn.functional.pad(e["labels"], (0, pad), value=-100))
        if has_mm:
            batch["mm_token_type_ids"].append(torch.nn.functional.pad(e["mm_token_type_ids"], (0, pad), value=0))
    out = {k: torch.cat(v, 0) for k, v in batch.items()}
    out["pixel_values"] = torch.cat([e["pixel_values"] for e in encodings], 0)
    out["image_grid_thw"] = torch.cat([e["image_grid_thw"] for e in encodings], 0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-suffix", default="", help="appended to the output folder name")
    args = ap.parse_args()

    caught = []
    _orig_showwarning = warnings.showwarning

    def _record(message, category, filename, lineno, file=None, line=None):
        caught.append(f"{category.__name__}: {message}")
        _orig_showwarning(message, category, filename, lineno, file, line)

    warnings.showwarning = _record
    warnings.simplefilter("always")

    out_dir = REPO / "runs" / "smoke" / (args.model.replace("/", "__") + args.run_suffix)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"model": args.model, "versions": {}, "status": "error"}

    try:
        import peft
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor

        result["versions"] = {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "python": sys.version.split()[0],
        }
        assert torch.cuda.is_available(), "no GPU visible to torch"
        device = torch.device("cuda")
        torch.manual_seed(args.seed)
        torch.cuda.reset_peak_memory_stats()

        processor = AutoProcessor.from_pretrained(args.model)
        # use_kernels=False: transformers would otherwise download prebuilt kernel binaries from the Hub.
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=torch.bfloat16, use_kernels=False
        ).to(device)
        tok = processor.tokenizer
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

        # Freeze everything, then attach LoRA to the language model's attention projections only.
        for p in model.parameters():
            p.requires_grad = False
        lora_cfg = peft.LoraConfig(
            r=args.rank,
            lora_alpha=2 * args.rank,
            lora_dropout=0.0,
            target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)",
        )
        model = peft.get_peft_model(model, lora_cfg)
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in model.parameters())
        result["trainable_params"] = n_train
        result["total_params"] = n_all
        assert not any(
            p.requires_grad for n, p in model.named_parameters() if ".visual." in n
        ), "vision tower is not frozen"
        print(f"trainable params: {n_train:,} of {n_all:,}")

        train = make_dataset(64, seed=1)
        held_out = make_dataset(8, seed=2)
        train[0][0].save(out_dir / "example_train.png")
        encodings = [encode_train(processor, im, d, device) for im, d in train]
        result["image_tokens_per_example"] = int(
            (encodings[0]["input_ids"] == model.config.image_token_id).sum()
        )
        result["sequence_length"] = int(encodings[0]["input_ids"].shape[1])

        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        model.train()
        losses, step_times = [], []
        order = list(range(len(encodings)))
        random.Random(args.seed).shuffle(order)
        for step in range(1, args.steps + 1):
            idx = [order[((step - 1) * args.batch_size + k) % len(order)] for k in range(args.batch_size)]
            batch = collate([encodings[i] for i in idx], pad_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            step_times.append(time.perf_counter() - t0)
            losses.append(out.loss.item())
            if step in (1, 25, args.steps) or step % 10 == 0:
                print(f"step {step:3d} loss {losses[-1]:.4f} {step_times[-1]:.2f}s")
        result["loss_step_1"] = losses[0]
        result["loss_step_25"] = losses[min(24, len(losses) - 1)]
        result["loss_step_last"] = losses[-1]
        result["loss_all"] = losses
        # skip the first step (kernel compilation / warmup) when averaging
        timed = step_times[1:] or step_times
        result["sec_per_step"] = sum(timed) / len(timed)
        result["sec_first_step"] = step_times[0]
        result["peak_mem_gb_training"] = torch.cuda.max_memory_allocated() / 1e9

        # Generation on held-out images.
        model.eval()
        n_ok, n_json, total_tokens, total_time = 0, 0, 0, 0.0
        samples = []
        for image, digits in held_out:
            prompt = build_prompt(processor, image)
            inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=40, do_sample=False)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            new = gen[0, inputs["input_ids"].shape[1]:]
            text = tok.decode(new, skip_special_tokens=True).strip()
            total_tokens += len(new)
            total_time += dt
            parsed, match = None, False
            try:
                parsed = json.loads(text)
                n_json += 1
                match = isinstance(parsed, dict) and parsed.get("text") == digits
            except json.JSONDecodeError:
                pass
            n_ok += match
            samples.append({"target": digits, "output": text, "parses": parsed is not None, "match": match})
            print(f"  target {digits!r:14} -> {text!r}")
        result["generation"] = {
            "tokens_per_sec": total_tokens / total_time,
            "tokens": total_tokens,
            "json_parses": n_json,
            "exact_match": n_ok,
            "of": len(held_out),
            "samples": samples,
        }
        # Fixed-length generation: exactly LONG_GEN_TOKENS new tokens, batch of 1, KV cache on.
        # About the length of one check's output. EOS is suppressed until the length is reached.
        runs = []
        for image, _ in held_out[:LONG_GEN_RUNS]:
            prompt = build_prompt(processor, image)
            inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                gen = model.generate(
                    **inputs,
                    min_new_tokens=LONG_GEN_TOKENS,
                    max_new_tokens=LONG_GEN_TOKENS,
                    do_sample=False,
                    use_cache=True,
                )
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            n_new = int(gen.shape[1] - inputs["input_ids"].shape[1])
            assert n_new == LONG_GEN_TOKENS, f"generated {n_new} tokens, expected {LONG_GEN_TOKENS}"
            runs.append(dt)
            print(f"  {LONG_GEN_TOKENS}-token generation: {dt:.2f}s ({n_new / dt:.2f} tok/s)")
        result["generation_150"] = {
            "new_tokens": LONG_GEN_TOKENS,
            "batch_size": 1,
            "use_cache": True,
            "runs": len(runs),
            "seconds_each": runs,
            # wall time per call, including the prompt (image) prefill
            "tokens_per_sec": LONG_GEN_TOKENS * len(runs) / sum(runs),
        }
        result["peak_mem_gb_overall"] = torch.cuda.max_memory_allocated() / 1e9

        checks = {
            "all_steps_finished": len(losses) == args.steps,
            "loss_fell": losses[-1] < losses[0],
            "peak_mem_under_14gb": result["peak_mem_gb_overall"] < PEAK_MEM_LIMIT_GB,
            "generation_works": total_tokens > 0,
        }
        result["checks"] = checks
        result["status"] = "pass" if all(checks.values()) else "fail"
    except Exception:
        result["error"] = traceback.format_exc()
        print(result["error"], file=sys.stderr)

    result["warnings"] = caught
    result["gpu_stack_warnings"] = [w for w in caught if GPU_WARNING_PATTERN.search(w)]
    (out_dir / "results.json").write_text(json.dumps(result, indent=2))
    summary = {k: v for k, v in result.items() if k not in ("loss_all", "generation", "warnings")}
    print(json.dumps(summary, indent=2))
    if "generation" in result:
        g = result["generation"]
        print(f"generation: {g['tokens_per_sec']:.1f} tok/s, json {g['json_parses']}/{g['of']}, match {g['exact_match']}/{g['of']}")
    if "generation_150" in result:
        print(f"150-token generation (batch 1, cache on): {result['generation_150']['tokens_per_sec']:.2f} tok/s")
    sys.exit(0 if result["status"] == "pass" else 1)


if __name__ == "__main__":
    main()
