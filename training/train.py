"""LoRA fine-tuning on rendered training checks (GPU).

    HSA_ENABLE_DXG_DETECTION=1 python -m training.train --model qwen3-vl-2b --passes 2

Each check gives one example per pass, on one of five tasks (examples.MODES): the full reading,
locate, or one of three crop readings, whose crops are cut in the loader's workers (crops.py).
Writes the adapter to models/<brief>/<model>/adapter (and after each pass but the last to
adapter-pass<N>), and the logs to runs/<brief>/train/<model>/; --brief defaults to 06. --units limits the run to the first N
units (default: all).
--probe-memory N runs N micro-batches of the longest examples at the given batch size, reports the
peak memory and exits without saving.
"""

import argparse
import functools
import json
import math
import random
import sys
import time

import torch

from training import crops, examples, images, lora, sets
from training.model import MODELS, REPO, check_gpu, load_model, load_processor, pad_id

BRIEF = "06"


def example_image(label, mode, seed, pass_index):
    """The picture an example shows: the whole photo, or the task's jittered crop of it."""
    image = images.load(label["image"])
    if mode not in crops.CROP_TASKS:
        return image
    rect = crops.training_rect(label, mode, crops.jitter_rng(seed, label["id"], pass_index, mode))
    return crops.cut(image, rect)


class Examples(torch.utils.data.Dataset):
    """One example per (check, prompt) pair; the processor runs in the loader's workers."""

    def __init__(self, items, processor, prompts, fields, seed):
        self.items, self.processor, self.prompts, self.fields, self.seed = items, processor, prompts, fields, seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        label, mode, pass_index = self.items[i]
        prompt = examples.chat_prompt(self.processor, self.prompts[mode])
        image = example_image(label, mode, self.seed, pass_index)
        enc = self.processor(text=[prompt], images=[image], return_tensors="pt")
        answer = examples.answer_ids(self.processor.tokenizer, examples.target(label, mode, self.fields))
        ids, labels = examples.join(enc["input_ids"][0].tolist(), answer)
        n_answer = len(answer)
        out = {
            "input_ids": torch.tensor(ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
            "pixel_values": enc["pixel_values"],
            "image_grid_thw": enc["image_grid_thw"],
        }
        if "mm_token_type_ids" in enc:
            out["mm_token_type_ids"] = torch.cat([enc["mm_token_type_ids"][0], torch.zeros(n_answer, dtype=torch.long)])
        return out


def _one_thread(_):
    torch.set_num_threads(1)


def collate(batch, pad):
    """Right-pad a list of examples into one batch."""
    n = max(len(b["input_ids"]) for b in batch)
    padded = lambda key, value: torch.stack(  # noqa: E731
        [torch.nn.functional.pad(b[key], (0, n - len(b[key])), value=value) for b in batch]
    )
    out = {
        "input_ids": padded("input_ids", pad),
        "labels": padded("labels", -100),
        "attention_mask": padded("attention_mask", 0),
        "pixel_values": torch.cat([b["pixel_values"] for b in batch]),
        "image_grid_thw": torch.cat([b["image_grid_thw"] for b in batch]),
    }
    if "mm_token_type_ids" in batch[0]:
        out["mm_token_type_ids"] = padded("mm_token_type_ids", 0)
    return out


def answer_loss(model, batch):
    """Mean cross-entropy over the answer tokens, the same loss transformers computes.

    The language-model head runs only at the positions that predict an answer token, instead of
    at all ~1,500 positions of the prompt and image (152k to 248k vocabulary logits each).
    """
    labels = batch.pop("labels")
    base = model.get_base_model()
    hidden = base.model(**batch).last_hidden_state
    target = labels[:, 1:]
    keep = target != -100
    logits = base.lm_head(hidden[:, :-1][keep])
    return torch.nn.functional.cross_entropy(logits.float(), target[keep])


def cap_memory(limit_gb=14.5, headroom_gb=0.5):
    """Keep PyTorch's allocator inside the card's free memory.

    Under WSL an allocation past the card's free memory can spill into shared system memory
    instead of failing, and the run then crawls without an error. With a cap it fails cleanly.
    """
    free, total = torch.cuda.mem_get_info()
    cap = min(limit_gb * 1e9, free - headroom_gb * 1e9)
    torch.cuda.set_per_process_memory_fraction(cap / total)
    return cap / 1e9


def lr_at(step, total, warmup, peak):
    """Linear warm-up for `warmup` steps, then cosine to zero at `total` (steps count from 1)."""
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def build_items(rows, passes, seed):
    """Each check gives one example per pass, on a seeded task; the order is shuffled per pass."""
    items = []
    for p in range(passes):
        chosen = [(r, examples.choose_mode(seed, r["id"], p, lambda m, r=r: crops.available(r, m)), p) for r in rows]
        random.Random(f"{seed}:order:{p}").shuffle(chosen)
        items += chosen
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--units", type=int, default=None, help="first N units only (default: all)")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--probe-memory", type=int, default=0, metavar="N")
    ap.add_argument("--brief", default=BRIEF, help="where the adapter and logs go (default 06)")
    args = ap.parse_args()
    s = lora.SETTINGS
    if s["effective_batch"] % args.batch_size:
        raise SystemExit("the batch size must divide the effective batch")
    accum = s["effective_batch"] // args.batch_size

    check_gpu()
    cap_gb = cap_memory()
    import peft
    import transformers

    name = MODELS[args.model]
    out_dir = REPO / "runs" / args.brief / "train" / args.model
    adapter_dir = REPO / "models" / args.brief / args.model / "adapter"
    if adapter_dir.exists() and not args.probe_memory:
        raise SystemExit(f"{adapter_dir} exists: refusing to overwrite it")
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(s["seed"])
    torch.manual_seed(s["seed"])
    processor = load_processor(name)
    model, watch = load_model(name)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad = False
    model_type = model.config.model_type
    config = peft.LoraConfig(
        r=s["rank"], lora_alpha=s["alpha"], lora_dropout=s["dropout"], target_modules=lora.target_pattern(model_type)
    )
    model = peft.get_peft_model(model, config)
    adapted = [n.removeprefix("base_model.model.") for n, m in model.named_modules() if isinstance(m, peft.tuners.lora.LoraLayer)]
    assert not any(p.requires_grad for n, p in model.named_parameters() if ".visual." in n), "vision tower is not frozen"
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora_dtype = next(p.dtype for p in model.parameters() if p.requires_grad)
    print(f"{name}: {len(adapted)} adapted modules {lora.summary(adapted)}, {trainable:,} trainable, LoRA in {lora_dtype}")

    prompts = examples.load_prompts()
    fields = examples.field_order()
    rows = sets.load("training")
    if args.units is not None:
        rows = sets.first_units(rows, args.units)
    items = build_items(rows, args.passes, s["seed"])
    tokens = [images.visual_tokens(*r["geometry"]["image_size"]) for r in rows]
    if args.probe_memory:
        # Longest examples first: full prompts on the largest images.
        full = sorted((it for it in items if it[1] == "full"), key=lambda it: -images.visual_tokens(*it[0]["geometry"]["image_size"]) - len(json.dumps(it[0]["payer_address"] or "")))
        items = full[: args.probe_memory * args.batch_size]

    data = Examples(items, processor, prompts, fields, s["seed"])
    loader = torch.utils.data.DataLoader(
        data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        collate_fn=functools.partial(collate, pad=pad_id(processor)), prefetch_factor=4 if args.workers else None,
        # Spawned, not forked: the workers run torch CPU ops, which are not fork-safe once the GPU runtime has started.
        multiprocessing_context="spawn" if args.workers else None, worker_init_fn=_one_thread,
    )
    total_steps = math.ceil(len(items) / (args.batch_size * accum))
    warmup = max(1, round(s["warmup_fraction"] * total_steps))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=s["lr"], weight_decay=s["weight_decay"])
    model.train()
    torch.cuda.reset_peak_memory_stats()

    log = open(out_dir / ("probe.jsonl" if args.probe_memory else "log.jsonl"), "w")
    micro_log = open(out_dir / ("probe_micro.jsonl" if args.probe_memory else "micro.jsonl"), "w")
    per_pass = math.ceil(len(rows) / (args.batch_size * accum)) if not args.probe_memory else None
    step, micro, losses, seq_lens = 0, 0, [], []
    t_start = time.perf_counter()
    t_step = time.perf_counter()
    step_times = []
    t_micro = time.perf_counter()
    for batch in loader:
        t_loaded = time.perf_counter()
        batch = {k: v.to("cuda") for k, v in batch.items()}
        seq_lens.append(batch["input_ids"].shape[1])
        loss = answer_loss(model, batch)
        if args.probe_memory:
            torch.cuda.synchronize()
            t_fwd = time.perf_counter()
        (loss / accum).backward()
        losses.append(loss.item())
        first = micro * args.batch_size
        micro_log.write(json.dumps({"micro": micro + 1, "tasks": [it[1] for it in items[first:first + args.batch_size]],
                                    "loss": losses[-1], "seq": seq_lens[-1]}) + "\n")
        micro += 1
        if args.probe_memory:
            now = time.perf_counter()
            print(f"  micro {micro}: seq {seq_lens[-1]}, wait {t_loaded - t_micro:.2f}s, forward {t_fwd - t_loaded:.2f}s, "
                  f"backward {now - t_fwd:.2f}s, peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
            t_micro = now
        if micro % accum and micro != len(loader):
            continue
        step += 1
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total_steps, warmup, s["lr"])
        grad_norm = torch.nn.utils.clip_grad_norm_(params, s["grad_clip"]).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        now = time.perf_counter()
        step_times.append(now - t_step)
        t_step = now
        rec = {
            "step": step, "loss": sum(losses[-accum:]) / len(losses[-accum:]), "lr": opt.param_groups[0]["lr"],
            "grad_norm": grad_norm, "seconds": step_times[-1], "elapsed": now - t_start,
            "peak_gb": torch.cuda.max_memory_allocated() / 1e9, "max_seq": max(seq_lens[-accum:]),
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step == 1 or step % 25 == 0 or step == total_steps:
            print(f"step {step}/{total_steps} loss {rec['loss']:.4f} lr {rec['lr']:.2e} {rec['seconds']:.2f}s peak {rec['peak_gb']:.2f} GB", flush=True)
        if step == 1 and watch.messages:
            raise SystemExit(f"a linear-attention kernel fell back to PyTorch: {watch.messages}")
        if per_pass and step % per_pass == 0 and step < total_steps:
            model.save_pretrained(adapter_dir.with_name(f"adapter-pass{step // per_pass}"))
            print(f"saved the adapter after pass {step // per_pass}", flush=True)

    elapsed = time.perf_counter() - t_start
    timed = step_times[1:] or step_times
    tail = [json.loads(line) for line in open(log.name)][-25:] if not args.probe_memory else []
    summary = {
        "model": name,
        "model_type": model_type,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
        "settings": {**s, "batch_size": args.batch_size, "grad_accum": accum, "passes": args.passes, "units": args.units},
        "lora_pattern": lora.target_pattern(model_type),
        "adapted_modules": lora.summary(adapted),
        "adapted_count": len(adapted),
        "lora_dtype": str(lora_dtype),
        "trainable_params": trainable,
        "checks": len(rows),
        "examples": len(items),
        "examples_by_mode": {m: sum(1 for _, x, _ in items if x == m) for m in examples.MODES},
        "visual_tokens": {"min": min(tokens), "median": sorted(tokens)[len(tokens) // 2], "max": max(tokens)},
        "max_seq_len": max(seq_lens),
        "steps": step,
        "warmup_steps": warmup,
        "seconds_total": elapsed,
        "seconds_first_step": step_times[0],
        "seconds_per_step": sum(timed) / len(timed),
        "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
        "loss_first": json.loads(open(log.name).readline())["loss"],
        "loss_final_step": losses and sum(losses[-accum:]) / len(losses[-accum:]),
        "loss_final_25_steps": tail and sum(r["loss"] for r in tail) / len(tail),
        "kernel_fallbacks": watch.messages,
        "allocator_cap_gb": cap_gb,
    }
    log.close()
    micro_log.close()
    if args.probe_memory:
        (out_dir / f"probe_bs{args.batch_size}.json").write_text(json.dumps(summary, indent=2))
    else:
        model.save_pretrained(adapter_dir)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "versions"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
