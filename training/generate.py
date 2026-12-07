"""Greedy generation on the development and probe checks (GPU).

    HSA_ENABLE_DXG_DETECTION=1 python -m training.generate --model qwen3.5-2b --set development --prompts full
    HSA_ENABLE_DXG_DETECTION=1 python -m training.generate --model qwen3-vl-2b --base --set development --prompts full --subset one-per-unit

Without --base the adapter from models/05/<model>/adapter is loaded. --prompts split reads each
check twice, with the figures-only and the words-only prompt. Writes one JSON line per check and
prompt to runs/05/generate/<model>[-base]/<set>-<prompts>[-<subset>].jsonl.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from training import examples, images, sets
from training.model import MODELS, REPO, check_gpu, load_model, load_processor, pad_id

MAX_NEW_TOKENS = {"full": 400, "amount_numeric": 64, "amount_written": 96}


def subset(rows, name):
    if name == "all":
        return rows
    if name == "one-per-unit":
        return sets.one_per_unit(rows)
    if name.startswith("first"):
        return rows[: int(name.removeprefix("first"))]
    raise ValueError(name)


def generator(model, processor, gen_config):
    tok = processor.tokenizer

    def run(labels, prompt_text, max_new_tokens):
        # Timed from loading the images to the decoded text.
        t0 = time.perf_counter()
        prompts = [examples.chat_prompt(processor, prompt_text)] * len(labels)
        imgs = [images.load(r["image"]) for r in labels]
        enc = processor(text=prompts, images=imgs, padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, generation_config=gen_config, max_new_tokens=max_new_tokens)
        new = out[:, enc["input_ids"].shape[1]:].tolist()
        texts = []
        for ids in new:
            n = next((i + 1 for i, t in enumerate(ids) if t in gen_config.eos_token_id), len(ids))
            cut_off = ids[n - 1] not in gen_config.eos_token_id
            texts.append((tok.decode(ids[:n], skip_special_tokens=True).strip(), n, cut_off))
        return texts, time.perf_counter() - t0

    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--base", action="store_true", help="the untrained model, without the adapter")
    ap.add_argument("--set", choices=("development", "probes"), required=True)
    ap.add_argument("--prompts", choices=("full", "split"), required=True)
    ap.add_argument("--subset", default="all", help="all, one-per-unit or firstN")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", help="output file (default under runs/05/generate/)")
    args = ap.parse_args()

    check_gpu()
    from transformers import GenerationConfig

    name = MODELS[args.model]
    processor = load_processor(name)
    processor.tokenizer.padding_side = "left"
    model, watch = load_model(name)
    if not args.base:
        import peft

        model = peft.PeftModel.from_pretrained(model, REPO / "models" / "05" / args.model / "adapter")
    model.eval()
    tok = processor.tokenizer
    gen_config = GenerationConfig(
        do_sample=False, num_beams=1, eos_token_id=[tok.convert_tokens_to_ids(examples.END), tok.eos_token_id],
        pad_token_id=pad_id(processor), use_cache=True,
    )
    gen_config.eos_token_id = sorted(set(gen_config.eos_token_id))

    prompts = examples.load_prompts()
    rows = subset(sets.load(args.set), args.subset)
    modes = ["full"] if args.prompts == "full" else ["amount_numeric", "amount_written"]
    tag = args.model + ("-base" if args.base else "")
    suffix = "" if args.subset == "all" else f"-{args.subset}"
    out = Path(args.out) if args.out else REPO / "runs" / "05" / "generate" / tag / f"{args.set}-{args.prompts}{suffix}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    run = generator(model, processor, gen_config)

    torch.cuda.reset_peak_memory_stats()
    t_all = time.perf_counter()
    with open(out, "w") as f:
        for mode in modes:
            for i in range(0, len(rows), args.batch_size):
                batch = rows[i: i + args.batch_size]
                texts, seconds = run(batch, prompts[mode], MAX_NEW_TOKENS[mode])
                for r, (text, n_tokens, cut) in zip(batch, texts):
                    f.write(json.dumps({
                        "id": r["id"], "mode": mode, "output": text, "tokens": n_tokens, "cut_off": cut,
                        "seconds": seconds / len(batch), "batch_size": len(batch),
                    }) + "\n")
                f.flush()
                print(f"{mode} {i + len(batch)}/{len(rows)} {seconds / len(batch):.2f}s per check", flush=True)
    summary = {
        "model": name, "adapter": not args.base, "set": args.set, "prompts": args.prompts, "subset": args.subset,
        "checks": len(rows), "batch_size": args.batch_size, "seconds_total": time.perf_counter() - t_all,
        "peak_gb": torch.cuda.max_memory_allocated() / 1e9, "kernel_fallbacks": watch.messages,
        "max_new_tokens": {m: MAX_NEW_TOKENS[m] for m in modes},
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
