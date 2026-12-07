"""Greedy generation on the development and probe checks (GPU), in the three-step reading of brief 06.

    HSA_ENABLE_DXG_DETECTION=1 python -m training.generate --model qwen3-vl-2b --set development --modes ABC
    HSA_ENABLE_DXG_DETECTION=1 python -m training.generate --model qwen3-vl-2b --set probes --modes AB

Steps, batch by batch:
- full: the whole photo with the full prompt (mode A is this step alone);
- locate: the whole photo with the locate prompt (mode B);
- B:<crop task>: the three crops cut from the model's own boxes (mode B);
- C:<crop task>: the three crops cut from the label's boxes (mode C, development only);
- D (brief 07, the fixed reading): D:orient decides from the locate boxes whether the photo is
  upside down (reading.upside_down). A turned photo is read again from the start, D:full and
  D:locate, on the photo turned by 180 degrees. D:<crop task> then cuts the three crops from the
  upright photo, each amount crop kept clear of the model's box for the other amount
  (reading.reading_rects).
A crop is cut with crops.reading_rect and scaled with crops.cut, the rule training used. A reading
that repeats itself is stopped (reading.repeats). One JSON line per check and step goes to
runs/06/generate/<model>/<set>.jsonl; reading.merge puts the steps together when scoring.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

from training import crops, examples, images, reading, sets
from training.model import MODELS, REPO, check_gpu, load_model, load_processor, pad_id


def subset(rows, name):
    if name == "all":
        return rows
    if name == "one-per-unit":
        return sets.one_per_unit(rows)
    if name.startswith("first"):
        return rows[: int(name.removeprefix("first"))]
    raise ValueError(name)


class StopRepeats:
    """Stops each row whose answer so far ends in a repeated block, and remembers which rows it stopped."""

    def __init__(self, prompt_len, stop_ids):
        self.prompt_len, self.stop_ids, self.flagged = prompt_len, set(stop_ids), set()

    def __call__(self, input_ids, scores, **kwargs):
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for i, row in enumerate(input_ids[:, self.prompt_len:].tolist()):
            if self.stop_ids & set(row):
                continue
            if reading.repeats(row):
                done[i] = True
                self.flagged.add(i)
        return done


def generator(model, processor, gen_config, stop_ids):
    from transformers import StoppingCriteriaList

    tok = processor.tokenizer
    ends = set(stop_ids) | {gen_config.pad_token_id}   # a stopped row is padded after its last token

    def run(pictures, prompt_text, max_new_tokens):
        """Answers for a batch of PIL images with one prompt: [(text, tokens, cut_off, repeated)], seconds."""
        t0 = time.perf_counter()
        prompts = [examples.chat_prompt(processor, prompt_text)] * len(pictures)
        enc = processor(text=prompts, images=pictures, padding=True, return_tensors="pt").to("cuda")
        stop = StopRepeats(enc["input_ids"].shape[1], ends)
        with torch.no_grad():
            out = model.generate(**enc, generation_config=gen_config, max_new_tokens=max_new_tokens,
                                 stopping_criteria=StoppingCriteriaList([stop]))
        new = out[:, enc["input_ids"].shape[1]:].tolist()
        texts = []
        for i, ids in enumerate(new):
            n = next((k for k, t in enumerate(ids) if t in ends), None)
            ended = n is not None and i not in stop.flagged
            content = ids[:n] if n is not None else ids
            repeated = i in stop.flagged
            texts.append((tok.decode(content, skip_special_tokens=True).strip(), len(content) + ended,
                          not ended and not repeated, repeated))
        return texts, time.perf_counter() - t0

    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), default="qwen3-vl-2b")
    ap.add_argument("--adapter", help="adapter folder (default models/06/<model>/adapter)")
    ap.add_argument("--set", choices=("development", "probes"), required=True)
    ap.add_argument("--modes", default="ABC", help="any of A, B, C, D (A is always run: the others build on it)")
    ap.add_argument("--subset", default="all", help="all, one-per-unit or firstN")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", help="output file (default runs/06/generate/<model>/<set>.jsonl)")
    args = ap.parse_args()

    check_gpu()
    import peft
    from transformers import GenerationConfig

    name = MODELS[args.model]
    processor = load_processor(name)
    processor.tokenizer.padding_side = "left"
    model, watch = load_model(name)
    adapter = Path(args.adapter) if args.adapter else REPO / "models" / "06" / args.model / "adapter"
    model = peft.PeftModel.from_pretrained(model, adapter)
    model.eval()
    tok = processor.tokenizer
    stop_ids = sorted({tok.convert_tokens_to_ids(examples.END), tok.eos_token_id})
    gen_config = GenerationConfig(do_sample=False, num_beams=1, eos_token_id=stop_ids, pad_token_id=pad_id(processor),
                                  use_cache=True)

    prompts = examples.load_prompts()
    rows = subset(sets.load(args.set), args.subset)
    out = Path(args.out) if args.out else REPO / "runs" / "06" / "generate" / args.model / f"{args.set}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    run = generator(model, processor, gen_config, stop_ids)

    def crop_step(f, tag, batch, photos, rects, extra=None):
        """Read the three crops of each check in the batch, from the given pixel rectangles.

        extra: {check id: {locate key: dict}} added to that crop's record.
        """
        for task, (key, _) in crops.CROP_TASKS.items():
            todo = [(r, crops.cut(photos[r["id"]], rects[r["id"]][key])) for r in batch if rects[r["id"]][key] is not None]
            todo = [(r, c) for r, c in todo if c is not None]
            answered = {}
            if todo:
                texts, seconds = run([c for _, c in todo], prompts[task], reading.MAX_NEW_TOKENS[task])
                answered = {r["id"]: (t, c.size, seconds / len(todo)) for (r, c), t in zip(todo, texts)}
            for r in batch:
                rect = rects[r["id"]][key]
                rec = {"id": r["id"], "step": f"{tag}:{task}", "rect": None if rect is None else [round(v, 1) for v in rect]}
                if extra is not None:
                    rec.update(extra[r["id"]].get(key, {}))
                if r["id"] in answered:
                    (text, n, cut, rep), size, sec = answered[r["id"]]
                    rec.update(output=text, tokens=n, cut_off=cut, repeated=rep, seconds=sec, crop_size=list(size),
                               visual_tokens=images.visual_tokens(*size))
                else:
                    rec.update(output=None, seconds=0.0)
                f.write(json.dumps(rec) + "\n")

    def fixed_step(f, batch, photos, located):
        """Mode D: turn upside-down photos and read them again from the start, then the clear crops."""
        turn = {}
        for r in batch:
            flag, rule = reading.upside_down(located[r["id"]])
            turn[r["id"]] = flag
            f.write(json.dumps({"id": r["id"], "step": "D:orient", "upside_down": flag, "rule": rule}) + "\n")
        turned = [r for r in batch if turn[r["id"]]]
        upright = {r["id"]: photos[r["id"]].transpose(Image.Transpose.ROTATE_180) if turn[r["id"]] else photos[r["id"]]
                   for r in batch}
        boxes = dict(located)
        if turned:
            pics = [upright[r["id"]] for r in turned]
            texts, seconds = run(pics, prompts["full"], reading.MAX_NEW_TOKENS["full"])
            for r, (text, n, cut, rep) in zip(turned, texts):
                f.write(json.dumps({"id": r["id"], "step": "D:full", "output": text, "tokens": n, "cut_off": cut,
                                    "repeated": rep, "seconds": seconds / len(turned)}) + "\n")
            texts, seconds = run(pics, prompts["locate"], reading.MAX_NEW_TOKENS["locate"])
            for r, (text, n, cut, rep) in zip(turned, texts):
                b, valid = reading.parse_locate(text)
                boxes[r["id"]] = b
                f.write(json.dumps({"id": r["id"], "step": "D:locate", "output": text, "boxes": b, "valid": valid,
                                    "still_upside_down": reading.upside_down(b)[0], "tokens": n, "cut_off": cut,
                                    "repeated": rep, "seconds": seconds / len(turned)}) + "\n")
        rects, extra = {}, {}
        for r in batch:
            got = reading.reading_rects(boxes[r["id"]], r["geometry"]["image_size"])
            rects[r["id"]] = {k: None if v is None else v[0] for k, v in got.items()}
            extra[r["id"]] = {k: {"turned": turn[r["id"]], "shrink": None if v is None else v[1]}
                              for k, v in got.items()}
        crop_step(f, "D", batch, upright, rects, extra)

    torch.cuda.reset_peak_memory_stats()
    t_all = time.perf_counter()
    with open(out, "w") as f:
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i: i + args.batch_size]
            photos = {r["id"]: images.load(r["image"]) for r in batch}
            pictures = [photos[r["id"]] for r in batch]
            texts, seconds = run(pictures, prompts["full"], reading.MAX_NEW_TOKENS["full"])
            for r, (text, n, cut, rep) in zip(batch, texts):
                f.write(json.dumps({"id": r["id"], "step": "full", "output": text, "tokens": n, "cut_off": cut,
                                    "repeated": rep, "seconds": seconds / len(batch), "batch_size": len(batch)}) + "\n")
            located = {}
            if "B" in args.modes or "D" in args.modes:
                texts, seconds = run(pictures, prompts["locate"], reading.MAX_NEW_TOKENS["locate"])
                rects = {}
                for r, (text, n, cut, rep) in zip(batch, texts):
                    boxes, valid = reading.parse_locate(text)
                    located[r["id"]] = boxes
                    size = r["geometry"]["image_size"]
                    rects[r["id"]] = {k: None if b is None else crops.reading_rect(crops.from_thousandths(b, size), size)
                                      for k, b in boxes.items()}
                    f.write(json.dumps({"id": r["id"], "step": "locate", "output": text, "boxes": boxes, "valid": valid,
                                        "tokens": n, "cut_off": cut, "repeated": rep,
                                        "seconds": seconds / len(batch)}) + "\n")
            if "B" in args.modes:
                crop_step(f, "B", batch, photos, rects)
            if "D" in args.modes:
                fixed_step(f, batch, photos, located)
            if "C" in args.modes:
                rects = {}
                for r in batch:
                    size = r["geometry"]["image_size"]
                    rects[r["id"]] = {k: None if crops.label_box(r, k) is None
                                      else crops.reading_rect(crops.label_box(r, k), size) for k in crops.LOCATE_KEYS}
                crop_step(f, "C", batch, photos, rects)
            f.flush()
            print(f"{i + len(batch)}/{len(rows)} checks, {time.perf_counter() - t_all:.0f} s", flush=True)
    summary = {
        "model": name, "adapter": str(adapter), "set": args.set, "modes": args.modes, "subset": args.subset,
        "checks": len(rows), "batch_size": args.batch_size, "seconds_total": time.perf_counter() - t_all,
        "peak_gb": torch.cuda.max_memory_allocated() / 1e9, "kernel_fallbacks": watch.messages,
        "max_new_tokens": reading.MAX_NEW_TOKENS,
        "repetition": {"max_period": reading.MAX_PERIOD, "min_repeats": reading.MIN_REPEATS, "min_span": reading.MIN_SPAN},
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
