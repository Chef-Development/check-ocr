"""Training examples: which prompt a check gets in a pass, its JSON target, and its token layout.

The prompt text comes from node/prompts.json and the key order from node/pipeline.js, so the model
is trained on exactly what the Node layer serves.
"""

import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PROMPTS_PATH = REPO / "node" / "prompts.json"
PIPELINE_PATH = REPO / "node" / "pipeline.js"

# The five tasks, each with its own prompt, and how often each is drawn for a training check
# (brief 06). A crop task the check cannot give (no such field, or a crop that would show the
# other amount) is replaced by a second seeded draw among the tasks it can give.
MODES = ("full", "locate", "micr_crop", "amount_numeric_crop", "amount_written_crop")
WEIGHTS = (0.4, 0.15, 0.15, 0.15, 0.15)
END = "<|im_end|>"


def load_prompts(path=PROMPTS_PATH):
    prompts = json.loads(Path(path).read_text())
    missing = set(MODES) - set(prompts)
    if missing:
        raise ValueError(f"{path} has no prompt for {sorted(missing)}")
    return prompts


def field_order(path=PIPELINE_PATH):
    """The twelve output keys in node/pipeline.js order: TEXT_FIELDS, then signature_present."""
    source = Path(path).read_text()
    m = re.search(r"const TEXT_FIELDS = \[(.*?)\];", source, re.S)
    if not m or "required: [...TEXT_FIELDS, 'signature_present']" not in source:
        raise ValueError(f"cannot find the field list in {path}")
    return re.findall(r"'([a-z_]+)'", m[1]) + ["signature_present"]


def _draw(u, modes, weights):
    total, edge = sum(weights), 0.0
    for mode, weight in zip(modes, weights):
        edge += weight / total
        if u < edge:
            return mode
    return modes[-1]


def choose_mode(seed, check_id, pass_index, can=lambda mode: True):
    """The task a check gets in one pass: a pure function of the seed, the check and the pass.

    can(mode) says whether the check can give that task; if the first draw cannot, a second
    draw picks among the tasks it can give, in proportion to their weights.
    """
    digest = hashlib.sha256(f"{seed}:{check_id}:{pass_index}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64
    mode = _draw(u, MODES, WEIGHTS)
    if can(mode):
        return mode
    pairs = [(m, w) for m, w in zip(MODES, WEIGHTS) if can(m)]
    v = int.from_bytes(digest[8:16], "big") / 2**64
    return _draw(v, [m for m, _ in pairs], [w for _, w in pairs])


def target(label, mode, fields):
    """The JSON the model should answer with: the label's own text, null where absent.

    locate answers with boxes in thousandths; a crop task with the fields its crop shows.
    """
    from training import crops

    if mode == "locate":
        return json.dumps(crops.locate_target(label))
    if mode in crops.CROP_TASKS:
        keys = list(crops.CROP_TASKS[mode][1])
    else:
        keys = fields if mode == "full" else [mode]
    for k in keys:
        v = label.get(k, KeyError)
        if v is KeyError:
            raise KeyError(f"label has no {k}")
        if k == "signature_present" and not isinstance(v, bool):
            raise ValueError(f"signature_present must be a boolean, not {v!r}")
        if k != "signature_present" and v is not None and not isinstance(v, str):
            raise ValueError(f"{k} must be a string or null, not {v!r}")
    return json.dumps({k: label[k] for k in keys}, ensure_ascii=False)


def messages(prompt_text):
    """The chat turn the Node layer sends: the image first, then the prompt."""
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]


def chat_prompt(processor, prompt_text):
    """The prompt string with the assistant turn opened, thinking off (as the model is served)."""
    return processor.apply_chat_template(
        messages(prompt_text), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def answer_ids(tokenizer, answer):
    """Token ids of the answer and the end-of-turn token, tokenized on their own as the model writes them."""
    ids = tokenizer(answer + END, add_special_tokens=False)["input_ids"]
    end_id = tokenizer.convert_tokens_to_ids(END)
    if not ids or ids[-1] != end_id:
        raise ValueError("the answer does not end with the end-of-turn token")
    return ids


def join(prompt_ids, answer):
    """input_ids and labels for one example: the loss covers the answer and the end-of-turn token only."""
    return list(prompt_ids) + list(answer), [-100] * len(prompt_ids) + list(answer)
