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

# The three prompts and how often each is drawn for a training check.
MODES = ("full", "amount_numeric", "amount_written")
WEIGHTS = (0.6, 0.2, 0.2)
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


def choose_mode(seed, check_id, pass_index):
    """The prompt a check gets in one pass: a pure function of the seed, the check and the pass."""
    digest = hashlib.sha256(f"{seed}:{check_id}:{pass_index}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64
    edge = 0.0
    for mode, weight in zip(MODES, WEIGHTS):
        edge += weight
        if u < edge:
            return mode
    return MODES[-1]


def target(label, mode, fields):
    """The JSON the model should answer with: the label's own text, null where absent."""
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
