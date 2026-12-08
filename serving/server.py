"""The model server (brief 10): the fine-tuned model behind the OpenAI chat-completions API.

    HSA_ENABLE_DXG_DETECTION=1 python -m serving.server

Environment:
- CHECK_ADAPTER: the adapter folder (default models/08/qwen3-vl-2b/adapter);
- CHECK_BASE_MODEL: the base model it was trained on (default qwen3-vl-2b, see training/model.py);
- CHECK_MODEL_PORT: the port on 127.0.0.1 (default 8080).

Speaks `GET /v1/models` and `POST /v1/chat/completions`, with images as data URLs, so the Node.js
layer can later be pointed at another server unchanged. One request at a time (a plain HTTPServer,
not a threading one), greedy decoding, `max_tokens` honoured, and the repeat stop of
training/reading.py always on. `response_format` is accepted and ignored: nothing here constrains
the output, and the Node.js layer validates what comes back.

The model id is the adapter folder relative to the repo, so a client sees which adapter answers.
The request handling takes any backend with `generate(image, messages, max_tokens)`; the tests use
a stub in place of the model.
"""

import base64
import binascii
import io
import json
import os
import re
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from PIL import Image, UnidentifiedImageError

REPO = Path(__file__).resolve().parent.parent
DEFAULT_ADAPTER = "models/08/qwen3-vl-2b/adapter"
DEFAULT_MAX_TOKENS = 512
MAX_TOKENS_LIMIT = 2048
MAX_BODY = 32 * 1024 * 1024
DATA_URL = re.compile(r"^data:(image/[a-z0-9.+-]+);base64,(.*)$", re.S | re.I)


class BadRequest(Exception):
    """A request the server refuses, with the reason sent back in a 400."""


def decode_data_url(url):
    """An RGB PIL image from a base64 data URL, or BadRequest saying what is wrong with it."""
    if not isinstance(url, str):
        raise BadRequest("image_url.url must be a string")
    m = DATA_URL.match(url)
    if not m:
        raise BadRequest("the image must be a base64 data URL (data:image/...;base64,...)")
    try:
        raw = base64.b64decode(m[2], validate=True)
    except (binascii.Error, ValueError):
        raise BadRequest("the image's data URL is not valid base64") from None
    try:
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise BadRequest(f"the image's data URL does not hold a readable image ({type(e).__name__})") from None


def parse_request(body, model_id):
    """(image, chat messages for the processor's template, max_tokens) from a chat-completions body.

    The messages keep the request's order of parts, with each image part replaced by {"type": "image"}:
    an image followed by a prompt gives exactly the turn the model was trained on (training/examples.py).
    """
    if not isinstance(body, dict):
        raise BadRequest("the body must be a JSON object")
    if body.get("model") != model_id:
        raise BadRequest(f"unknown model {body.get('model')!r}; this server has {model_id!r}")
    if body.get("stream"):
        raise BadRequest("streaming is not supported")
    if body.get("n", 1) != 1:
        raise BadRequest("only n = 1 is supported")
    max_tokens = body.get("max_completion_tokens", body.get("max_tokens", DEFAULT_MAX_TOKENS))
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or not 1 <= max_tokens <= MAX_TOKENS_LIMIT:
        raise BadRequest(f"max_tokens must be a whole number from 1 to {MAX_TOKENS_LIMIT}")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages must be a non-empty list")
    out, images = [], []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in ("system", "user", "assistant"):
            raise BadRequest("each message needs a role of system, user or assistant")
        content = msg.get("content")
        if isinstance(content, str):
            out.append({"role": msg["role"], "content": [{"type": "text", "text": content}]})
            continue
        if not isinstance(content, list):
            raise BadRequest("message content must be a string or a list of parts")
        parts = []
        for part in content:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "text" and isinstance(part.get("text"), str):
                parts.append({"type": "text", "text": part["text"]})
            elif kind == "image_url":
                ref = part.get("image_url")
                images.append(decode_data_url(ref.get("url") if isinstance(ref, dict) else ref))
                parts.append({"type": "image"})
            else:
                raise BadRequest(f"unsupported content part {kind!r}")
        out.append({"role": msg["role"], "content": parts})
    if not images:
        raise BadRequest("the request has no image")
    if len(images) > 1:
        raise BadRequest("one image per request")
    return images[0], out, max_tokens


def completion(model_id, result, seconds):
    """The chat-completions answer for one generation (result from the backend)."""
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": result["text"]},
            # A reading stopped for repeating itself ends with "stop" and says so in `repeated`.
            "finish_reason": "length" if result["cut_off"] else "stop",
            "repeated": result["repeated"],
        }],
        "usage": {"prompt_tokens": result["prompt_tokens"], "completion_tokens": result["completion_tokens"],
                  "total_tokens": result["prompt_tokens"] + result["completion_tokens"]},
        "seconds": round(seconds, 4),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "check-ocr-model/1"

    def log_message(self, fmt, *args):
        if self.server.quiet:
            return
        super().log_message(fmt, *args)

    def _send(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status, message, kind="invalid_request_error"):
        self._send(status, {"error": {"message": message, "type": kind}})

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            return self._send(200, {"object": "list", "data": [
                {"id": self.server.model_id, "object": "model", "created": self.server.started, "owned_by": "check-ocr"}]})
        self._error(404, f"no route {self.path}", "not_found")

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            return self._error(404, f"no route {self.path}", "not_found")
        try:
            length = int(self.headers.get("content-length") or 0)
        except ValueError:
            return self._error(400, "bad content-length")
        if length > MAX_BODY:
            return self._error(413, "request too large")
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return self._error(400, "the body is not JSON")
        try:
            image, messages, max_tokens = parse_request(body, self.server.model_id)
        except BadRequest as e:
            return self._error(400, str(e))
        t0 = time.perf_counter()
        try:
            result = self.server.backend.generate(image, messages, max_tokens)
        except Exception as e:  # noqa: BLE001 - the client gets a 500 with the reason; the server keeps serving
            return self._error(500, f"generation failed: {type(e).__name__}: {e}", "server_error")
        self._send(200, completion(self.server.model_id, result, time.perf_counter() - t0))


def make_server(backend, model_id, port=8080, host="127.0.0.1", quiet=False):
    server = HTTPServer((host, port), Handler)
    server.backend, server.model_id, server.quiet, server.started = backend, model_id, quiet, int(time.time())
    return server


class ModelBackend:
    """The base model and the adapter, loaded once; one greedy generation per request."""

    def __init__(self, base, adapter):
        import peft
        import torch
        from transformers import GenerationConfig

        from training import examples
        from training.model import MODELS, check_gpu, load_model, load_processor, pad_id
        from training.train import cap_memory

        check_gpu()
        free, total = torch.cuda.mem_get_info()
        print(f"GPU {torch.cuda.get_device_name(0)}: {free / 1e9:.2f} of {total / 1e9:.2f} GB free before loading",
              flush=True)
        cap_memory()
        name = MODELS[base]
        self.torch = torch
        self.processor = load_processor(name)
        model, _ = load_model(name)
        self.model = peft.PeftModel.from_pretrained(model, adapter)
        self.model.eval()
        tok = self.processor.tokenizer
        self.stop_ids = sorted({tok.convert_tokens_to_ids(examples.END), tok.eos_token_id})
        self.ends = set(self.stop_ids) | {pad_id(self.processor)}
        self.config = GenerationConfig(do_sample=False, num_beams=1, eos_token_id=self.stop_ids,
                                       pad_token_id=pad_id(self.processor), use_cache=True)

    def generate(self, image, messages, max_tokens):
        from transformers import StoppingCriteriaList

        from training.generate import StopRepeats

        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False)
        enc = self.processor(text=[prompt], images=[image], return_tensors="pt").to("cuda")
        n_prompt = enc["input_ids"].shape[1]
        stop = StopRepeats(n_prompt, self.ends)
        with self.torch.no_grad():
            out = self.model.generate(**enc, generation_config=self.config, max_new_tokens=max_tokens,
                                      stopping_criteria=StoppingCriteriaList([stop]))
        ids = out[0, n_prompt:].tolist()
        # As training/generate.py: the answer ends at the first stop token; a repeat stop is not a cut-off.
        n = next((k for k, t in enumerate(ids) if t in self.ends), None)
        repeated = 0 in stop.flagged
        content = ids[:n] if n is not None else ids
        text = self.processor.tokenizer.decode(content, skip_special_tokens=True).strip()
        return {"text": text, "prompt_tokens": n_prompt, "completion_tokens": len(content) + (n is not None),
                "cut_off": n is None and not repeated, "repeated": repeated}


def main():
    adapter = Path(os.environ.get("CHECK_ADAPTER", DEFAULT_ADAPTER))
    adapter = adapter if adapter.is_absolute() else REPO / adapter
    if not (adapter / "adapter_config.json").exists():
        raise SystemExit(f"no adapter at {adapter}")
    base = os.environ.get("CHECK_BASE_MODEL", "qwen3-vl-2b")
    port = int(os.environ.get("CHECK_MODEL_PORT", "8080"))
    try:
        model_id = str(adapter.resolve().relative_to(REPO))
    except ValueError:
        model_id = str(adapter.resolve())
    t0 = time.perf_counter()
    backend = ModelBackend(base, adapter)
    server = make_server(backend, model_id, port)
    print(f"model {model_id} loaded in {time.perf_counter() - t0:.1f} s; serving on http://127.0.0.1:{port}/v1",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
