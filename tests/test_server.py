"""Brief 10's model server: request handling, with a stub in place of the model. No GPU or weights."""

import base64
import io
import json
import threading
import unittest
import urllib.error
import urllib.request

from PIL import Image

from serving import server
from training import examples

MODEL = "models/08/qwen3-vl-2b/adapter"


def data_url(fmt="PNG", size=(40, 20), color=(200, 30, 30)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, fmt)
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buf.getvalue()).decode()}"


def body(url=None, text="Read this check.", **extra):
    content = [{"type": "image_url", "image_url": {"url": url or data_url()}}, {"type": "text", "text": text}]
    return {"model": MODEL, "messages": [{"role": "user", "content": content}], **extra}


class StubModel:
    """Answers with a fixed text and records what it was given."""

    def __init__(self, text='{"payee": "Ann Lee"}', cut_off=False, repeated=False):
        self.text, self.cut_off, self.repeated, self.calls = text, cut_off, repeated, []

    def generate(self, image, messages, max_tokens):
        self.calls.append((image, messages, max_tokens))
        return {"text": self.text, "prompt_tokens": 300, "completion_tokens": 7, "cut_off": self.cut_off,
                "repeated": self.repeated}


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.stub = StubModel()
        self.srv = server.make_server(self.stub, MODEL, port=0, quiet=True)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def call(self, path, payload=None, raw=None):
        data = raw if raw is not None else None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.url + path, data=data, headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req) as res:
                return res.status, json.loads(res.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_lists_the_one_model(self):
        status, out = self.call("/models")
        self.assertEqual(status, 200)
        self.assertEqual([m["id"] for m in out["data"]], [MODEL])

    def test_a_completion_has_the_openai_shape(self):
        status, out = self.call("/chat/completions", body(max_tokens=64, temperature=0,
                                                          response_format={"type": "json_object"}))
        self.assertEqual(status, 200)
        self.assertEqual(out["object"], "chat.completion")
        self.assertEqual(out["model"], MODEL)
        choice = out["choices"][0]
        self.assertEqual(choice["message"], {"role": "assistant", "content": '{"payee": "Ann Lee"}'})
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertFalse(choice["repeated"])
        self.assertEqual(out["usage"], {"prompt_tokens": 300, "completion_tokens": 7, "total_tokens": 307})

    def test_the_model_gets_the_image_the_turn_and_max_tokens(self):
        url = data_url("JPEG", (64, 32))
        self.call("/chat/completions", body(url, text="the prompt", max_tokens=48))
        image, messages, max_tokens = self.stub.calls[0]
        self.assertEqual((image.mode, image.size), ("RGB", (64, 32)))
        self.assertEqual(messages, examples.messages("the prompt"))   # the turn the model was trained on
        self.assertEqual(max_tokens, 48)

    def test_max_tokens_has_a_default_and_max_completion_tokens_wins(self):
        self.call("/chat/completions", body())
        self.call("/chat/completions", body(max_tokens=10, max_completion_tokens=20))
        self.assertEqual([c[2] for c in self.stub.calls], [server.DEFAULT_MAX_TOKENS, 20])

    def test_cut_off_and_repeated_readings(self):
        self.stub.cut_off = True
        self.assertEqual(self.call("/chat/completions", body())[1]["choices"][0]["finish_reason"], "length")
        self.stub.cut_off, self.stub.repeated = False, True
        choice = self.call("/chat/completions", body())[1]["choices"][0]
        self.assertEqual((choice["finish_reason"], choice["repeated"]), ("stop", True))

    def assertRefused(self, payload, words, raw=None):
        status, out = self.call("/chat/completions", payload, raw=raw)
        self.assertEqual(status, 400, out)
        self.assertIn(words, out["error"]["message"])
        self.assertEqual(self.stub.calls, [])

    def test_no_image(self):
        self.assertRefused({"model": MODEL, "messages": [{"role": "user", "content": "hello"}]}, "no image")
        self.assertRefused({"model": MODEL, "messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]},
                           "no image")

    def test_bad_data_urls(self):
        self.assertRefused(body("https://example.com/check.jpg"), "data URL")
        self.assertRefused(body("data:image/png;base64,@@@not base64@@@"), "not valid base64")
        self.assertRefused(body("data:image/png;base64," + base64.b64encode(b"not an image").decode()),
                           "does not hold a readable image")
        self.assertRefused(body("data:text/plain;base64,aGVsbG8="), "data URL")

    def test_unknown_model(self):
        self.assertRefused({**body(), "model": "gpt-4o"}, "unknown model")
        self.assertRefused({k: v for k, v in body().items() if k != "model"}, "unknown model")

    def test_other_bad_requests(self):
        self.assertRefused(body(max_tokens=0), "max_tokens")
        self.assertRefused(body(max_tokens=server.MAX_TOKENS_LIMIT + 1), "max_tokens")
        self.assertRefused(body(stream=True), "streaming")
        two = body()
        two["messages"][0]["content"].append({"type": "image_url", "image_url": {"url": data_url()}})
        self.assertRefused(two, "one image")
        self.assertRefused(None, "not JSON", raw=b"{nope")

    def test_unknown_routes(self):
        self.assertEqual(self.call("/nothing")[0], 404)
        self.assertEqual(self.call("/nothing", {})[0], 404)

    def test_a_failing_model_is_a_500_and_the_server_keeps_serving(self):
        def boom(*a):
            raise RuntimeError("out of memory")
        self.stub.generate = boom
        status, out = self.call("/chat/completions", body())
        self.assertEqual(status, 500)
        self.assertIn("out of memory", out["error"]["message"])
        self.assertEqual(self.call("/models")[0], 200)


if __name__ == "__main__":
    unittest.main()
