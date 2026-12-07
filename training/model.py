"""Loading a model and its processor the same way for training and generation (GPU only)."""

import logging
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(REPO / "models" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402

from training import images  # noqa: E402

MODELS = {"qwen3.5-2b": "Qwen/Qwen3.5-2B", "qwen3-vl-2b": "Qwen/Qwen3-VL-2B-Instruct"}


class FallbackWatch(logging.Handler):
    """Records transformers' warning that a linear-attention kernel fell back to plain PyTorch."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        msg = record.getMessage()
        if "falling back" in msg:
            self.messages.append(msg)


def check_gpu():
    if not torch.cuda.is_available():
        raise SystemExit("no GPU visible to torch (on WSL2, set HSA_ENABLE_DXG_DETECTION=1)")
    if "rocm7.2.1" not in torch.__version__:
        raise SystemExit(f"torch is {torch.__version__}, expected a rocm7.2.1 build")


def load_processor(name):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(name, size=images.processor_size())
    size = processor.image_processor.size
    assert size["longest_edge"] == images.MAX_PIXELS and size["shortest_edge"] == images.MIN_PIXELS, size
    return processor


def patch_embed_as_matmul(patch_embed):
    """Run the vision patch embedding as a matrix multiply instead of a Conv3d.

    Its kernel equals its stride, so the convolution is one linear map per patch. On ROCm, MIOpen
    tunes a Conv3d afresh for every new number of patches (about 75 s each on this machine), and
    every image size gives a new number. The weights are the same; only the kernel used changes.
    """
    proj = patch_embed.proj
    assert tuple(proj.kernel_size) == tuple(proj.stride) and proj.padding == (0, 0, 0), proj

    def forward(hidden_states):
        weight = proj.weight.reshape(proj.out_channels, -1)
        x = hidden_states.reshape(-1, weight.shape[1]).to(weight.dtype)
        return torch.nn.functional.linear(x, weight, proj.bias)

    patch_embed.forward = forward


def load_model(name):
    from transformers import AutoModelForImageTextToText

    watch = FallbackWatch()
    logging.getLogger("transformers").addHandler(watch)
    # use_kernels=False: transformers would otherwise download prebuilt kernel binaries from the Hub.
    model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16, use_kernels=False)
    patch_embed_as_matmul(model.model.visual.patch_embed)
    model.to("cuda")
    return model, watch


def pad_id(processor):
    tok = processor.tokenizer
    return tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
