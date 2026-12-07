"""Which modules the LoRA covers in each model, and the settings both runs share.

Every language-model layer gets the LoRA on its token-mixing projections:
- Qwen3-VL-2B: q_proj, k_proj, v_proj and o_proj of all 28 attention layers.
- Qwen3.5-2B: q_proj, k_proj, v_proj and o_proj of its 6 standard attention layers, and in its 18
  linear-attention (gated DeltaNet) layers the projections that play the same parts: in_proj_qkv
  (query, key and value together), in_proj_z (the output gate, which the standard layers fold into
  q_proj) and out_proj (the output). in_proj_a and in_proj_b are left out: they map each token to
  one decay and one write strength per head (16 outputs each) and have no counterpart in the
  standard layers. The MLPs and the vision tower are not adapted.
"""

import re

SETTINGS = {
    "rank": 16,
    "alpha": 32,
    "dropout": 0.0,
    "lr": 2e-4,
    "warmup_fraction": 0.03,
    "schedule": "linear warm-up, then cosine to zero",
    "weight_decay": 0.0,
    "grad_clip": 1.0,
    "seed": 0,
    "effective_batch": 8,
}

TARGETS = {
    "qwen3_vl": r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
    "qwen3_5": (
        r"model\.language_model\.layers\.\d+\."
        r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))"
    ),
}


def target_pattern(model_type):
    if model_type not in TARGETS:
        raise ValueError(f"no LoRA targets set for model type {model_type!r}")
    return TARGETS[model_type]


def covered(module_names, model_type):
    """The names the pattern selects (PEFT matches a string pattern against the whole name)."""
    pattern = re.compile(target_pattern(model_type))
    return [n for n in module_names if pattern.fullmatch(n)]


def summary(names):
    """Covered modules counted by kind, e.g. {'self_attn.q_proj': 6, 'linear_attn.out_proj': 18}."""
    counts = {}
    for n in names:
        kind = re.sub(r"^.*\.layers\.\d+\.", "", n)
        counts[kind] = counts.get(kind, 0) + 1
    return dict(sorted(counts.items()))
