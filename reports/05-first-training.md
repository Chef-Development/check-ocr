# Report 05: first training

All numbers here come from the training, development and probe sets. **They are development results, not test results.** The test set, the calibration set and the manifests were not read.

## Result

- **Training:** both models trained for one pass over the first 384 training units (4,992 checks, 624 optimizer steps) with the same settings and seed.

  | | Qwen3.5-2B | Qwen3-VL-2B |
  | --- | --- | --- |
  | Training time | 38.4 min | 35.7 min |
  | Seconds per step | 3.65 | 3.40 |
  | Peak memory | 9.96 GB | 9.62 GB |
  | Final loss, last 25 steps | 0.018 | 0.024 |

  Qwen3.5-2B ran on the fast path: flash-linear-attention and causal-conv1d, with no fallback to the PyTorch reference logged in training or in any generation run.
- **Primary measure (routing, account and amount all correct), full prompt, all 180 development checks:**

  | | Qwen3.5-2B | Qwen3-VL-2B |
  | --- | --- | --- |
  | All 180 checks | 166 (92.2%) | 167 (92.8%) |
  | 165 standard checks | 153 (92.7%) | 152 (92.1%) |
  | 15 plain-paper checks | 13 | 15 |

  The two models are within three checks of each other on each of routing, account and amount.
- **Base models:** 0% on every measure. Every base output is JSON inside a Markdown code fence (```` ```json ````), which the brief counts as invalid. With the fence removed, for information only, the primary measure is 2 of 55 standard checks for Qwen3.5-2B and 7 of 55 for Qwen3-VL-2B. The base models also invent their own key names (`pay_to_the_order_of`, `bank`), because the full prompt does not list the twelve keys.
- **Invalid JSON:** none in 1,140 outputs from each trained model (540 development, 600 probe), except one Qwen3.5-2B plain-paper check. There it fell into a repetition loop ("120120120…") inside `payer_address` and was cut off at 400 tokens.
- **The largest error, dates:** the year is read as a year from training.
  - The trained models get the date right on only 71.5% (Qwen3.5-2B) and 68.5% (Qwen3-VL-2B) of standard checks.
  - Training dates are all 2016 to 2025; development and probe dates are all 2026 or 2027, as brief 03 decided.
  - In 32 of Qwen3.5-2B's 56 date errors and 37 of Qwen3-VL-2B's 62, the day and month are right and the year is a training year: "Sept. 12, 2027" comes back as "Sept. 12, 2021".
  - A question about this is at the end.
- **Upside-down photos:** primary accuracy on the 7 upside-down development checks is 2 of 7 (Qwen3.5-2B) and 3 of 7 (Qwen3-VL-2B), against 164 of 173 for both on the rest. Only 3.1% of training photos are upside down. Glare, blur, shadow and JPEG quality make no visible difference at this sample size.
- **Probes (200 mismatched checks):**
  - **Read as written:** 77.5% to 81.5% of the time, depending on model and prompt.
  - **One amount copied into the other:** 5.5% to 8.0%.
  - The single-amount prompts do not stop the copying. The figures-only prompt never sees the words the model would have written, so the copying comes from reading the image, not from the output text.
- **Batching:** greedy output at batch size 8 differs from batch size 1 on 2 of 16 checks for each model, and each difference is a single token where two choices were nearly tied. Batch 8 is 4.7 times faster, so every run uses it (see [Generation](#generation)).
- **Routing check digit:** every wrong routing number either model wrote (4 from Qwen3-VL-2B, 7 from Qwen3.5-2B) fails the routing number's check digit, so all of them could be flagged when the model is served.
- **Tests:** `python -m unittest` ran 138 tests: **OK** (88 from earlier briefs, 50 new). `torch.__version__` is still `2.9.1+rocm7.2.1`; nothing was installed in this brief.
- **No model is chosen here.** One question for the project owner is at the end.

## Settings

The settings are the same for both models.

| Setting | Value |
| --- | --- |
| Base weights | bfloat16, frozen |
| LoRA | rank 16, alpha 32, no dropout, no bias; LoRA weights in float32 (PEFT's default) |
| Vision tower and merger | frozen, no LoRA (checked at start-up: no trainable parameter under `.visual.`) |
| Optimizer | AdamW, learning rate 2e-4, no weight decay, gradient clipping at 1.0 |
| Schedule | linear warm-up over the first 3% of steps (19), then cosine to zero |
| Batch | 1 check per micro-batch, gradient accumulation 8 (effective batch 8) |
| Order | seeded shuffle of the 4,992 checks; seed 0 |
| Loss | cross-entropy on the answer tokens and the closing `<\|im_end\|>` only |
| Gradient checkpointing | not used |

**Prompts.** Training reads the three prompt texts from `node/prompts.json`, the same file the Node pipeline serves from.

**Examples.** Each check gets one example per pass, with a mode chosen by a seeded hash of the check:

| Mode | Share asked | Examples |
| --- | --- | --- |
| Full prompt, all 12 fields | 60% | 3,022 (60.5%) |
| Figures only | 20% | 948 (19.0%) |
| Words only | 20% | 1,022 (20.5%) |

The target is JSON holding exactly the label's text, with null for absent fields, in `node/pipeline.js` key order.

**Images.** Both processors are Qwen2-VL image processors with 16-pixel patches merged 2×2, so one visual token covers 32×32 pixels. Training and generation both set `max_pixels` to 1,310,720 (1,280 tokens) and `min_pixels` to 65,536. A typical 1,766×1,324 photo becomes 1,312×960, or 1,230 tokens.

| Visual tokens | Min | Median | Mean | Max |
| --- | --- | --- | --- | --- |
| Training (4,992 checks) | 880 | 1,230 | 1,215 | 1,271 |
| Development (180) | 920 | 1,230 | 1,209 | 1,271 |
| Probes (first 200) | 920 | 1,230 | 1,211 | 1,271 |

Including the prompt and answer, training sequences are at most 1,521 tokens (Qwen3.5-2B) and 1,518 tokens (Qwen3-VL-2B). Full-prompt answers are about 150 tokens, and single-amount answers about 19.

## LoRA modules

**Qwen3.5-2B: 78 modules, 6,193,152 trainable parameters.**

| Layers | Kind | Modules |
| --- | --- | --- |
| 3, 7, 11, 15, 19, 23 (6 layers) | standard attention | `self_attn.q_proj` (4,096 outputs: the query and its output gate), `self_attn.k_proj`, `self_attn.v_proj`, `self_attn.o_proj` |
| the other 18 layers | linear attention (Gated DeltaNet) | `linear_attn.in_proj_qkv` (query, key and value together), `linear_attn.in_proj_z` (the output gate), `linear_attn.out_proj` |

The pattern is `model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))`.

**Left out of the linear-attention layers:**
- `in_proj_a` and `in_proj_b`. They have 16 outputs each: one decay rate and one write strength per head. They are not projections of the query, key, value, gate or output, and the standard layers have nothing like them.
- The short convolution (`conv1d`) and the norms. These are not linear projections.

**Qwen3-VL-2B: 112 modules, 6,422,528 trainable parameters.** `self_attn.q_proj`, `k_proj`, `v_proj` and `o_proj` in all 28 layers. The pattern is `model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)`.

**Not adapted in either model:** the MLP layers, the embeddings, the language-model head and the vision tower.

## Training runs

| | Qwen3.5-2B | Qwen3-VL-2B |
| --- | --- | --- |
| Steps | 624 | 624 |
| Training time | 2,307 s (38.4 min) | 2,142 s (35.7 min) |
| Seconds per step (mean / median) | 3.65 / 3.63 | 3.40 / 3.41 |
| Seconds per check | 0.46 | 0.43 |
| Peak memory (allocated) | 9.96 GB | 9.62 GB |
| Loss, first step | 0.411 | 0.596 |
| Loss, last step | 0.032 | 0.034 |
| Loss, mean of the last 25 steps | 0.018 | 0.024 |
| Kernel fallbacks logged | none | none |

**Mean loss over 25-step windows:**

| From step | 1 | 26 | 51 | 101 | 201 | 301 | 401 | 501 | 601 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-2B | 0.168 | 0.064 | 0.041 | 0.033 | 0.028 | 0.023 | 0.022 | 0.020 | 0.018 |
| Qwen3-VL-2B | 0.298 | 0.087 | 0.058 | 0.042 | 0.029 | 0.027 | 0.028 | 0.022 | 0.024 |

The loss was still falling slowly at the end of the pass.

### Three changes needed to train on this machine

The RX 9070 XT under WSL2 has 16 GB, of which Windows uses about 1.1 GB. Three changes made training fit and run at a steady speed. None changes what is computed.

1. **The vision patch embedding runs as a matrix multiply.** MIOpen re-tuned the patch embedding's 3-D convolution for every new image size, which cost about 75 s each time. The convolution's stride equals its kernel, so it is the same as one matrix multiply over flattened patches. `training/model.py` replaces its forward pass with that multiply, in training and in generation.
2. **Loss only at the answer.** The transformers loss runs the language-model head over every position: about 1,500 positions × a 150,000-word vocabulary in float32. `answer_loss` in `training/train.py` runs it only where there is a label. It is the same loss, with a much smaller peak.
3. **A cap on the allocator.** Without the cap, PyTorch held 14.5 GB after the second example. Instead of raising an out-of-memory error, WSL then spilled into shared system memory, and training slowed to a crawl. `cap_memory` limits PyTorch to the free memory less 0.5 GB, and to 14.5 GB at most.

**Batch size:** batch size 2 passed 14 GB under the transformers loss, so both runs use batch size 1 with gradient accumulation of 8, as the brief asks.

## Generation

- **Decoding:**
  - greedy search (`do_sample=False`, one beam);
  - left padding, batch size 8;
  - the adapter is loaded unmerged;
  - generation stops at `<|im_end|>`, or after 400 new tokens (full prompt), 64 (figures only) or 96 (words only).
- **Qwen3-VL-2B's sampling default:** its `generation_config` samples by default, so generation passes an explicit greedy config.
- **Timing:** from loading the images to the decoded text. Seconds per check is the batch's time divided by its size.
- **Peak memory:** 6.4 to 6.9 GB in every generation run.

**Batched against one at a time.** I ran the first 16 development checks at batch size 1 and at batch size 8 with each trained model.
- **Qwen3.5-2B:** 14 of 16 outputs are identical. The two that differ are "476 NO/100" against "476 00/100", and the year "2022" against "2027".
- **Qwen3-VL-2B:** 14 of 16 are identical. The two that differ are "Millbrook" read as "Miles Brook" against "Miss Brook", and "2029" against "2027".
- **Cause:** each difference is one near-tied token, where bfloat16 arithmetic in a different batch shape tips the choice. Both models are affected equally, so this is not Qwen3.5-2B's left padding going wrong.
- **Speed:** batch 8 ran at 1.02 and 1.14 s per check, against 4.78 and 5.04 s at batch 1.

## Scoring

- **Rules port:** `training/rules.py` ports `numericCents`, `writtenCents` and `isoDate` line by line, with JavaScript's regular-expression meanings: ASCII `\d`, ASCII word boundaries, and `$` only at the very end.
- **Port tests:** `tests/test_training_rules.py` holds the port to `node/test/fixtures/amounts.json` (1,200 samples) and `dates.json` (560), with the same checks as the Node tests. Every development and probe label parses to its stored cents and ISO date.
- **Date window:** `isoDate` accepts years up to next year. Scoring ran on 2026-12-06, so 2027 is the latest year accepted.
- **Scoring rules:** as the brief defines them. Three choices the brief left open:
  - **Amount:** the words are read if the output has them. If the words are present but unreadable, the figures are not used instead.
  - **Missing keys:** a key absent from the output counts as wrong, even when the label is null. Only an explicit null is correct for a null label.
  - **Invalid output:** output that is not a single JSON object counts as wrong on every field.
- **Single-amount prompts:** for the primary measure, routing and account come from the full-prompt reading of the same check, and the amount from the two single-amount readings.

## Results on the development checks

All 180 development checks: 165 standard and 15 plain paper. The base models were run on one check per development unit (60 checks: 55 standard, 5 plain paper). The tables come from `python -m training.evaluate`.

### Standard checks

**Primary measure: routing, account and amount all correct**

| Configuration | Qwen3.5-2B | Qwen3-VL-2B |
|---|---|---|
| Trained, full prompt | 92.7% (153/165) | 92.1% (152/165) |
| Trained, amounts from the two single-amount prompts | 92.7% (153/165) | 90.9% (150/165) |
| Base, full prompt (one check per unit) | 0.0% (0/55) | 0.0% (0/55) |
| Base, code fence removed (information only) | 3.6% (2/55) | 12.7% (7/55) |

**Field accuracy, full prompt**

| Field | Qwen3.5-2B trained | Qwen3-VL-2B trained | Qwen3.5-2B base | Qwen3-VL-2B base |
|---|---|---|---|---|
| Routing number (exact) | 96.4% (159/165) | 97.6% (161/165) | 0.0% (0/55) | 0.0% (0/55) |
| Account number (exact) | 97.6% (161/165) | 96.4% (159/165) | 0.0% (0/55) | 0.0% (0/55) |
| Check number (exact) | 100.0% (165/165) | 98.2% (162/165) | 0.0% (0/55) | 0.0% (0/55) |
| Amount (words, else figures) | 96.4% (159/165) | 94.5% (156/165) | 0.0% (0/55) | 0.0% (0/55) |
| Figures, by value | 91.5% (151/165) | 89.1% (147/165) | 0.0% (0/55) | 0.0% (0/55) |
| Figures, exact text | 89.7% (148/165) | 87.9% (145/165) | 0.0% (0/55) | 0.0% (0/55) |
| Words, by value | 96.4% (159/165) | 94.5% (156/165) | 0.0% (0/55) | 0.0% (0/55) |
| Words, exact text | 95.8% (158/165) | 91.5% (151/165) | 0.0% (0/55) | 0.0% (0/55) |
| Date, by value | 71.5% (118/165) | 68.5% (113/165) | 0.0% (0/55) | 0.0% (0/55) |
| Date, exact text | 71.5% (118/165) | 67.9% (112/165) | 0.0% (0/55) | 0.0% (0/55) |
| Payee (case and spaces folded) | 87.3% (144/165) | 87.3% (144/165) | 0.0% (0/55) | 0.0% (0/55) |
| Payee, exact text | 85.5% (141/165) | 84.8% (140/165) | 0.0% (0/55) | 0.0% (0/55) |
| Payer name (folded) | 100.0% (165/165) | 100.0% (165/165) | 0.0% (0/55) | 0.0% (0/55) |
| Payer name, exact | 100.0% (165/165) | 100.0% (165/165) | 0.0% (0/55) | 0.0% (0/55) |
| Payer address (folded) | 89.7% (148/165) | 89.1% (147/165) | 0.0% (0/55) | 0.0% (0/55) |
| Payer address, exact | 89.7% (148/165) | 89.1% (147/165) | 0.0% (0/55) | 0.0% (0/55) |
| Bank name (folded) | 97.6% (161/165) | 93.9% (155/165) | 0.0% (0/55) | 0.0% (0/55) |
| Bank name, exact | 97.6% (161/165) | 93.9% (155/165) | 0.0% (0/55) | 0.0% (0/55) |
| Memo (folded) | 86.1% (142/165) | 86.1% (142/165) | 0.0% (0/55) | 0.0% (0/55) |
| Memo, exact | 84.2% (139/165) | 83.0% (137/165) | 0.0% (0/55) | 0.0% (0/55) |
| Signature present | 99.4% (164/165) | 100.0% (165/165) | 0.0% (0/55) | 0.0% (0/55) |

**Amounts, trained models: full prompt against the two single-amount prompts**

| Field | Qwen3.5-2B full | Qwen3-VL-2B full | Qwen3.5-2B single-amount | Qwen3-VL-2B single-amount |
|---|---|---|---|---|
| Amount (words, else figures) | 96.4% (159/165) | 94.5% (156/165) | 95.8% (158/165) | 92.7% (153/165) |
| Figures, by value | 91.5% (151/165) | 89.1% (147/165) | 92.1% (152/165) | 88.5% (146/165) |
| Figures, exact text | 89.7% (148/165) | 87.9% (145/165) | 90.3% (149/165) | 87.9% (145/165) |
| Words, by value | 96.4% (159/165) | 94.5% (156/165) | 95.8% (158/165) | 92.7% (153/165) |
| Words, exact text | 95.8% (158/165) | 91.5% (151/165) | 94.5% (156/165) | 90.3% (149/165) |

**Invalid JSON**

| Run | Qwen3.5-2B | Qwen3-VL-2B |
|---|---|---|
| Full prompt, trained | 0.0% (0/165) | 0.0% (0/165) |
| Figures-only prompt, trained | 0.0% (0/165) | 0.0% (0/165) |
| Words-only prompt, trained | 0.0% (0/165) | 0.0% (0/165) |
| Full prompt, base | 100.0% (55/55) | 100.0% (55/55) |
| Full prompt, base, code fence removed (information only) | 1.8% (1/55) | 16.4% (9/55) |
| Full prompt, trained: output cut off at the token limit | 0.0% (0/165) | 0.0% (0/165) |

**Seconds per check**

| Run | Qwen3.5-2B | Qwen3-VL-2B |
|---|---|---|
| Full prompt, trained | 0.91 | 1.12 |
| Both single-amount prompts, trained | 0.67 | 0.76 |
| Full prompt, base | 0.72 | 1.55 |

### Plain-paper checks

**Primary measure: routing, account and amount all correct**

| Configuration | Qwen3.5-2B | Qwen3-VL-2B |
|---|---|---|
| Trained, full prompt | 86.7% (13/15) | 100.0% (15/15) |
| Trained, amounts from the two single-amount prompts | 93.3% (14/15) | 93.3% (14/15) |
| Base, full prompt (one check per unit) | 0.0% (0/5) | 0.0% (0/5) |
| Base, code fence removed (information only) | 40.0% (2/5) | 40.0% (2/5) |

**Field accuracy, full prompt**

| Field | Qwen3.5-2B trained | Qwen3-VL-2B trained | Qwen3.5-2B base | Qwen3-VL-2B base |
|---|---|---|---|---|
| Routing number (exact) | 93.3% (14/15) | 100.0% (15/15) | 0.0% (0/5) | 0.0% (0/5) |
| Account number (exact) | 93.3% (14/15) | 100.0% (15/15) | 0.0% (0/5) | 0.0% (0/5) |
| Check number (exact) | 93.3% (14/15) | 100.0% (15/15) | 0.0% (0/5) | 0.0% (0/5) |
| Amount (words, else figures) | 86.7% (13/15) | 100.0% (15/15) | 0.0% (0/5) | 0.0% (0/5) |
| Figures, by value | 86.7% (13/15) | 93.3% (14/15) | 0.0% (0/5) | 0.0% (0/5) |
| Figures, exact text | 86.7% (13/15) | 93.3% (14/15) | 0.0% (0/5) | 0.0% (0/5) |
| Words, by value | 86.7% (13/15) | 100.0% (15/15) | 0.0% (0/5) | 0.0% (0/5) |
| Words, exact text | 86.7% (13/15) | 100.0% (15/15) | 0.0% (0/5) | 0.0% (0/5) |
| Date, by value | 40.0% (6/15) | 33.3% (5/15) | 0.0% (0/5) | 0.0% (0/5) |
| Date, exact text | 40.0% (6/15) | 33.3% (5/15) | 0.0% (0/5) | 0.0% (0/5) |
| Payee (case and spaces folded) | 80.0% (12/15) | 73.3% (11/15) | 0.0% (0/5) | 0.0% (0/5) |
| Payee, exact text | 80.0% (12/15) | 73.3% (11/15) | 0.0% (0/5) | 0.0% (0/5) |
| Payer name (folded) | 93.3% (14/15) | 100.0% (15/15) | 0.0% (0/5) | 0.0% (0/5) |
| Payer name, exact | 93.3% (14/15) | 100.0% (15/15) | 0.0% (0/5) | 0.0% (0/5) |
| Payer address (folded) | 93.3% (14/15) | 100.0% (15/15) | 0.0% (0/5) | 0.0% (0/5) |
| Payer address, exact | 93.3% (14/15) | 100.0% (15/15) | 0.0% (0/5) | 0.0% (0/5) |
| Bank name (folded) | 93.3% (14/15) | 100.0% (15/15) | 0.0% (0/5) | 0.0% (0/5) |
| Bank name, exact | 93.3% (14/15) | 100.0% (15/15) | 0.0% (0/5) | 0.0% (0/5) |
| Memo (folded) | 93.3% (14/15) | 73.3% (11/15) | 0.0% (0/5) | 0.0% (0/5) |
| Memo, exact | 86.7% (13/15) | 73.3% (11/15) | 0.0% (0/5) | 0.0% (0/5) |
| Signature present | 93.3% (14/15) | 100.0% (15/15) | 0.0% (0/5) | 0.0% (0/5) |

**Amounts, trained models: full prompt against the two single-amount prompts**

| Field | Qwen3.5-2B full | Qwen3-VL-2B full | Qwen3.5-2B single-amount | Qwen3-VL-2B single-amount |
|---|---|---|---|---|
| Amount (words, else figures) | 86.7% (13/15) | 100.0% (15/15) | 100.0% (15/15) | 93.3% (14/15) |
| Figures, by value | 86.7% (13/15) | 93.3% (14/15) | 93.3% (14/15) | 93.3% (14/15) |
| Figures, exact text | 86.7% (13/15) | 93.3% (14/15) | 93.3% (14/15) | 93.3% (14/15) |
| Words, by value | 86.7% (13/15) | 100.0% (15/15) | 100.0% (15/15) | 93.3% (14/15) |
| Words, exact text | 86.7% (13/15) | 100.0% (15/15) | 100.0% (15/15) | 93.3% (14/15) |

**Invalid JSON**

| Run | Qwen3.5-2B | Qwen3-VL-2B |
|---|---|---|
| Full prompt, trained | 6.7% (1/15) | 0.0% (0/15) |
| Figures-only prompt, trained | 0.0% (0/15) | 0.0% (0/15) |
| Words-only prompt, trained | 0.0% (0/15) | 0.0% (0/15) |
| Full prompt, base | 100.0% (5/5) | 100.0% (5/5) |
| Full prompt, base, code fence removed (information only) | 0.0% (0/5) | 20.0% (1/5) |
| Full prompt, trained: output cut off at the token limit | 6.7% (1/15) | 0.0% (0/15) |

**Seconds per check**

| Run | Qwen3.5-2B | Qwen3-VL-2B |
|---|---|---|
| Full prompt, trained | 1.16 | 1.19 |
| Both single-amount prompts, trained | 0.67 | 0.77 |
| Full prompt, base | 0.63 | 1.88 |


### Accuracy by camera condition, full prompt, all 180 checks

| Condition | Checks | Qwen3.5-2B primary | Qwen3-VL-2B primary |
| --- | --- | --- | --- |
| Upside down | 7 | 2/7 | 3/7 |
| Not upside down | 173 | 164/173 | 164/173 |
| Motion blur | 32 | 26/32 | 28/32 |
| Defocus | 53 | 51/53 | 51/53 |
| Glare | 29 | 28/29 | 29/29 |
| Shadow | 75 | 69/75 | 68/75 |
| JPEG quality below 55 | 53 | 49/53 | 50/53 |

Upside-down photos are 3.1% of the training checks used here and 3.9% of the development checks.

### Date errors by kind

| Kind | Qwen3.5-2B | Qwen3-VL-2B |
| --- | --- | --- |
| Year only, read as a year from 2016 to 2025 | 32 | 37 |
| Year only, another year | 1 | 2 |
| Day or month only | 11 | 15 |
| Year and day or month | 9 | 5 |
| Not a date | 3 | 3 |
| **Total** | **56** | **62** |

## Probes

First 200 probe checks (units 201 to 220). Every one is mismatched: the figures and the words disagree on purpose. "As written" means both amounts came back as on the check. "Copied" means both came back carrying the same one of the two amounts. In the single-amount mode, each amount comes from its own prompt.

| Outcome | Qwen3.5-2B full | Qwen3.5-2B single-amount | Qwen3-VL-2B full | Qwen3-VL-2B single-amount |
| --- | --- | --- | --- | --- |
| Both as written (they disagree) | 163 (81.5%) | 160 (80.0%) | 160 (80.0%) | 155 (77.5%) |
| Figures copied from the words | 11 (5.5%) | 12 (6.0%) | 7 (3.5%) | 7 (3.5%) |
| Words copied from the figures | 5 (2.5%) | 1 (0.5%) | 6 (3.0%) | 4 (2.0%) |
| **Copied, either way** | **16 (8.0%)** | **13 (6.5%)** | **13 (6.5%)** | **11 (5.5%)** |
| Agree on a third value | 2 | 2 | 3 | 2 |
| Disagree, but not as written | 18 (9.0%) | 24 (12.0%) | 17 (8.5%) | 23 (11.5%) |
| One amount does not parse | 1 | 1 | 7 | 9 |

**By kind of mismatch** (as written / copied either way, out of 50 each):

| Mismatch | Qwen3.5-2B full | Qwen3.5-2B single | Qwen3-VL-2B full | Qwen3-VL-2B single |
| --- | --- | --- | --- | --- |
| One digit changed | 36 / 10 | 36 / 9 | 39 / 7 | 37 / 8 |
| Two digits swapped | 43 / 1 | 39 / 1 | 41 / 2 | 41 / 0 |
| Factor of ten | 45 / 0 | 43 / 0 | 38 / 1 | 36 / 1 |
| Cents differ | 39 / 5 | 42 / 3 | 42 / 3 | 41 / 2 |

What the probes show:
- **Where copying happens:** mostly when a single digit differs. "78.00 / seventy-two and 00/100" comes back as "72.00", and "45.06 / FORTY FIVE AND 00/100" as "45.00".
- **The single-amount prompts:** they cut copying only slightly (from 8.0% to 6.5%, and from 6.5% to 5.5%). They also raise "disagree, but not as written" by about three points for both models. Read alone, a hard amount is misread more often than copied.
- **Unparseable amounts (Qwen3-VL-2B):** its 7 in the full mode are mostly figures with a stray character ("20'6.60", "426/30", "3,46.00"), plus one written amount ending "forty/100".

## Twenty errors of Qwen3-VL-2B

**Which model:** Qwen3-VL-2B has the higher primary score over all 180 development checks with the full prompt, 167 against 166. One check is not a real difference, and this is not a choice of model. Qwen3.5-2B makes the same kinds of error, and its counts are given with each group.

**How the twenty were picked:** one or two examples of each cause that recurs. Each shows the label against the output, with the camera condition where it matters.

### A. The year comes back as a training year (37 errors; Qwen3.5-2B: 32)

| Check | Label | Output |
| --- | --- | --- |
| 1. development-0007-01 | `Sept. 12, 2027` | `Sept. 12, 2021` |
| 2. development-0050-01 | `NOVEMBER 18, 2026` | `NOVEMBER 18, 2016` |
| 3. development-0016-02 | `11/13/27` | `11/13/24` |

Day and month are right in each case; the year is replaced by one from 2016 to 2025. The same happens with two-digit years.

### B. A day or month digit misread (15 errors; Qwen3.5-2B: 11)

| Check | Label | Output |
| --- | --- | --- |
| 4. development-0031-00 | `3/13/27` | `3/3/27` |
| 5. development-0057-02 | `november 8th, 2026` | `november 26th, 2026` |

### C. Upside-down photos (4 of Qwen3-VL-2B's 13 primary failures; Qwen3.5-2B: 5 of 14)

| Check | Field | Label | Output |
| --- | --- | --- | --- |
| 6. development-0016-02 | routing / check number | `116332675` / `4329` | `124332575` / `1113124` |
| 7. development-0034-00 | routing / payer address | `096110357` / `5083 Raven Rd, Newton, TX 86484` | `096110371` / `2000 Ravenna Rd, Newtown, TX 86414` |
| 8. development-0040-01 | figures / words | `327.14` / `…twenty seven and 14 cents` | `337.44` / `…twenty seven and 44 cents` |

When the photo is upside down, the MICR line and the printed fields fall apart together. The model also writes plausible text it did not read: a whole invented address.

### D. The cents misread in both amounts (5 of the 13 primary failures, 3 of them with the same wrong cents in both; Qwen3.5-2B: 6 of 14, all with the same wrong cents)

| Check | Label (figures / words) | Output (figures / words) |
| --- | --- | --- |
| 9. development-0023-02 | `20.72` / `TWENTY AND 72 CENTS` | `20.12` / `TWENTY AND 12 CENTS` |
| 10. development-0018-00 | `30 58/100` / `Thirty And 58 Cents` | `30 59/100` / `Thirty And 59 Cents` |
| 11. development-0029-01 | `865.67` / `…Sixty-five And 67/100` | `865.69` / `…Sixty-five And 69/100` |

The cents are misread once, then written the same way in both places. In the other two (0019-00, 0052-01) both amounts are wrong, but differently.
- **0029-01:** the words-only prompt read "67/100" correctly, so in single-amount mode this check passes.
- **0023-02 and 0018-00:** both single-amount prompts repeat the same wrong cents.

### E. Figure and word formats changed or garbled (amounts)

| Check | Label | Output |
| --- | --- | --- |
| 12. development-0037-01 | figures `90 93/100` | `9093/100` (space dropped: does not parse) |
| 13. development-0010-00 | figures `2 NO/100` | `2 W81/100` |
| 14. development-0035-02 | figures `6 00/100` | `6 And 00/100` (the words' habit in the figures) |
| 15. development-0005-00 | words `One 36/100 Dollars` (fraction without "and", an evaluation-only format) | `One Thirty Six Hundred Dollars` |

Item 15 is one of the two primary failures that come from the evaluation-only "fraction without and" format. The other is 0030-01, where "05/100" is read as "OS/100".

### F. Small printed text: digits and letters of the address and bank (payer address 18 errors, bank name 10; Qwen3.5-2B: 18 and 5)

| Check | Field | Label | Output |
| --- | --- | --- | --- |
| 16. development-0006-00 | payer address | `7602 Lake St` | `1602 Lake St` |
| 17. development-0041-02 | bank name | `Ivyley Bank` | `Ivley Bank` |

Of the 18 address errors, 13 change only digits (house number or ZIP code), 3 change digits and letters (including two largely invented addresses on hard photos), and 2 change only letters (state codes: `WY` read as `WV` or `NY`). Bank-name errors drop or change one letter of an invented name: `Sedgehurst` read as `Sedghurst`, `Sablemont` as `Salemont`.

### G. Handwritten words pulled toward familiar words (payee 25 errors, memo 27; Qwen3.5-2B: 24 and 24)

| Check | Field | Label | Output |
| --- | --- | --- | --- |
| 18. development-0002-02 | payee | `Millbrook Painting` | `Miss Brook Painting` |
| 19. development-0018-00 | memo | `points` | `parts` |

Payees come from the evaluation half of the name lists, which training never sees. The models replace them with nearby familiar words: `dover florist` as `lover florist`, `Edith` as `Elita`, `fern` as `first`. The memo `points` is misread on all 5 development checks that carry it, by both models: as `parts`, `Parts`, `first` and `power` (Qwen3-VL-2B), and as `Powers`, `plants` and `power` (Qwen3.5-2B). A word that is never read right may be a problem in its source image rather than in the model; it is worth looking at that CVL word.

### H. Plain paper: a field read from the wrong place

| Check | Field | Label | Output |
| --- | --- | --- | --- |
| 20. development-0048-02 | payee | `KAUR AND HUNT` | `DINNER` (the memo) |

On plain paper there are no printed field names. Here the memo was put in the payee field and the memo field was left null. Qwen3.5-2B's one invalid output was also on plain paper: an upside-down plain-paper check (0012-00). It put the memo, `plants`, in the payer name, which plain paper does not have, then repeated digits in the payer address until the token limit.

All errors of both models, with their split readings and camera settings, are in `runs/05/eval/errors-<model>.jsonl` (uncommitted).

## What the errors suggest

**In the generator:**

1. **Years.**
   - **What happens:** the models have learned that a year is one of 2016 to 2025. They write such a year even when the check says 2026 or 2027, which is a third of all date errors and most year errors.
   - **Why:** keeping 2026 and 2027 out of training is deliberate, but with only ten training years the model can guess the year instead of reading it.
   - **The change:** a wider spread of training years, still never 2026 or 2027, so the last digit of the year carries information. For example 1990 to 2025 plus 2028 to 2040. That needs a decision; see the question below.
2. **Upside-down photos.** At 3% of training they are too rare to learn from: primary accuracy on them is 2 or 3 of 7, against 95% elsewhere. One change in the generator: raise the share to 10 to 15%. The other is outside it: turn the image upright before reading (see the serving notes below).
3. **Unusual figure layouts.** "2 NO/100", "90 93/100" and "6.-" are each misread or reformatted at least once. More training examples of these layouts would help, especially the fraction forms with a space.
4. **The memo word `points`.** Both models misread it on every development check that carries it. Check that word's source image and label in the CVL index.
5. **Unseen names.** Payee and memo errors are mostly a real word replaced by a more familiar one. The evaluation names are new by design, so the remedy is more variety in training, not more of the same names. For example, a share of payees built from random syllables, so the model learns to copy letters rather than recall words.

**In the training:**

6. **More data.** The loss was still falling at the end of one pass over a quarter of the set. The full set will likely help the printed fields and the handwriting. It will not fix the years, because the full set has the same years.
7. **Copying.** About 6 to 8% of mismatched probes come back with one amount copied into the other, mostly when a single digit differs. That stays true when each amount is read alone. Training already has 19% mismatched checks; the "one digit changed" kind is the one to add more of.
8. **Image size.** Small printed text (house numbers, ZIP codes, bank names) is misread at the 1,280-token cap. A short comparison run at a higher cap, if memory allows, would show whether the cap is the cause.

**When the model is served:**

9. **Routing check digit.** All 11 wrong routing numbers fail the check digit. A served reading that fails it can be flagged as unreliable rather than passed on.
10. **Repetition limit.** The one invalid output was a repetition loop. A limit on repeated text, or a lower token limit for the full prompt (the longest correct answer is about 160 tokens), would end it sooner.
11. **Upright first.** An orientation check before reading, or reading both orientations and keeping the one that passes the routing check digit, would recover most upside-down checks.

## Question for the project owner

**Training years.** Brief 03 keeps 2026 and 2027 out of training, and training uses only 2016 to 2025. The trained models now write a 2016-to-2025 year for about a fifth of dated development checks. Should the generator widen the training years, for example to 1990–2025 and 2028–2040, still never 2026 or 2027? Or should the ten-year range stay, as a test of reading years never seen? This decides what the date accuracy will measure in the full training run.

## Files

- **Code:** `training/`
  - `examples.py`: examples and targets;
  - `images.py`: visual-token cap;
  - `sets.py`: set access, limited to training, development and probes;
  - `lora.py`: settings and target modules;
  - `model.py`: loading, GPU checks, patch embedding;
  - `train.py`;
  - `generate.py`;
  - `rules.py`: the Python port of the Node rules;
  - `scoring.py`;
  - `evaluate.py`.
- **Tests:**
  - `tests/test_training_rules.py`: the rules port against the Node fixtures;
  - `tests/test_training.py`: examples, targets, image limits, set access, LoRA coverage, scoring, schedule and batching, with no GPU and no real data.
- **Uncommitted:**
  - `models/05/<model>/adapter`: the adapters;
  - `runs/05/train/<model>/`: training logs and summaries;
  - `runs/05/generate/`: every output, with run summaries;
  - `runs/05/eval/`: scores and error files;
  - `runs/05/batch-check/`: the batched-against-single comparison.
