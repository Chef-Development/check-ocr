# Report 02: model speed, handwriting index, and writer splits

## Result

- **Speed:** both 2B models run on this GPU. With `flash-linear-attention` and `causal-conv1d` installed, Qwen3.5-2B trains 8.8 times faster than on the reference path (0.33 s per step instead of 2.90 s) and generates 41.9 tokens per second. No model has been chosen.
- **Index:** `checkgen/index.py` indexes 922,119 handwriting samples (NIST SD19, the CVL database, and the newly downloaded CVL Digit Strings). The NIST totals match the documentation exactly.
- **Splits:** sealed. The NIST eligibility rule in the brief yields only 135 writers, but the fixed sets need 760. The project owner chose a relaxed rule during the session (see "Decisions"). All 18 tests pass.

## Task A: model speed

Run: `HSA_ENABLE_DXG_DETECTION=1 python scripts/smoke_finetune.py --model <model>`, using report 01's settings: LoRA rank 16 (alpha 32) on `q_proj`, `k_proj`, `v_proj` and `o_proj` of the language model, vision tower frozen, bf16, batch size 2, 50 steps, and 1024 x 448 images (448 image tokens). The new measurement generates exactly 150 new tokens at batch size 1 with the cache on, with EOS suppressed until the 150th token. The figure is wall time per call, prefill of the image prompt included, averaged over 3 held-out images after the warm-up generation pass.

| Model | Path used | Seconds per training step | Peak GPU memory | Tokens per second, 150-token test | Trainable parameters |
| --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3.5-2B` | Reference PyTorch fallback for the 18 linear-attention layers (as in report 01) | 2.90 | 12.55 GB | 26.0 | 1,474,560 (6 of 24 layers have these projections) |
| `Qwen/Qwen3.5-2B` | Fast path: `flash-linear-attention` 0.6.1 and `causal-conv1d` 1.7.0 | 0.33 | 10.56 GB | 41.9 | 1,474,560 (6 of 24 layers) |
| `Qwen/Qwen3-VL-2B-Instruct` | Standard attention in all 28 layers (PyTorch SDPA, AOTriton backend) | 0.34 | 10.09 GB | 32.4 | 6,422,528 (28 of 28 layers) |

Seconds per step is the mean over steps 2 to 50. All three runs passed every check in the smoke test: 50 steps finished, the loss fell, memory stayed under 14 GB, and generation worked. Other numbers from the same runs:

| Measure | Qwen3.5-2B reference | Qwen3.5-2B fast | Qwen3-VL-2B |
| --- | --- | --- | --- |
| First training step | 10.2 s | 89.5 s (Triton compiles and tunes its kernels once) | 2.7 s |
| Each 150-token call | 6.16 / 5.90 / 5.22 s | 3.83 / 3.71 / 3.20 s | 4.50 / 4.74 / 4.64 s |
| Short generation, report 01's measure (8 images, up to 40 tokens) | 5.7 tok/s | 26.8 tok/s | 23.4 tok/s |
| Mean loss, steps 1-5 / 21-30 / 46-50 | 0.49 / 0.40 / 0.19 | 0.49 / 0.40 / 0.20 | 0.34 / 0.16 / 0.05 |
| Held-out outputs that parse as JSON / match exactly | 8 / 4 of 8 | 8 / 4 of 8 | 8 / 4 of 8 |
| Total parameters | 2,214,716,224 | 2,214,716,224 | 2,133,954,560 |

Notes:

- The loss and exact-match rows come from a 50-step toy task and say nothing about which model reads checks better.
- Trainable parameters differ because the brief puts the LoRA on the four standard attention projections only. Qwen3-VL has them in every layer; Qwen3.5 has them in only 6 of its 24 layers.
- On the reference path, short generation measured 5.7 tokens per second today against report 01's 2.4, with the same code and model. I did not find the cause.
- The fast path ran with no fallback messages, so all 18 linear-attention layers used the new kernels. Both packages were checked on the GPU before the run. The `flash-linear-attention` forward and backward passes ran. `causal-conv1d` matched a PyTorch reference to within 0.031 in bf16.

### Fast-path install (about 8 minutes of the 20 allowed)

- `flash-linear-attention` and `fla-core` are pure Python and Triton. They installed with `--no-deps` and worked on ROCm without changes. They add one dependency, `einops`.
- `causal-conv1d` has no ROCm wheel, so I built it from the PyPI source release. Two build failures had to be worked around:
  1. `/opt/rocm` on this machine holds only the WSL libraries, so `setup.py` could not read the HIP version (`TypeError: '<' not supported between instances of 'NoneType' and 'Version'`). Fix: `ROCM_PATH=/opt/rocm-7.2.1`.
  2. The build compiles for `--offload-arch=native`, which cannot detect the GPU under WSL (`cannot determine hip architecture: No GPU detected`). Fix: `HIP_ARCHITECTURES=gfx1201`.
- `torch.__version__` still contains `rocm7.2.1`. The exact commands are in `requirements.txt`.

## Task B: handwriting index

`python -m checkgen.index` writes `data/index/handwriting.csv` (one row per sample) and `data/index/summary.json`. Images stay inside the downloaded zip archives; each row names the archive and the member. Columns: dataset, writer ID, kind (`digit`, `upper`, `lower`, `word`, `digit_string`), label, archive, member, plus the NIST form field, the CVL text number, the language, and the dataset's own partition.

### NIST SD19

The `by_write` partition is organised by writer, but in the 2nd edition its PNGs carry no class files. Each image's class comes from the `.mit` origin files in `by_class`. The guide (section 6.4) says these list, for every `by_class` image, the `by_write` file it came from. Every one of the 814,255 `by_write` images received exactly one class.

| | Indexed | Documentation | Difference |
| --- | --- | --- | --- |
| Characters | 814,255 | 814,255 | none |
| Characters per partition and field (digit, upper, lower, Constitution) | | 1st edition guide, Table 5 | none in any of the 28 cells |
| Characters per class (62 classes) | | Table 6 | none in any class |
| Forms | 3,597 | 3,599 in Table 4 (hsf_0-4, 6, 7) | `hsf_3` has 598 forms with characters against 600 listed. The `hsf_page` archive has all 600 pages, so 2 pages had nothing segmented. |
| Writers | 3,596 | none stated (forms are counted) | One writer number has two forms in `hsf_7`. The guide says the number identifies the writer, so both forms count as one writer. |

By kind (from the checked class): 402,953 digits, 220,304 uppercase letters, and 190,998 lowercase letters. The letter counts include the Constitution paragraph, which holds both cases.

**Coverage.** Eligible means at least 5 samples of every digit and at least 1 of every uppercase and every lowercase letter. Letters from any box on the form count.

| Rule | Writers |
| --- | --- |
| At least 5 of every digit | 3,302 |
| Every uppercase letter at least once | 809 |
| Every lowercase letter at least once | 349 |
| **Eligible (brief's rule)** | **135** (66 if the Constitution box is not counted) |
| At least 5 of every digit and all 26 capitals | 771 |
| At least 5 of every digit and every letter in at least one case (rule used, see "Decisions") | 2,296 |

The letters most often missing entirely from a writer are lowercase j (1,440 writers), q (957), i (955), y (914), p (820) and g (782), then capital K (766).

### CVL database

| | Indexed | Documentation |
| --- | --- | --- |
| Writers | 310 | 310 (readme, Zenodo). The paper says 311; version 1.1 merged two IDs. |
| Word images | 99,904 | 99,904 (paper) |
| Pages with words | 1,598 | 1,604 forms (27 writers x 7 + 283 x 5). The readme says one writer left two pages blank; the other 4 pages also hold no word images. |
| English words / German words | 84,514 / 15,390 | |

- **Transcriptions** come from the word file names (`<writer>-<text>-<line>-<word>-<transcription>.tif`). They agree with the XML ground truth for 99,902 of 99,904 words; the 2 differences are both in the German text.
- **Text numbers in the file names are 1, 2, 3, 4, 6, 7 and 8.** Text 6 is the German Goethe text, which is "Text 5" in the paper and readme: the paper's Figure 3 shows page `0901-6`, which holds "Verweile". The index marks text 6 as German. Text 3 is the English Wikipedia text about the Mailüfterl and keeps its few German names (Mailüfterl, Binär, Volltransistor-Rechenautomat), marked English.
- **Size of the English vocabulary:** 351 distinct words ignoring case (362 with case). Leaving out hyphenated fragments, apostrophe forms, "1955" and words with umlauts leaves 282.

How often the check words appear per writer, over the 310 writers with English text:

| Word | Writers with it | Per writer (mean; min-max) |
| --- | --- | --- |
| one | 308 | 1.9; 0-2 |
| thousand | 27 | 0.09; 0-1 (only in the two texts that 27 writers wrote) |
| and | 310 | 6.6; 4-13 |
| no | 27 | 0.09; 0-1 |
| only | 310 | 1.0; 1-1 |
| two to nineteen, twenty to ninety, hundred, dollars, cents | 0 | 0 |

CVL supplies almost none of the words used to write amounts. See question 2.

### CVL Digit Strings

Downloaded from the official Zenodo record 1492173, which the CVL competition page links to. The MD5 of both archives matches the record, and the dataset is added to `datasets.md`.

| | Indexed | Documentation |
| --- | --- | --- |
| Training images | 1,262 | 1,262 |
| Training writers | 127 | "about 120" |
| All images (train + eval archives) | 7,960 | 7,800 (HDRC 2013 paper: 26 strings from each of 303 writers) |
| Writer IDs | 308 | 303 writers (paper) |
| Distinct strings | 26 | 26 |

File names are `<digit string>-<ID>-<string number>.png`. The readme calls the middle number "an unique ID". Each ID has at most one image of each string, which fits one ID per writer.

**Are these the CVL database's writers, with the same IDs?** The documentation does not say:

- The HDRC 2013 paper and page say the digit database was collected "mostly among students of the Vienna University of Technology and of an Austrian secondary school" from 303 writers. They do not mention the CVL database.
- The CVL database paper, readme and page do not mention digits, and do not say who the writers were.
- The data strongly suggests a link: all 308 digit-string IDs also occur among the CVL database's 310 IDs, and both use the same range (1 to 1139). No document confirms that an ID means the same person in both.

So, as the brief says, CVL Digit Strings writers go to training only (see question 1).

## Task C: writer splits

`python -m checkgen.splits --rule either-case` was run once. The seed was drawn from `secrets.token_hex(32)` (the operating system's random source) and stored in `data/seal/seed.txt` with permissions 600. It was not printed. One manifest per set went to `data/manifests/`, and `manifests.sha256` is committed.

| Set | NIST writers (plain-paper) | CVL writers | CVL Digit Strings writers |
| --- | --- | --- | --- |
| Holdout | 220 (20) | 60 | 0 |
| Test | 180 (0) | 50 | 0 |
| Development | 60 (5) | 20 | 0 |
| Calibration | 300 (0) | 30 | 0 |
| Training | 1,536 (0) | 150 | 308 |

How the split works:

- **Draws.** Eligible NIST writers and CVL writers are each shuffled once, with separate generators derived from the seed, then cut into sets in the order above.
- **Order.** Each manifest lists NIST writers in that fixed order. Plain-paper writers sit at evenly spread positions (every 11th in the holdout, every 12th in development), so any leading part of the order carries its share.
- **Pairing.** Each NIST writer is paired with a CVL writer of the same set, round-robin, so every CVL writer in a fixed set is used: 3 or 4 times each in holdout and test, 3 in development, 10 in calibration, and 10 or 11 in training.
- **Sealing.** The holdout manifest was hashed in memory before writing and has not been opened since. Running the script again reproduced the same holdout hash; the script refuses to replace a sealed holdout with a different one. The other four manifests match their hashes, and no writer appears in two of them.

**Tests:** `python -m unittest` ran 18 tests: **OK**. They use a fixed test seed, a synthetic index and temporary folders. They show that:

- no writer is in two sets;
- every set has the right size, including the plain-paper counts;
- only eligible writers are used (writers one digit short, missing a capital or missing a small letter are excluded, as is a CVL writer with only German);
- the same seed gives the same manifests byte for byte, and another seed gives a different holdout;
- pairs stay inside their set;
- digit-string writers stay in training;
- too few writers is an error;
- the seed file is created with permissions 600 and reused;
- the hash file matches the manifests, carries no writer IDs, and guards the sealed holdout.

## Decisions taken during the session

- **NIST eligibility.** The brief's rule gave 135 writers, too few to fill even the holdout. The project owner chose "at least 5 of every digit, and every letter in at least one case (uppercase or lowercase)", which gives 2,296 writers. A writer may therefore lack, say, a lowercase j but have a capital J, and the generator will need to handle that. The rule is a named option in the code (`brief`, `uppercase`, `either-case`), and `manifests.sha256` records which one was used.

## Workarounds

1. **GPU access under WSL2.** Torch found no GPU (`No HIP GPUs are available`) until `HSA_ENABLE_DXG_DETECTION=1` was set. Report 01 does not mention it. It is now in the smoke script's docstring.
2. **`pip download` of `causal-conv1d`** started installing a CUDA build of torch into an isolated build environment. I stopped it and used `--no-build-isolation` with the source release. The two build fixes are under "Fast-path install".
3. **NIST `.mit` file names.** The `.mit` files write image numbers of 100 and above with six digits (`d3600_46_000107.png`), but the PNGs use five (`d3600_46_00107.png`). The indexer reads the number as an integer, following the guide's naming rule (`<mis name>_<index from 00000>.png`). With this, every reference resolves and every image has one class.
4. **CVL XML.** 6 of the 1,604 XML files carry no word text, so transcriptions come from the file names, checked against the XML where it exists.
5. **Smoke script.** It gained the 150-token test and a `--run-suffix` option, so the reference and fast runs of the same model keep separate result folders under `runs/smoke/`.

## Questions for the project owner

1. **Are the CVL Digit Strings writers the same people as the CVL database writers?** The documentation does not say, but every digit-string ID is also a CVL database ID. Right now all digit strings are in training. If an ID means the same person in both, 59 of the 60 holdout cursive writers also have digit strings in training: same person, different kind of writing. That is a leak, but a mild one. Choosing "treat them as the same" moves 159 of the 308 digit-string writers out of training. It does not change the NIST or CVL sets, and the holdout manifest changes only by adding digit-string rows. Should I treat them as the same people (the cautious choice)? Or should someone ask the CVL authors? The contact on their pages is `hdrc@cvl.tuwien.ac.at`.
2. **Where should handwritten amount words come from?** CVL has none of "two" to "ninety", "hundred", "dollars" or "cents" in cursive, only "one", "and" and "only" for most writers. The written-out amount line on a check therefore cannot be built from CVL words. Options: write amounts in hand-printed NIST letters; build cursive words from another dataset, such as IAM, which needs a registration; or accept that the training data has no cursive amounts.
