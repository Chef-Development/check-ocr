"""Training helpers: examples, image limits, set access, LoRA targets, scoring and the schedule.

No GPU, model weights or rendered sets are needed: labels are synthetic and the tokenizer is a stub.
"""

import collections
import json
import re
import tempfile
import unittest
from pathlib import Path

from training import examples, images, lora, scoring, sets

FIELDS = examples.field_order()


def label(**changes):
    base = {
        "routing_number": "011000015", "account_number": "123456789", "check_number": "1042",
        "amount_numeric": "1,250.00", "amount_written": "One Thousand Two Hundred Fifty and 00/100",
        "date": "March 3, 2027", "payee": "Mary  Norman", "payer_name": "Hill Windows",
        "payer_address": "8289 Beech Lane\nHarrisburg, OH 48446", "bank_name": "Bank of Briarwick",
        "memo": None, "signature_present": True, "amount_cents": 125000, "date_iso": "2027-03-03",
        "mismatch": None, "unseen_format": None, "style": {"family": "development-01"},
        "unit": {"set": "development", "position": 3, "check": 1},
    }
    base.update(changes)
    return base


def quad(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


# A 1,600 x 1,200 photo with the three located things far apart.
GEOMETRY = {"image_size": [1600, 1200], "boxes": {
    "micr_line": quad(200, 1000, 1300, 1040), "amount_numeric": quad(1200, 400, 1400, 450),
    "amount_written": quad(200, 520, 1000, 570)}}


def output(lab, **changes):
    out = {k: lab[k] for k in FIELDS}
    out.update(changes)
    return out


class PromptAndFieldTests(unittest.TestCase):
    def test_field_order_follows_the_pipeline(self):
        self.assertEqual(FIELDS, [
            "routing_number", "account_number", "check_number", "amount_numeric", "amount_written",
            "date", "payee", "payer_name", "payer_address", "bank_name", "memo", "signature_present",
        ])

    def test_prompts_come_from_the_node_file(self):
        prompts = examples.load_prompts()
        node = json.loads((examples.REPO / "node" / "prompts.json").read_text())
        self.assertEqual(prompts, node)
        self.assertEqual(set(examples.MODES), set(prompts))

    def test_missing_prompt_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "prompts.json"
            p.write_text(json.dumps({"full": "x", "amount_numeric": "y"}))
            with self.assertRaises(ValueError):
                examples.load_prompts(p)

    def test_messages_put_the_image_first(self):
        content = examples.messages("Read this check")[0]["content"]
        self.assertEqual([c["type"] for c in content], ["image", "text"])
        self.assertEqual(content[1]["text"], "Read this check")


class ModeChoiceTests(unittest.TestCase):
    def test_choice_is_a_pure_function_of_seed_check_and_pass(self):
        a = [examples.choose_mode(0, f"training-{i:04d}-00", 0) for i in range(200)]
        self.assertEqual(a, [examples.choose_mode(0, f"training-{i:04d}-00", 0) for i in range(200)])
        self.assertNotEqual(a, [examples.choose_mode(1, f"training-{i:04d}-00", 0) for i in range(200)])
        self.assertNotEqual(a, [examples.choose_mode(0, f"training-{i:04d}-00", 1) for i in range(200)])

    def test_shares_are_forty_and_four_times_fifteen(self):
        self.assertEqual(examples.MODES, ("full", "locate", "micr_crop", "amount_numeric_crop", "amount_written_crop"))
        self.assertEqual(examples.WEIGHTS, (0.4, 0.15, 0.15, 0.15, 0.15))
        n = 20000
        counts = collections.Counter(examples.choose_mode(0, f"c{i}", 0) for i in range(n))
        for mode, weight in zip(examples.MODES, examples.WEIGHTS):
            self.assertAlmostEqual(counts[mode] / n, weight, delta=0.015)


class TargetTests(unittest.TestCase):
    def test_full_target_holds_every_field_in_order_with_nulls(self):
        lab = label()
        text = examples.target(lab, "full", FIELDS)
        self.assertEqual(list(json.loads(text)), FIELDS)
        self.assertEqual(json.loads(text), {k: lab[k] for k in FIELDS})
        self.assertIn('"memo": null', text)
        self.assertIn('"signature_present": true', text)
        self.assertNotIn("amount_cents", text)

    def test_crop_targets(self):
        lab = label()
        self.assertEqual(json.loads(examples.target(lab, "amount_numeric_crop", FIELDS)), {"amount_numeric": "1,250.00"})
        self.assertEqual(json.loads(examples.target(lab, "amount_written_crop", FIELDS)),
                         {"amount_written": "One Thousand Two Hundred Fifty and 00/100"})
        micr = examples.target(lab, "micr_crop", FIELDS)
        self.assertEqual(list(json.loads(micr)), ["routing_number", "account_number", "check_number"])
        self.assertEqual(json.loads(micr)["check_number"], "1042")

    def test_text_is_copied_exactly(self):
        lab = label(payee="o'brien, “ann”", amount_numeric="$ 19.66")
        out = json.loads(examples.target(lab, "full", FIELDS))
        self.assertEqual(out["payee"], "o'brien, “ann”")
        self.assertEqual(out["amount_numeric"], "$ 19.66")
        self.assertEqual(out["payer_address"], "8289 Beech Lane\nHarrisburg, OH 48446")

    def test_bad_labels_are_refused(self):
        with self.assertRaises(ValueError):
            examples.target(label(signature_present=None), "full", FIELDS)
        with self.assertRaises(ValueError):
            examples.target(label(check_number=1042), "full", FIELDS)
        lab = label()
        del lab["memo"]
        with self.assertRaises(KeyError):
            examples.target(lab, "full", FIELDS)


class StubTokenizer:
    """One token per character, with <|im_end|> as a single special token."""

    def __call__(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            if text.startswith(examples.END, i):
                ids.append(0)
                i += len(examples.END)
            else:
                ids.append(ord(text[i]))
                i += 1
        return {"input_ids": ids}

    def convert_tokens_to_ids(self, token):
        return 0 if token == examples.END else None


class TokenLayoutTests(unittest.TestCase):
    def test_answer_ends_with_the_end_of_turn_token(self):
        ids = examples.answer_ids(StubTokenizer(), '{"a": 1}')
        self.assertEqual(ids[-1], 0)
        self.assertEqual(len(ids), len('{"a": 1}') + 1)

    def test_loss_covers_only_the_answer(self):
        ids, labels = examples.join([5, 6, 7], [8, 9, 0])
        self.assertEqual(ids, [5, 6, 7, 8, 9, 0])
        self.assertEqual(labels, [-100, -100, -100, 8, 9, 0])


class ImageLimitTests(unittest.TestCase):
    def test_limits(self):
        self.assertEqual(images.MAX_PIXELS, 1280 * 32 * 32)
        self.assertEqual(images.processor_size(), {"longest_edge": 1310720, "shortest_edge": 65536})

    def test_cap_holds_for_every_size(self):
        for w in range(600, 4200, 97):
            for h in range(400, 3200, 89):
                t = images.visual_tokens(w, h)
                self.assertLessEqual(t, images.MAX_VISUAL_TOKENS, (w, h))
                if w * h >= 2 * images.MAX_PIXELS:
                    self.assertGreater(t, 0.85 * images.MAX_VISUAL_TOKENS, (w, h))

    def test_matches_the_processor_arithmetic(self):
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

        for w, h in [(1766, 1324), (1285, 964), (1875, 1406), (900, 700), (3000, 1200), (200, 150)]:
            ph, pw = smart_resize(h, w, factor=32, min_pixels=images.MIN_PIXELS, max_pixels=images.MAX_PIXELS)
            self.assertEqual(images.resized(w, h), (pw, ph), (w, h))

    def test_a_typical_check_photo(self):
        self.assertEqual(images.resized(1766, 1324), (1312, 960))
        self.assertEqual(images.visual_tokens(1766, 1324), 41 * 30)


class SetAccessTests(unittest.TestCase):
    def test_test_calibration_and_holdout_are_refused(self):
        for name in ("test", "calibration", "holdout", "../test"):
            with self.assertRaises(PermissionError):
                sets.load(name, root="/nonexistent")

    def test_load_and_select(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "training"
            folder.mkdir()
            rows = [label(unit={"set": "training", "position": p, "check": c}) for p in (1, 2, 3) for c in range(4)]
            rows[5]["style"] = {"family": "plain_paper"}
            (folder / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            loaded = sets.load("training", root=d)
            self.assertEqual(loaded[0]["id"], "training-0001-00")
            self.assertTrue(loaded[0]["image"].endswith("training/training-0001-00.jpg"))
            self.assertEqual([r["id"] for r in sets.first_units(loaded, 2)][-1], "training-0002-03")
            self.assertEqual(len(sets.first_units(loaded, 2)), 8)
            self.assertEqual([r["id"] for r in sets.one_per_unit(loaded)],
                             ["training-0001-00", "training-0002-00", "training-0003-00"])
            self.assertEqual([sets.is_plain_paper(r) for r in loaded].count(True), 1)


def module_names(model_type):
    """Linear-layer names as each model has them (layer kinds from the models' configs)."""
    names = []
    if model_type == "qwen3_5":
        for i in range(24):
            p = f"model.language_model.layers.{i}."
            if i % 4 == 3:
                names += [p + f"self_attn.{k}" for k in ("q_proj", "k_proj", "v_proj", "o_proj")]
            else:
                names += [p + f"linear_attn.{k}" for k in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")]
            names += [p + f"mlp.{k}" for k in ("gate_proj", "up_proj", "down_proj")]
    else:
        for i in range(28):
            p = f"model.language_model.layers.{i}."
            names += [p + f"self_attn.{k}" for k in ("q_proj", "k_proj", "v_proj", "o_proj")]
            names += [p + f"mlp.{k}" for k in ("gate_proj", "up_proj", "down_proj")]
    names += [f"model.visual.blocks.{i}.attn.qkv" for i in range(24)] + [f"model.visual.blocks.{i}.attn.proj" for i in range(24)]
    names += ["model.visual.merger.linear_fc1", "lm_head"]
    return names


class LoraTargetTests(unittest.TestCase):
    def test_qwen3_5_covers_every_layer(self):
        chosen = lora.covered(module_names("qwen3_5"), "qwen3_5")
        self.assertEqual(lora.summary(chosen), {
            "linear_attn.in_proj_qkv": 18, "linear_attn.in_proj_z": 18, "linear_attn.out_proj": 18,
            "self_attn.k_proj": 6, "self_attn.o_proj": 6, "self_attn.q_proj": 6, "self_attn.v_proj": 6,
        })
        layers = {int(re.search(r"layers\.(\d+)\.", n)[1]) for n in chosen}
        self.assertEqual(layers, set(range(24)))

    def test_qwen3_vl_covers_every_layer(self):
        chosen = lora.covered(module_names("qwen3_vl"), "qwen3_vl")
        self.assertEqual(lora.summary(chosen), {f"self_attn.{k}": 28 for k in ("k_proj", "o_proj", "q_proj", "v_proj")})

    def test_vision_mlp_and_head_are_left_out(self):
        for model_type in ("qwen3_5", "qwen3_vl"):
            chosen = lora.covered(module_names(model_type), model_type)
            self.assertFalse([n for n in chosen if "visual" in n or "mlp" in n or "lm_head" in n or "in_proj_a" in n or "in_proj_b" in n])

    def test_shared_settings(self):
        self.assertEqual(lora.SETTINGS["rank"], 16)
        with self.assertRaises(ValueError):
            lora.target_pattern("llama")


class ScoringTests(unittest.TestCase):
    def test_a_perfect_reading(self):
        lab = label()
        r = scoring.score_full(lab, output(lab))
        self.assertTrue(all(v for k, v in r.items() if k != "invalid"), r)
        self.assertFalse(r["invalid"])

    def test_invalid_output_is_wrong_everywhere_even_for_null_labels(self):
        lab = label()
        for text in ('```json\n{"a": 1}\n```', "[1, 2]", "", '{"routing_number": "011000015"'):
            out = scoring.parse(text)
            self.assertIsNone(out)
            r = scoring.score_full(lab, out)
            self.assertTrue(r["invalid"])
            self.assertFalse(any(v for k, v in r.items() if k != "invalid"))
            self.assertFalse(r["memo"])  # the label is null, but nothing was read

    def test_unfence_is_only_for_the_informational_base_row(self):
        self.assertEqual(scoring.unfence('```json\n{"a": 1}\n```'), '{"a": 1}')
        self.assertEqual(scoring.unfence('```\n{"a": 1}\n```'), '{"a": 1}')
        self.assertEqual(scoring.unfence('{"a": 1}'), '{"a": 1}')
        self.assertEqual(scoring.unfence('```json\n{"a": 1}\n``` and ```x```'), '```json\n{"a": 1}\n``` and ```x```')
        self.assertIsNone(scoring.parse('```json\n{"a": 1}\n```'))  # the rule itself is unchanged

    def test_digits_must_be_exact(self):
        lab = label()
        for wrong in ("011 000 015", "11000015", 11000015, None):
            self.assertFalse(scoring.score_full(lab, output(lab, routing_number=wrong))["routing_number"], wrong)

    def test_null_labels(self):
        lab = label(routing_number=None, account_number=None, check_number=None, style={"family": "plain_paper"})
        self.assertTrue(scoring.score_full(lab, output(lab))["primary"])
        self.assertFalse(scoring.score_full(lab, output(lab, routing_number="011000015"))["routing_number"])
        out = output(lab)
        del out["memo"]  # a missing key is not a null
        self.assertFalse(scoring.score_full(lab, out)["memo"])

    def test_amount_reads_words_first(self):
        lab = label()
        # Words right, figures wrong: the amount is right (the figures field is not).
        r = scoring.score_full(lab, output(lab, amount_numeric="1,350.00"))
        self.assertTrue(r["amount"])
        self.assertFalse(r["amount_numeric"])
        # Words wrong, figures right: the amount is wrong, as the words come first.
        r = scoring.score_full(lab, output(lab, amount_written="One Thousand Two Hundred Fifteen and 00/100"))
        self.assertFalse(r["amount"])
        self.assertFalse(r["primary"])
        # Words absent: the figures decide.
        self.assertTrue(scoring.score_full(lab, output(lab, amount_written=None))["amount"])
        # Words present but unreadable: no fallback to the figures.
        self.assertFalse(scoring.score_full(lab, output(lab, amount_written="One Thousnd"))["amount"])

    def test_amounts_compare_by_value(self):
        lab = label()
        r = scoring.score_full(lab, output(lab, amount_numeric="$1250.00", amount_written="ONE THOUSAND TWO HUNDRED FIFTY AND NO/100"))
        self.assertTrue(r["amount_numeric"] and r["amount_written"] and r["amount"])
        self.assertFalse(r["amount_numeric_strict"] or r["amount_written_strict"])

    def test_mismatched_label_scores_against_the_words(self):
        lab = label(amount_numeric="125.00", mismatch="factor_of_ten")
        r = scoring.score_full(lab, output(lab))
        self.assertTrue(r["amount"] and r["amount_numeric"])
        r = scoring.score_full(lab, output(lab, amount_numeric="1,250.00"))
        self.assertTrue(r["amount"])
        self.assertFalse(r["amount_numeric"])

    def test_dates(self):
        lab = label()
        self.assertTrue(scoring.score_full(lab, output(lab, date="3/3/2027"))["date"])
        self.assertFalse(scoring.score_full(lab, output(lab, date="3/3/2027"))["date_strict"])
        self.assertFalse(scoring.score_full(lab, output(lab, date="3/4/2027"))["date"])
        lab = label(date=None, date_iso=None)
        self.assertTrue(scoring.score_full(lab, output(lab))["date"])
        self.assertFalse(scoring.score_full(lab, output(lab, date="3/3/2027"))["date"])

    def test_payee_folds_case_and_spaces(self):
        lab = label()
        r = scoring.score_full(lab, output(lab, payee="MARY NORMAN "))
        self.assertTrue(r["payee"])
        self.assertFalse(r["payee_strict"])
        self.assertTrue(scoring.score_full(lab, output(lab))["payee_strict"])
        self.assertFalse(scoring.score_full(lab, output(lab, payee="Mary Normen"))["payee"])

    def test_signature_must_be_a_boolean(self):
        lab = label()
        self.assertFalse(scoring.score_full(lab, output(lab, signature_present="true"))["signature_present"])

    def test_split_prompts(self):
        lab = label()
        full = scoring.score_full(lab, output(lab, amount_written="wrong"))
        r = scoring.score_split(lab, {"amount_numeric": "1,250.00"}, {"amount_written": "one thousand two hundred fifty and 00/100"}, full)
        self.assertTrue(r["amount"] and r["primary"])
        r = scoring.score_split(lab, {"amount_numeric": "1,250.00"}, None, full)
        self.assertTrue(r["amount"])  # the words prompt gave nothing, so the figures decide
        self.assertTrue(r["invalid_words"])
        bad_routing = scoring.score_full(lab, output(lab, routing_number="011000016"))
        self.assertFalse(scoring.score_split(lab, {"amount_numeric": "1,250.00"}, None, bad_routing)["primary"])

    def test_probe_outcomes(self):
        lab = label(amount_numeric="125.00", mismatch="factor_of_ten")  # words say 1,250.00
        words = lab["amount_written"]
        cases = {
            ("125.00", words): "as_written",
            ("1,250.00", words): "figures_copied_from_words",
            ("125.00", "One Hundred Twenty Five and 00/100"): "words_copied_from_figures",
            ("12.50", "twelve and 50/100"): "agree_on_other",
            ("125.00", "One Thousand Two Hundred Fifteen and 00/100"): "disagree_misread",
            ("125.00", None): "unreadable",
            ("12 5", words): "unreadable",
        }
        for (fig, w), outcome in cases.items():
            self.assertEqual(scoring.probe_outcome(lab, fig, w), outcome, (fig, w))

    def test_tally(self):
        t = scoring.tally([{"a": True, "b": False}, {"a": False}, {"a": True, "b": True}], ["a", "b"])
        self.assertEqual(t, {"a": [2, 3], "b": [1, 2]})


class ScheduleTests(unittest.TestCase):
    def test_warm_up_then_cosine(self):
        from training.train import lr_at

        self.assertAlmostEqual(lr_at(1, 100, 4, 1.0), 0.25)
        self.assertAlmostEqual(lr_at(4, 100, 4, 1.0), 1.0)
        self.assertAlmostEqual(lr_at(52, 100, 4, 1.0), 0.5)
        self.assertAlmostEqual(lr_at(100, 100, 4, 1.0), 0.0)
        lrs = [lr_at(s, 100, 4, 1.0) for s in range(4, 101)]
        self.assertEqual(lrs, sorted(lrs, reverse=True))

    def test_each_check_once_per_pass(self):
        from training.train import build_items

        rows = [{**label(geometry=GEOMETRY), "id": f"training-{i:04d}-00"} for i in range(50)]
        items = build_items(rows, 2, 0)
        self.assertEqual(len(items), 100)
        for p, half in enumerate((items[:50], items[50:])):
            self.assertEqual(sorted(r["id"] for r, _, _ in half), sorted(r["id"] for r in rows))
            self.assertTrue(all(q == p for _, _, q in half))
        self.assertEqual([(r["id"], m) for r, m, _ in items], [(r["id"], m) for r, m, _ in build_items(rows, 2, 0)])
        self.assertNotEqual([r["id"] for r, _, _ in items[:50]], [r["id"] for r in rows])
        self.assertNotEqual([m for _, m, _ in items[:50]], [m for _, m, _ in items[50:]])

    def test_collate_pads_to_the_right(self):
        import torch

        from training.train import collate

        def ex(n):
            return {
                "input_ids": torch.arange(1, n + 1), "labels": torch.full((n,), 7), "attention_mask": torch.ones(n, dtype=torch.long),
                "pixel_values": torch.zeros(4, 3), "image_grid_thw": torch.tensor([[1, 2, 2]]), "mm_token_type_ids": torch.ones(n, dtype=torch.long),
            }

        b = collate([ex(3), ex(5)], pad=99)
        self.assertEqual(b["input_ids"].tolist(), [[1, 2, 3, 99, 99], [1, 2, 3, 4, 5]])
        self.assertEqual(b["labels"][0].tolist(), [7, 7, 7, -100, -100])
        self.assertEqual(b["attention_mask"][0].tolist(), [1, 1, 1, 0, 0])
        self.assertEqual(b["mm_token_type_ids"][0].tolist(), [1, 1, 1, 0, 0])
        self.assertEqual(tuple(b["pixel_values"].shape), (8, 3))


if __name__ == "__main__":
    unittest.main()
