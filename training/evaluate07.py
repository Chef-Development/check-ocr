"""Score brief 07's fixed reading (mode D) beside report 06's modes A and B (no GPU).

    python -m training.evaluate07

Reads report 06's runs (runs/06/generate/<model>/{development,probes}.jsonl: modes A and B) and
brief 07's (runs/07/generate/<model>/{development,probes}.jsonl: mode D, with its own whole-photo
reading). Writes runs/07/eval/results.json, tables.md and errors-D.jsonl.

Mode D, the fixed three-step reading:
1. upright first: when the model's boxes say the photo is upside down, the photo is turned by 180
   degrees and read again from the start (whole photo, locate, crops);
2. each amount crop is kept clear of the model's box for the other amount (training's shrink rule);
3. the bank numbers are read twice, from the whole photo and from the MICR crop. The crop
   reading is served; whether the two agree is recorded.
"""

import collections
import json
import statistics
import sys

from training import crops, evaluate as ev, reading, scoring, sets
from training.rules import numeric_cents, routing_valid, written_cents
from training.sets import REPO

MODEL = ev.MODEL
GEN06 = REPO / "runs" / "06" / "generate" / MODEL
GEN07 = REPO / "runs" / "07" / "generate" / MODEL
OUT = REPO / "runs" / "07" / "eval"
MODES = ("A", "B", "D")
NAMES = {"A": "A: whole photo", "B": "B: three steps (report 06)", "D": "D: three steps, fixed"}
SHEET_FIELDS = ("amount_numeric", "amount_written", "routing_number", "account_number")


def fixed_reading(steps):
    """(fields, kept, bank readings, seconds, whole-photo text) for one check read in mode D."""
    turned = steps["D:orient"]["upside_down"]
    full = steps["D:full"] if turned else steps["full"]
    crop_texts = {task: steps[f"D:{task}"]["output"] for task in crops.CROP_TASKS}
    fields, kept = reading.merge(full["output"], crop_texts)
    bank = reading.bank_readings(full["output"], crop_texts["micr_crop"])
    seconds = steps["full"]["seconds"] + steps["locate"]["seconds"]
    if turned:
        seconds += steps["D:full"]["seconds"] + steps["D:locate"]["seconds"]
    seconds += sum(steps[f"D:{t}"]["seconds"] for t in crops.CROP_TASKS)
    return fields, kept, bank, seconds, full["output"]


def score_mode(labels, by_check, mode):
    """{check id: scores} for one mode; D adds the bank readings and the accept decision."""
    out = {}
    for cid, steps in by_check.items():
        lab = labels[cid]
        if mode == "D":
            fields, kept, bank, seconds, _ = fixed_reading(steps)
        else:
            fields, kept, seconds = ev.readings(steps, mode)
            bank = None
        s = scoring.score_full(lab, fields)
        s.update(seconds=seconds, fields=fields, kept=kept,
                 repeated=bool(steps["full"].get("repeated")), cut_off=bool(steps["full"].get("cut_off")))
        if bank is not None:
            s["bank"] = bank
            s["passes"], s["why"] = reading.accept(fields, bank, sets.is_plain_paper(lab))
        out[cid] = s
    return out


def amounts_review(fields):
    """Whether the two amounts send a check to review: either does not parse, or they disagree."""
    f, w = numeric_cents(scoring.get(fields, "amount_numeric")), written_cents(scoring.get(fields, "amount_written"))
    return f is None or w is None or f != w


def honest_reviews(labels, scores):
    """On checks whose two amounts honestly agree: how many go to review for their amounts, and why."""
    c = collections.Counter()
    for cid, s in scores.items():
        lab = labels[cid]
        if lab["amount_numeric"] is None or lab["amount_written"] is None or lab["mismatch"] is not None:
            continue
        c["honest"] += 1
        if amounts_review(s["fields"]):
            c["review"] += 1
            c["figures wrong"] += not s["amount_numeric"]
            c["words wrong"] += not s["amount_written"]
    return dict(c)


def bank_table(labels, scores):
    """Per bank field, on checks with a MICR line: agreement of the two readings and which is right."""
    out = {}
    for name in reading.BANK_FIELDS:
        c = collections.Counter()
        for cid, s in scores.items():
            lab = labels[cid]
            if sets.is_plain_paper(lab):
                continue
            b = s["bank"][name]
            whole_ok, crop_ok = b["whole"] == lab[name], b["crop"] == lab[name]
            c["checks"] += 1
            if b["agree"]:
                c["agree"] += 1
                c["agree, both right"] += crop_ok
                c["agree, both wrong"] += not crop_ok
            else:
                c["differ"] += 1
                c["differ, crop right"] += crop_ok and not whole_ok
                c["differ, whole right"] += whole_ok and not crop_ok
                c["differ, neither right"] += not crop_ok and not whole_ok
            if name == "routing_number":
                c["crop wrong"] += not crop_ok
                c["crop wrong, fails check"] += (not crop_ok) and not routing_valid(b["crop"])
        out[name] = dict(c)
    return out


def accept_table(labels, scores):
    """The accept decision on the standard checks: passes, passes all correct, and what was wrong."""
    c, wrong_passes, reasons = collections.Counter(), [], collections.Counter()
    for cid, s in sorted(scores.items()):
        lab = labels[cid]
        if sets.is_plain_paper(lab):
            continue
        c["checks"] += 1
        if not s["passes"]:
            for w in s["why"]:
                reasons[w] += 1
            continue
        c["pass"] += 1
        if s["primary"]:
            c["pass, primary right"] += 1
        else:
            wrong = [k for k in ("routing_number", "account_number", "amount") if not s[k]]
            wrong_passes.append({"id": cid, "wrong": wrong,
                                 "label": {k: lab[k] for k in ("routing_number", "account_number", "amount_numeric",
                                                               "amount_written")},
                                 "read": {k: scoring.get(s["fields"], k) for k in ("routing_number", "account_number",
                                                                                   "amount_numeric", "amount_written")},
                                 "mismatch": lab["mismatch"]})
        c["pass, other fields wrong"] += s["primary"] and not all(
            s[k] for k in ("check_number", "date", "payee", "signature_present"))
    return {"counts": dict(c), "wrong_passes": wrong_passes, "not_passed_because": dict(reasons)}


def fix_effects(labels, by_check, scores):
    """What each fix changed on development, check by check (D against B)."""
    turned = {cid for cid, st in by_check.items() if st["D:orient"]["upside_down"]}
    shrunk = collections.Counter()
    out = {"turned": [], "shrunk": [], "other_changes": []}
    for cid, st in sorted(by_check.items()):
        lab = labels[cid]
        sb, sd = scores["B"][cid], scores["D"][cid]
        for task in ("amount_numeric_crop", "amount_written_crop"):
            f = st[f"D:{task}"].get("shrink", 1.0)
            if st[f"D:{task}"]["rect"] is None:
                continue
            shrunk[(task, "bare box still reaches the other" if f is None else f"margin x{f}")] += 1
        changed = {k: (sb[k], sd[k]) for k in ("primary", "routing_number", "account_number", "check_number",
                                                "amount", "amount_numeric", "amount_written", "date", "payee",
                                                "memo") if sb[k] != sd[k]}
        rec = {"id": cid, "changed": changed, "upside_down": lab["camera"]["upside_down"],
               "rule": st["D:orient"]["rule"]}
        if cid in turned:
            rec["still_upside_down"] = st["D:locate"]["still_upside_down"]
            out["turned"].append(rec)
        elif not changed:
            continue
        elif any(st[f"D:{t}"].get("shrink", 1.0) != 1.0 for t in ("amount_numeric_crop", "amount_written_crop")):
            out["shrunk"].append(rec)
        else:
            out["other_changes"].append(rec)
    out["shrink_counts"] = {f"{t}: {k}": v for (t, k), v in sorted(shrunk.items())}
    out["orientation"] = collections.Counter(
        f"{'upside down' if labels[cid]['camera']['upside_down'] else 'upright'} -> "
        f"{'turned' if st['D:orient']['upside_down'] else 'kept'} ({st['D:orient']['rule']})"
        for cid, st in by_check.items())
    return out


def _turn_quad(quad, size):
    return None if quad is None else [[size[0] - x, size[1] - y] for x, y in quad]


def _share_inside(rect, box):
    """Share of an upright box's area inside a rectangle."""
    ix = max(0.0, min(rect[2], box[2]) - max(rect[0], box[0]))
    iy = max(0.0, min(rect[3], box[3]) - max(rect[1], box[1]))
    area = (box[2] - box[0]) * (box[3] - box[1])
    return ix * iy / area if area > 0 else 0.0


def crop_quality(labels, by_check, tag):
    """For the reading crops of one mode: does each hold its whole field, and how much of the other amount shows."""
    out = {}
    for task, (key, _) in crops.CROP_TASKS.items():
        c = collections.Counter()
        for cid, st in by_check.items():
            lab = labels[cid]
            rec = st.get(f"{tag}:{task}")
            truth_quad = lab["geometry"]["boxes"].get(key)
            if rec is None or rec["rect"] is None or truth_quad is None:
                continue
            size = lab["geometry"]["image_size"]
            turn = tag == "D" and st["D:orient"]["upside_down"]
            quads = {k: _turn_quad(lab["geometry"]["boxes"].get(k), size) if turn else lab["geometry"]["boxes"].get(k)
                     for k in crops.LOCATE_KEYS}
            rect = rec["rect"]
            c["crops"] += 1
            c["holds the whole field"] += crops.contains(rect, crops.upright(quads[key]))
            other = crops.OTHER_AMOUNT.get(key)
            if other and quads[other] is not None:
                share = _share_inside(rect, crops.upright(quads[other]))
                c["shows part of the other amount"] += crops.overlaps(rect, quads[other])
                c["shows more than half of it"] += share > 0.5
                c["shows all of it"] += share > 0.999
        out[task] = dict(c)
    return out


def errors_d(labels, by_check, scores):
    """Development checks where D gets the figures, words, routing or account number wrong."""
    out = []
    for cid, s in sorted(scores["D"].items()):
        wrong = [k for k in SHEET_FIELDS if not s[k]]
        if not wrong:
            continue
        lab, st = labels[cid], by_check[cid]
        out.append({
            "id": cid, "wrong": wrong, "primary": s["primary"], "group": ev.group(lab),
            "label": {k: lab[k] for k in SHEET_FIELDS + ("check_number",)},
            "output": {k: scoring.get(s["fields"], k) for k in SHEET_FIELDS + ("check_number",)},
            "bank": s["bank"], "turned": st["D:orient"]["upside_down"],
            "rects": {t: st[f"D:{t}"]["rect"] for t in crops.CROP_TASKS},
            "shrink": {t: st[f"D:{t}"].get("shrink") for t in crops.CROP_TASKS},
            "camera": lab["camera"], "style": lab["style"], "mismatch": lab["mismatch"],
            "right_in": {m: [k for k in wrong if scores[m][cid][k]] for m in ("A", "B")},
        })
    return out


def summary_tallies(scores, labels):
    return {"by_group": ev.tallies(scores, labels),
            "by_condition": ev.tallies(scores, labels, ev.condition, ("upright", "upside down"))}


def main():
    dev = {r["id"]: r for r in sets.load("development")}
    probes = {r["id"]: r for r in sets.load("probes")}
    OUT.mkdir(parents=True, exist_ok=True)

    steps06 = ev.steps_by_check(GEN06 / "development.jsonl")
    steps07 = ev.steps_by_check(GEN07 / "development.jsonl")
    scores = {"A": score_mode(dev, steps06, "A"), "B": score_mode(dev, steps06, "B"), "D": score_mode(dev, steps07, "D")}
    rerun_a = score_mode(dev, steps07, "A")
    same_full = sum(steps06[c]["full"]["output"] == steps07[c]["full"]["output"] for c in dev)
    results = {
        "development": {m: summary_tallies(scores[m], dev) for m in MODES},
        "a_rerun_same_output": [same_full, len(dev)],
        "a_rerun_primary": sum(s["primary"] for s in rerun_a.values()),
        "honest_reviews": {m: honest_reviews(dev, scores[m]) for m in MODES},
        "bank": bank_table(dev, scores["D"]),
        "accept": accept_table(dev, scores["D"]),
        "fixes": fix_effects(dev, steps07, scores),
        "kept_whole_photo_reading": collections.Counter(
            f"{n}: {w}" for s in scores["D"].values() for n, w in s["kept"].items()),
        "date_errors": {m: ev.date_errors(dev, scores[m]) for m in MODES},
        "invalid_locate": sum(not st["locate"]["valid"] for st in steps07.values()),
        "crop_quality": {"B": crop_quality(dev, steps06, "B"), "D": crop_quality(dev, steps07, "D")},
    }
    probe_scores = {}
    p06, p07 = GEN06 / "probes.jsonl", GEN07 / "probes.jsonl"
    if p06.exists() and p07.with_suffix(".summary.json").exists():   # the run has finished
        ps06, ps07 = ev.steps_by_check(p06), ev.steps_by_check(p07)
        probe_scores = {"A": score_mode(probes, ps06, "A"), "B": score_mode(probes, ps06, "B"),
                        "D": score_mode(probes, ps07, "D")}
        results["probes"] = ev.probe_results(probes, None, probe_scores)
        results["probes_pass"] = {
            "D": sum(s["passes"] for s in probe_scores["D"].values()),
            "D_pass_ids": [c for c, s in sorted(probe_scores["D"].items()) if s["passes"]],
            "D_not_passed_because": collections.Counter(w for s in probe_scores["D"].values() for w in s["why"]),
        }
        results["probes_orientation"] = collections.Counter(
            f"{'upside down' if probes[c]['camera']['upside_down'] else 'upright'} -> "
            f"{'turned' if st['D:orient']['upside_down'] else 'kept'}" for c, st in ps07.items())
        results["probes_shrink"] = collections.Counter(
            f"{t}: {st[f'D:{t}'].get('shrink')}" for st in ps07.values()
            for t in ("amount_numeric_crop", "amount_written_crop") if st[f"D:{t}"]["rect"] is not None)
        results["probes_invalid"] = {m: sum(s["invalid"] for s in probe_scores[m].values()) for m in MODES}
        results["probes_crop_quality"] = {"B": crop_quality(probes, ps06, "B"), "D": crop_quality(probes, ps07, "D")}
        results["probes_bank_differ"] = {
            k: sum(not s["bank"][k]["agree"] for s in probe_scores["D"].values()) for k in reading.BANK_FIELDS}
    errs = errors_d(dev, steps07, scores)
    with open(OUT / "errors-D.jsonl", "w") as f:
        for e in errs:
            f.write(json.dumps(e) + "\n")
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=dict))
    (OUT / "scores-D.json").write_text(json.dumps(
        {cid: {k: v for k, v in s.items() if k not in ("fields",)} for cid, s in scores["D"].items()}, default=str))

    md = []
    for g in ev.GROUPS:
        rows = []
        for key, name in ev.FIELD_ROWS:
            rows.append([name] + [ev.pct(*results["development"][m]["by_group"][g].get(key, [0, 0])) for m in MODES])
        rows.append(["Seconds per check"] + [f"{results['development'][m]['by_group'][g]['seconds_mean']:.2f}"
                                             for m in MODES])
        md.append(ev.table(f"Development, {g}", ["Measure"] + [NAMES[m] for m in MODES], rows))
    rows = [[c] + [ev.pct(*results["development"][m]["by_condition"][c].get("primary", [0, 0])) for m in MODES]
            for c in ("upright", "upside down")]
    md.append(ev.table("Primary by orientation, all 180", ["Photo"] + list(MODES), rows))
    rows = [[k] + [str(results["honest_reviews"][m].get(k, 0)) for m in MODES]
            for k in ("honest", "review", "figures wrong", "words wrong")]
    md.append(ev.table("Honest development checks sent to review for their amounts", ["", *MODES], rows))
    rows = [[n] + [str(results["bank"][n].get(k, 0)) for k in ("checks", "agree", "agree, both right", "agree, both wrong",
                                                               "differ", "differ, crop right", "differ, whole right",
                                                               "differ, neither right")]
            for n in reading.BANK_FIELDS]
    md.append(ev.table("Two readings of the bank numbers (D, development, checks with a MICR line)",
                       ["Field", "Checks", "Agree", "Agree, right", "Agree, wrong", "Differ", "Crop right",
                        "Whole right", "Neither"], rows))
    a = results["accept"]
    md.append("**Accept decision (D, 165 standard development checks)**\n\n```\n" + json.dumps(a, indent=1) + "\n```\n")
    md.append("**Fixes**\n\n```\n" + json.dumps(results["fixes"], indent=1, default=dict) + "\n```\n")
    if "probes" in results:
        p = results["probes"]
        rows = [[o] + [ev.pct(p[m]["counts"].get(o, 0), p[m]["counts"]["checks"]) for m in MODES]
                for o in ("review", "slips through") + scoring.PROBE_OUTCOMES]
        md.append(ev.table("Probes", ["Outcome", *MODES], rows))
        rows = [[k] + [f"{p[m]['by_kind'][k].get('review', 0)} / {p[m]['by_kind'][k].get('slips through', 0)} / "
                       f"{p[m]['by_kind'][k].get('as_written', 0)}" for m in MODES] for k in sorted(p["A"]["by_kind"])]
        md.append(ev.table("Probes by kind (review / slips through / both as written)", ["Mismatch", *MODES], rows))
        md.append("**Probes: accept, orientation, shrink**\n\n```\n" + json.dumps(
            {k: results[k] for k in ("probes_pass", "probes_orientation", "probes_shrink", "probes_invalid",
                                     "probes_bank_differ")}, indent=1, default=dict) + "\n```\n")
    cq = {"development": results["crop_quality"], "probes": results.get("probes_crop_quality")}
    md.append("**Reading crops**\n\n```\n" + json.dumps(cq, indent=1) + "\n```\n")
    md.append("**Other**\n\n```\n" + json.dumps({k: results[k] for k in ("a_rerun_same_output", "a_rerun_primary",
                                                                       "kept_whole_photo_reading", "date_errors",
                                                                       "invalid_locate")}, indent=1, default=dict)
              + "\n```\n")
    (OUT / "tables.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
