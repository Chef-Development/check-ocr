"""Score the brief 06 generation runs and write the tables (no GPU).

    python -m training.evaluate

Reads runs/06/generate/<model>/{development,probes}.jsonl, the development and probe labels, and
report 05's scores (runs/05/eval/results.json) for comparison. Writes runs/06/eval/results.json,
runs/06/eval/tables.md and runs/06/eval/errors-B.jsonl.

Modes: A, the whole photo only; B, the three steps with the model's own boxes; C, the three steps
with the label's boxes (development only). Scoring is brief 05's (scoring.py).
"""

import collections
import json
import statistics
import sys

from training import crops, reading, scoring, sets
from training.sets import REPO

MODEL = "qwen3-vl-2b"
GEN = REPO / "runs" / "06" / "generate" / MODEL
OUT = REPO / "runs" / "06" / "eval"
REPORT05 = REPO / "runs" / "05" / "eval" / "results.json"
GROUPS = ("standard", "plain paper")
MODES = ("A", "B", "C")
FIELD_ROWS = (
    ("primary", "**Primary: routing, account and amount**"),
    ("routing_number", "Routing number (exact)"),
    ("account_number", "Account number (exact)"),
    ("check_number", "Check number (exact)"),
    ("amount", "Amount (words, else figures)"),
    ("amount_numeric", "Figures, by value"),
    ("amount_numeric_strict", "Figures, exact text"),
    ("amount_written", "Words, by value"),
    ("amount_written_strict", "Words, exact text"),
    ("date", "Date, by value"),
    ("date_strict", "Date, exact text"),
    ("payee", "Payee (folded)"),
    ("payee_strict", "Payee, exact"),
    ("payer_name", "Payer name (folded)"),
    ("payer_address", "Payer address (folded)"),
    ("bank_name", "Bank name (folded)"),
    ("memo", "Memo (folded)"),
    ("memo_strict", "Memo, exact"),
    ("signature_present", "Signature present"),
    ("invalid", "Invalid output"),
)
TRAINING_YEARS = set(range(1990, 2026)) | set(range(2028, 2041))


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def group(label):
    return "plain paper" if sets.is_plain_paper(label) else "standard"


def pct(c, n):
    return "n/a" if not n else f"{100 * c / n:.1f}% ({c}/{n})"


def steps_by_check(path):
    out = collections.defaultdict(dict)
    for r in read_jsonl(path):
        out[r["id"]][r["step"]] = r
    return out


def readings(steps, mode):
    """(fields or None, {field: why the whole-photo reading was kept}, seconds) for one check in one mode."""
    full = steps["full"]
    if mode == "A":
        return scoring.parse(full["output"]), {}, full["seconds"]
    crop_texts = {task: steps[f"{mode}:{task}"]["output"] for task in crops.CROP_TASKS}
    fields, kept = reading.merge(full["output"], crop_texts)
    seconds = full["seconds"] + sum(steps[f"{mode}:{t}"]["seconds"] for t in crops.CROP_TASKS)
    if mode == "B":
        seconds += steps["locate"]["seconds"]
    return fields, kept, seconds


def score_set(labels, by_check, modes):
    """{mode: {check id: scores}}, plus the kept-reading reasons."""
    scores, kept_all = {m: {} for m in modes}, {m: collections.Counter() for m in modes}
    for cid, steps in by_check.items():
        lab = labels[cid]
        for m in modes:
            fields, kept, seconds = readings(steps, m)
            s = scoring.score_full(lab, fields)
            s["seconds"] = seconds
            s["repeated"] = bool(steps["full"].get("repeated"))
            s["cut_off"] = bool(steps["full"].get("cut_off"))
            s["fields"] = fields
            s["kept"] = kept
            scores[m][cid] = s
            for name, why in kept.items():
                kept_all[m][(name, why)] += 1
    return scores, kept_all


def tallies(scores, labels, chooser=group, groups=GROUPS):
    out = {}
    for g in groups:
        chosen = [s for cid, s in scores.items() if chooser(labels[cid]) == g]
        keys = sorted({k for s in chosen for k in s if isinstance(s[k], bool)})
        t = scoring.tally(chosen, keys)
        secs = [s["seconds"] for s in chosen]
        t["seconds_mean"] = statistics.mean(secs) if secs else None
        t["checks"] = len(chosen)
        out[g] = t
    return out


def box_quality(labels, by_check):
    """For each located thing: overlap with the label's box, and whether the reading crop holds the field."""
    out = {}
    for key in crops.LOCATE_KEYS:
        q = collections.Counter()
        for cid, steps in by_check.items():
            lab = labels[cid]
            size = lab["geometry"]["image_size"]
            truth = crops.label_box(lab, key)
            got = steps["locate"]["boxes"][key]
            if truth is None:
                q["absent"] += 1
                q["absent_and_null"] += got is None
                continue
            q["present"] += 1
            if got is None:
                q["null"] += 1
                continue
            box = crops.from_thousandths(got, size)
            q["iou_half"] += crops.iou(box, truth) >= 0.5
            q["crop_holds_field"] += crops.contains(crops.reading_rect(box, size), truth)
            q["box_holds_field"] += crops.contains(box, truth, slack=size[0] / 1000 + 0.5)
        out[key] = dict(q)
    return out


def probe_results(labels, by_check, scores):
    """Review (the amounts disagree or one does not parse) against slip through (they agree), by kind."""
    out = {}
    for m, sc in scores.items():
        counts = collections.Counter()
        by_kind = collections.defaultdict(collections.Counter)
        for cid, s in sc.items():
            lab = labels[cid]
            fields = s["fields"]
            f, w = scoring.get(fields, "amount_numeric"), scoring.get(fields, "amount_written")
            outcome = scoring.probe_outcome(lab, f, w)
            verdict = "slips through" if outcome in ("figures_copied_from_words", "words_copied_from_figures",
                                                     "agree_on_other") else "review"
            for c in (counts, by_kind[lab["mismatch"]]):
                c[outcome] += 1
                c[verdict] += 1
                c["checks"] += 1
        out[m] = {"counts": dict(counts), "by_kind": {k: dict(v) for k, v in by_kind.items()}}
    return out


def date_errors(labels, scores):
    """Date errors by kind: the year alone wrong (a training year or not), day or month, both, not a date."""
    import datetime as dt

    from training.rules import iso_date
    late = dt.date(2045, 1, 1)   # so years up to 2046 parse here: only to sort the errors, not to score
    kinds = collections.Counter()
    for cid, s in scores.items():
        lab = labels[cid]
        if lab["date"] is None or s["date"]:
            continue
        v = scoring.get(s["fields"], "date")
        iso = iso_date(v, late) if isinstance(v, str) else None
        if iso is None:
            kinds["not a date"] += 1
            continue
        y, md = iso[:4], iso[5:]
        want_y, want_md = lab["date_iso"][:4], lab["date_iso"][5:]
        if md == want_md and y != want_y:
            kinds["year only, a training year" if int(y) in TRAINING_YEARS else "year only, another year"] += 1
        elif y == want_y:
            kinds["day or month only"] += 1
        else:
            kinds["year and day or month"] += 1
    return dict(kinds)


def condition(label):
    cam = label["camera"]
    return "upside down" if cam["upside_down"] else "upright"


def errors_b(labels, by_check, scores):
    out = []
    for cid, s in scores["B"].items():
        lab = labels[cid]
        wrong = [k for k in scoring.MEASURES if k in s and not s[k] and not k.endswith("_strict") and k != "primary"]
        if not wrong and not s["invalid"]:
            continue
        steps = by_check[cid]
        out.append({
            "id": cid, "group": group(lab), "primary": s["primary"], "wrong": wrong, "invalid": s["invalid"],
            "label": {k: lab[k] for k in ("routing_number", "account_number", "check_number", "amount_numeric",
                                          "amount_written", "date", "payee", "payer_address", "bank_name", "memo")},
            "output": s["fields"], "full": scoring.parse(steps["full"]["output"]) or steps["full"]["output"],
            "kept": s["kept"], "crops": {t: steps[f"B:{t}"]["output"] for t in crops.CROP_TASKS},
            "crops_C": {t: steps[f"C:{t}"]["output"] for t in crops.CROP_TASKS if f"C:{t}" in steps},
            "boxes": steps["locate"]["boxes"],
            "label_boxes": crops.locate_target(lab),
            "primary_A": scores["A"][cid]["primary"], "primary_C": scores["C"][cid]["primary"] if "C" in scores else None,
            "style": lab["style"], "camera": lab["camera"], "mismatch": lab["mismatch"], "unseen_format": lab["unseen_format"],
        })
    return out


def table(title, header, rows):
    lines = [f"**{title}**", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def strip(scores):
    return {m: {cid: {k: v for k, v in s.items() if k not in ("fields", "kept")} for cid, s in sc.items()}
            for m, sc in scores.items()}


def main():
    dev = {r["id"]: r for r in sets.load("development")}
    probes = {r["id"]: r for r in sets.load("probes")}
    OUT.mkdir(parents=True, exist_ok=True)
    old = json.loads(REPORT05.read_text())[MODEL]["trained_full"] if REPORT05.exists() else None

    dev_steps = steps_by_check(GEN / "development.jsonl")
    dev_scores, dev_kept = score_set(dev, dev_steps, MODES)
    results = {
        "development": {m: tallies(dev_scores[m], dev) for m in MODES},
        "development_by_condition": {m: tallies(dev_scores[m], dev, condition, ("upright", "upside down")) for m in MODES},
        "kept_whole_photo_reading": {m: {f"{n}: {w}": c for (n, w), c in dev_kept[m].items()} for m in MODES},
        "box_quality": box_quality(dev, dev_steps),
        "date_errors": {m: date_errors(dev, dev_scores[m]) for m in MODES},
        "locate_invalid": sum(not s["locate"]["valid"] for s in dev_steps.values()),
        "report05": old,
    }
    probe_path = GEN / "probes.jsonl"
    if probe_path.exists():
        probe_steps = steps_by_check(probe_path)
        probe_scores, probe_kept = score_set(probes, probe_steps, ("A", "B"))
        results["probes"] = probe_results(probes, probe_steps, probe_scores)
        results["probes_kept"] = {m: {f"{n}: {w}": c for (n, w), c in probe_kept[m].items()} for m in ("A", "B")}
        results["probes_seconds"] = {m: statistics.mean(s["seconds"] for s in probe_scores[m].values()) for m in ("A", "B")}
        results["probes_invalid"] = {m: sum(s["invalid"] for s in probe_scores[m].values()) for m in ("A", "B")}
    errs = errors_b(dev, dev_steps, dev_scores)
    with open(OUT / "errors-B.jsonl", "w") as f:
        for e in errs:
            f.write(json.dumps(e) + "\n")
    (OUT / "scores.json").write_text(json.dumps(strip(dev_scores)))
    (OUT / "results.json").write_text(json.dumps(results, indent=2))

    md = []
    for g in GROUPS:
        md.append(f"### {g.capitalize()} checks\n")
        rows = []
        for key, name in FIELD_ROWS:
            row = [name, pct(*old[g][key]) if old and key in old[g] else "n/a"]
            row += [pct(*results["development"][m][g].get(key, [0, 0])) for m in MODES]
            rows.append(row)
        f2 = lambda x: "n/a" if x is None else f"{x:.2f}"  # noqa: E731
        rows.append(["Seconds per check", f2(old[g]["seconds_mean"]) if old else "n/a"]
                    + [f2(results["development"][m][g]["seconds_mean"]) for m in MODES])
        rows.append(["Full reading stopped for repeating itself", "n/a"] + [pct(*results["development"][m][g].get("repeated", [0, 0])) for m in MODES])
        rows.append(["Full reading cut off at the token limit", pct(*old[g]["cut_off"]) if old else "n/a"]
                    + [pct(*results["development"][m][g].get("cut_off", [0, 0])) for m in MODES])
        md.append(table(f"Development, {g}", ["Measure", "Report 05 (Qwen3-VL-2B, full prompt)", "A: whole photo", "B: three steps, own boxes", "C: three steps, label boxes"], rows))
    rows = []
    for c in ("upright", "upside down"):
        rows.append([c] + [pct(*results["development_by_condition"][m][c].get("primary", [0, 0])) for m in MODES])
    md.append(table("Primary measure by orientation, all 180", ["Photo", "A", "B", "C"], rows))
    rows = []
    for key in crops.LOCATE_KEYS:
        q = results["box_quality"][key]
        rows.append([key, pct(q.get("iou_half", 0), q.get("present", 0)), pct(q.get("crop_holds_field", 0), q.get("present", 0)),
                     pct(q.get("null", 0), q.get("present", 0)), pct(q.get("absent_and_null", 0), q.get("absent", 0))])
    md.append(table("Box quality, development", ["Box", "Overlap with label box at least half", "Reading crop holds the whole field", "Null although present", "Null when absent"], rows))
    rows = [[f"{k}"] + [str(results["kept_whole_photo_reading"][m].get(k, 0)) for m in ("B", "C")]
            for k in sorted(set(results["kept_whole_photo_reading"]["B"]) | set(results["kept_whole_photo_reading"]["C"]))]
    md.append(table("Whole-photo reading kept, development", ["Field: reason", "B", "C"], rows))
    rows = [[k] + [str(results["date_errors"][m].get(k, 0)) for m in MODES]
            for k in sorted({k for m in MODES for k in results["date_errors"][m]})]
    md.append(table("Date errors by kind, development", ["Kind", "A", "B", "C"], rows))
    if "probes" in results:
        p = results["probes"]
        rows = []
        for outcome in ("review", "slips through") + scoring.PROBE_OUTCOMES:
            rows.append([outcome] + [pct(p[m]["counts"].get(outcome, 0), p[m]["counts"]["checks"]) for m in ("A", "B")])
        md.append(table("Probes, all", ["Outcome", "A", "B"], rows))
        rows = []
        for kind in sorted(p["A"]["by_kind"]):
            row = [kind]
            for m in ("A", "B"):
                k = p[m]["by_kind"][kind]
                row.append(f"{k.get('review', 0)} / {k.get('slips through', 0)} / {k.get('as_written', 0)}")
            rows.append(row)
        md.append(table("Probes by kind (review / slips through / both as written)", ["Mismatch", "A", "B"], rows))
    (OUT / "tables.md").write_text("\n".join(md))
    print("\n".join(md))
    print(json.dumps({k: results[k] for k in ("kept_whole_photo_reading", "locate_invalid")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
