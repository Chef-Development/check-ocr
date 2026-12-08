"""Score brief 08 (no GPU): report 07's reading beside the re-rendered sets.

    python -m training.evaluate08

Columns (mode D is report 07's fixed three-step reading, mode A the whole photo):
- 07: brief 06's adapter on the old render (runs/07/generate, scored on the old labels kept in
  runs/08/old-labels);
- old/new: brief 06's adapter on the new render (runs/08/generate/old-adapter), development only;
- new: brief 08's adapter on the new render (runs/08/generate/new-adapter).

Writes runs/08/eval/results.json, tables.md and errors-D.jsonl (the new adapter's mode-D errors on
the figures, words, routing and account numbers, for the error sheets).
"""

import collections
import json
import sys
from pathlib import Path

from training import evaluate as ev, evaluate07 as e7, reading, scoring, sets
from training.rules import iso_date
from training.sets import REPO

MODEL = ev.MODEL
OLD_LABELS = REPO / "runs" / "08" / "old-labels"
GEN07 = REPO / "runs" / "07" / "generate" / MODEL
GEN06 = REPO / "runs" / "06" / "generate" / MODEL
OLD_ADAPTER = REPO / "runs" / "08" / "generate" / "old-adapter"
NEW_ADAPTER = REPO / "runs" / "08" / "generate" / "new-adapter"
OUT = REPO / "runs" / "08" / "eval"
COLUMNS = {"07A": "07, A", "07D": "07, D", "oldD": "old adapter, new render, D", "newA": "new adapter, A",
           "newD": "new adapter, D"}


def load_labels(name, root):
    return {r["id"]: r for r in sets.load(name, root=root)}


def score(labels, steps, mode):
    return e7.score_mode(labels, steps, mode)


def date_kind(label, read):
    """What is wrong in a misread date: does not parse, or which of year, month and day differ."""
    import datetime as dt
    iso = iso_date(read, dt.date(2045, 1, 1)) if isinstance(read, str) else None
    if iso is None:
        return "does not parse" if read else "missing"
    parts = [n for n, a, b in zip(("year", "month", "day"), iso.split("-"), label["date_iso"].split("-")) if a != b]
    return " and ".join(parts) if parts else "right value, scored wrong"


def date_table(labels, scores):
    kinds, rows = collections.Counter(), []
    for cid, s in sorted(scores.items()):
        lab = labels[cid]
        if lab["date"] is None or s["date"]:
            continue
        read = scoring.get(s["fields"], "date")
        k = date_kind(lab, read)
        kinds[k] += 1
        rows.append({"id": cid, "label": lab["date"], "iso": lab["date_iso"], "read": read, "kind": k,
                     "plain": sets.is_plain_paper(lab)})
    return {"kinds": dict(kinds), "rows": rows}


def bank_differ(labels, scores):
    """Every check where the whole-photo and crop readings of a bank number differ: which was right."""
    rows, tally = [], collections.Counter()
    for cid, s in sorted(scores.items()):
        lab = labels[cid]
        if sets.is_plain_paper(lab):
            continue
        for name in reading.BANK_FIELDS:
            b = s["bank"][name]
            if b["agree"]:
                continue
            w, c = b["whole"] == lab[name], b["crop"] == lab[name]
            who = "crop" if c and not w else "whole photo" if w and not c else "neither" if not (w or c) else "both"
            tally[(name, who)] += 1
            rows.append({"id": cid, "field": name, "label": lab[name], "whole": b["whole"], "crop": b["crop"],
                         "right": who, "blur": {k: lab["camera"].get(k) for k in ("defocus_px", "motion_px")}})
    return {"tally": {f"{n}: {w}": v for (n, w), v in sorted(tally.items())}, "rows": rows}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev_old = load_labels("development", OLD_LABELS)
    dev = {r["id"]: r for r in sets.load("development")}
    probes_old = load_labels("probes", OLD_LABELS)
    probes = {r["id"]: r for r in sets.load("probes")}

    st = {"07": ev.steps_by_check(GEN07 / "development.jsonl"), "06": ev.steps_by_check(GEN06 / "development.jsonl")}
    sc = {"07A": score(dev_old, st["06"], "A"), "07D": score(dev_old, st["07"], "D")}
    if (OLD_ADAPTER / "development.summary.json").exists():
        st["old"] = ev.steps_by_check(OLD_ADAPTER / "development.jsonl")
        sc["oldD"] = score(dev, st["old"], "D")
    if (NEW_ADAPTER / "development.summary.json").exists():
        st["new"] = ev.steps_by_check(NEW_ADAPTER / "development.jsonl")
        sc["newA"] = score(dev, st["new"], "A")
        sc["newD"] = score(dev, st["new"], "D")
    cols = [c for c in COLUMNS if c in sc]
    lab_of = {c: dev_old if c.startswith("07") else dev for c in cols}
    D = [c for c in cols if c.endswith("D")]

    results = {
        "development": {c: e7.summary_tallies(sc[c], lab_of[c]) for c in cols},
        "honest_reviews": {c: e7.honest_reviews(lab_of[c], sc[c]) for c in cols},
        "accept": {c: e7.accept_table(lab_of[c], sc[c]) for c in D},
        "bank": {c: e7.bank_table(lab_of[c], sc[c]) for c in D},
        "bank_differ_development": {c: bank_differ(lab_of[c], sc[c]) for c in D},
        "dates": {c: date_table(lab_of[c], sc[c]) for c in cols},
        "orientation": {c: collections.Counter(
            f"{'upside down' if lab_of[c][k]['camera']['upside_down'] else 'upright'} -> "
            f"{'turned' if s['D:orient']['upside_down'] else 'kept'}" for k, s in st[{'07D': '07', 'oldD': 'old',
                                                                                        'newD': 'new'}[c]].items())
            for c in D},
    }
    psc = {}
    p07, pnew = GEN07 / "probes.jsonl", NEW_ADAPTER / "probes.jsonl"
    psc["07D"] = score(probes_old, ev.steps_by_check(p07), "D")
    pst_new = None
    if (NEW_ADAPTER / "probes.summary.json").exists():
        pst_new = ev.steps_by_check(pnew)
        psc["newD"] = score(probes, pst_new, "D")
    plab = {"07D": probes_old, "newD": probes}
    results["probes"] = {c: ev.probe_results(plab[c], None, {c: psc[c]})[c] for c in psc}
    results["probes_pass"] = {c: {"passes": sum(s["passes"] for s in psc[c].values()),
                                  "ids": [k for k, s in sorted(psc[c].items()) if s["passes"]]} for c in psc}
    results["probes_invalid"] = {c: sum(s["invalid"] for s in psc[c].values()) for c in psc}
    results["bank_differ_probes"] = {c: bank_differ(plab[c], psc[c]) for c in psc}
    results["probes_seconds"] = {c: sum(s["seconds"] for s in psc[c].values()) / len(psc[c]) for c in psc}
    if "newD" in sc:
        errs = []
        for e in e7.errors_d(dev, st["new"], {"D": sc["newD"], "A": sc["newA"], "B": sc["newA"]}):
            e["right_in"] = {"A": e["right_in"]["A"]}
            e["right_in_report07"] = [k for k in e["wrong"] if sc["07D"][e["id"]][k]]
            errs.append(e)
        with open(OUT / "errors-D.jsonl", "w") as f:
            for e in errs:
                f.write(json.dumps(e) + "\n")
        results["errors_new_D"] = [{"id": e["id"], "wrong": e["wrong"], "label": {k: e["label"][k] for k in e["wrong"]},
                                    "read": {k: e["output"][k] for k in e["wrong"]}} for e in errs]
    (OUT / "results.json").write_text(json.dumps(results, indent=1, default=dict))

    md = []
    for g in ev.GROUPS:
        rows = [[name] + [ev.pct(*results["development"][c]["by_group"][g].get(key, [0, 0])) for c in cols]
                for key, name in ev.FIELD_ROWS]
        rows.append(["Seconds per check"] + [f"{results['development'][c]['by_group'][g]['seconds_mean']:.2f}"
                                             for c in cols])
        md.append(ev.table(f"Development, {g}", ["Measure"] + [COLUMNS[c] for c in cols], rows))
    rows = [[o] + [ev.pct(*results["development"][c]["by_condition"][o].get("primary", [0, 0])) for c in cols]
            for o in ("upright", "upside down")]
    md.append(ev.table("Primary by orientation, all 180", ["Photo"] + [COLUMNS[c] for c in cols], rows))
    rows = [[k] + [str(results["honest_reviews"][c].get(k, 0)) for c in cols]
            for k in ("honest", "review", "figures wrong", "words wrong")]
    md.append(ev.table("Honest checks sent to review for their amounts", [""] + [COLUMNS[c] for c in cols], rows))
    rows = [[k] + [str(results["accept"][c]["counts"].get(k, 0)) for c in D]
            for k in ("checks", "pass", "pass, primary right", "pass, other fields wrong")]
    md.append(ev.table("Accept decision, standard development checks", [""] + [COLUMNS[c] for c in D], rows))
    md.append("**Passes with an error**\n\n```\n" + json.dumps({c: results["accept"][c]["wrong_passes"] for c in D},
                                                              indent=1) + "\n```\n")
    md.append("**Not passed because**\n\n```\n" + json.dumps({c: results["accept"][c]["not_passed_because"]
                                                             for c in D}, indent=1) + "\n```\n")
    p = results["probes"]
    pc = list(psc)
    rows = [[o] + [ev.pct(p[c]["counts"].get(o, 0), p[c]["counts"]["checks"]) for c in pc]
            for o in ("review", "slips through") + scoring.PROBE_OUTCOMES]
    rows.append(["Pass the accept decision"] + [str(results["probes_pass"][c]["passes"]) for c in pc])
    md.append(ev.table("Probes", ["Outcome"] + [COLUMNS[c] for c in pc], rows))
    rows = [[k] + [f"{p[c]['by_kind'][k].get('review', 0)} / {p[c]['by_kind'][k].get('slips through', 0)} / "
                   f"{p[c]['by_kind'][k].get('as_written', 0)}" for c in pc] for k in sorted(p["07D"]["by_kind"])]
    md.append(ev.table("Probes by kind (review / slips through / both as written)", ["Mismatch"] + [COLUMNS[c] for c in pc],
                       rows))
    md.append("**Bank numbers: readings that differ**\n\n```\n" + json.dumps(
        {"development": results["bank_differ_development"], "probes": results["bank_differ_probes"]}, indent=1)
        + "\n```\n")
    md.append("**Dates**\n\n```\n" + json.dumps(results["dates"], indent=1) + "\n```\n")
    md.append("**Other**\n\n```\n" + json.dumps({k: results[k] for k in ("probes_pass", "probes_invalid",
                                                                       "probes_seconds", "orientation")},
                                                 indent=1, default=dict) + "\n```\n")
    (OUT / "tables.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
