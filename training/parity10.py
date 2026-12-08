"""Does the Node.js layer give the same answers as the Python reading? (brief 10, no GPU)

    python -m training.parity10 [--replay http://127.0.0.1:8080/v1]

Compares node/evaluate.js's run on development (runs/10/node/development.jsonl, with --save-images)
with report 08's Python reading of the same checks by the same adapter in mode D
(runs/08/generate/new-adapter/development.jsonl, batches of 8). Writes runs/10/parity/results.json
and tables.md:

- the measures and the accept decision side by side, and Node's scores re-scored by
  training/scoring.py (the two scoring ports must agree on every check);
- for every step, how often the two replies are the same text;
- every check where a served field or the decision differs, with both values and the first step
  whose reply differs;
- sharp against PIL: the decoded photos (SHA-256 of the RGB pixels) and every crop Node sent;
- what decision 5 changed, check by check;
- seconds per step.

--replay sends the inputs behind each differing reply to the running model server again, one at a
time: the photo itself for a whole-photo or locate reply, and PIL's crop (cut from Python's own
rectangle) for a crop reply. If the server answers PIL's input as it answered Node's, the difference
comes from reading one request at a time instead of in batches of 8; if it answers as Python did,
from the pixels (sharp against PIL).
"""

import argparse
import base64
import collections
import hashlib
import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from training import crops, evaluate as ev, evaluate07 as e7, examples, images, reading, rules, scoring, sets
from training.sets import REPO

PY_STEPS = REPO / "runs" / "08" / "generate" / "new-adapter" / "development.jsonl"
NODE = REPO / "runs" / "10" / "node"
OUT = REPO / "runs" / "10" / "parity"
FIELDS = examples.field_order()
MEASURES = (("primary", "**Primary: routing, account and amount**"), ("routing_number", "Routing number"),
            ("account_number", "Account number"), ("check_number", "Check number"),
            ("amount", "Amount (words, else figures)"), ("amount_numeric", "Figures, by value"),
            ("amount_written", "Words, by value"), ("date", "Date, by value"), ("payee", "Payee (folded)"),
            ("invalid", "Invalid output"))
# Node's step -> Python's step (when the photo was turned in both, the turned readings are compared).
STEP_PAIRS = (("full", "full"), ("locate", "locate"), ("full_turned", "D:full"), ("locate_turned", "D:locate"),
              ("micr_crop", "D:micr_crop"), ("amount_numeric_crop", "D:amount_numeric_crop"),
              ("amount_written_crop", "D:amount_written_crop"))
REASON_NAMES = {"plain paper": "no MICR line"}   # Python's reason -> Node's for the same rule


def load_node(path):
    with open(path) as f:
        return {r["id"]: r for r in map(json.loads, f)}


def python_fields(s):
    f = s["fields"]
    return {k: None if f is None else f.get(k) for k in FIELDS}


def upright_photo(label, turned):
    im = images.load(label["image"])
    return im.transpose(Image.Transpose.ROTATE_180) if turned else im


def python_rects(label, steps):
    """Python's exact crop rectangles in mode D (the generation log keeps them to 0.1 pixel)."""
    turned = steps["D:orient"]["upside_down"]
    boxes = steps["D:locate"]["boxes"] if turned else steps["locate"]["boxes"]
    return reading.reading_rects(boxes, tuple(label["geometry"]["image_size"]))


class Replay:
    def __init__(self, url):
        self.url = url
        with urllib.request.urlopen(f"{url}/models") as r:
            self.model = json.load(r)["data"][0]["id"]

    def ask(self, task, image_url):
        body = {"model": self.model, "temperature": 0, "max_tokens": reading.MAX_NEW_TOKENS[task],
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_url}},
                                                          {"type": "text", "text": examples.load_prompts()[task]}]}]}
        req = urllib.request.Request(f"{self.url}/chat/completions", json.dumps(body).encode(),
                                     {"content-type": "application/json"})
        with urllib.request.urlopen(req) as r:
            return json.load(r)["choices"][0]["message"]["content"]


def png_url(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def jpeg_url(path):
    return "data:image/jpeg;base64," + base64.b64encode(open(path, "rb").read()).decode()


def step_agreement(node, py_steps):
    out = {}
    for n_step, p_step in STEP_PAIRS:
        same = total = 0
        for cid, r in node.items():
            st = py_steps[cid]
            if n_step not in r["replies"] or p_step not in st or st[p_step].get("output") is None:
                continue
            total += 1
            same += r["replies"][n_step] == st[p_step]["output"]
        out[n_step] = [same, total]
    return out


def compare_pixels(labels, node, node_dir):
    """sharp against PIL: decoded photos, and each crop Node sent against PIL's crop of the same rectangle."""
    dec = collections.Counter()
    crop_stats = collections.Counter()
    worst = []
    for cid, r in sorted(node.items()):
        lab = labels[cid]
        pil = images.load(lab["image"])
        h = hashlib.sha256(np.asarray(pil).tobytes()).hexdigest()
        dec["photos"] += 1
        dec["identical"] += h == r.get("decoded_sha256")
        photo = pil.transpose(Image.Transpose.ROTATE_180) if r["turned"] else pil
        for task, c in r["crops"].items():
            path = node_dir / "images" / f"{cid}.{task}.png"
            if c.get("rect") is None or not path.exists():
                continue
            mine = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
            theirs_im = crops.cut(photo, c["rect"])
            theirs = np.asarray(theirs_im, dtype=np.int16)
            crop_stats["crops"] += 1
            if mine.shape != theirs.shape:
                crop_stats["different size"] += 1
                continue
            d = np.abs(mine - theirs)
            crop_stats["identical"] += int(d.max() == 0)
            crop_stats["values"] += d.size
            crop_stats["values differ"] += int((d > 0).sum())
            crop_stats["values differ by more than 2"] += int((d > 2).sum())
            crop_stats["sum abs diff"] += int(d.sum())
            worst.append((int(d.max()), float(d.mean()), cid, task))
    worst.sort(reverse=True)
    return {"decoding": dict(dec), "crops": dict(crop_stats),
            "mean_abs_diff": crop_stats["sum abs diff"] / max(1, crop_stats["values"]),
            "max_abs_diff": worst[0][0] if worst else None, "largest": worst[:5]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", help="the running model server, e.g. http://127.0.0.1:8080/v1")
    ap.add_argument("--node", default=str(NODE), help="node/evaluate.js's output folder")
    args = ap.parse_args()
    node_dir = Path(args.node)
    labels = {r["id"]: r for r in sets.load("development")}
    py_steps = ev.steps_by_check(PY_STEPS)
    node = load_node(node_dir / "development.jsonl")
    if set(node) != set(labels):
        print(f"note: the Node run covers {len(node)} of {len(labels)} development checks", file=sys.stderr)
        labels = {cid: labels[cid] for cid in node}
        py_steps = {cid: py_steps[cid] for cid in node}
    py = e7.score_mode(labels, py_steps, "D")
    OUT.mkdir(parents=True, exist_ok=True)

    # The two scoring ports on the same fields.
    port = []
    for cid, r in node.items():
        again = scoring.score_full(labels[cid], r["fields"] if r["whole_reading_valid"] else None)
        bad = [k for k in r["scores"] if again.get(k) != r["scores"][k]]
        if bad:
            port.append({"id": cid, "measures": bad})

    def tallies(scores_of):
        out = {}
        for g in ev.GROUPS:
            chosen = [scores_of(cid) for cid in labels if ev.group(labels[cid]) == g]
            out[g] = {k: [sum(bool(s[k]) for s in chosen), len(chosen)] for k, _ in MEASURES}
        return out

    measures = {"python": tallies(lambda c: py[c]), "node": tallies(lambda c: node[c]["scores"])}

    def accept_counts(passes, why, scores_of):
        std = [c for c in labels if not sets.is_plain_paper(labels[c])]
        p = [c for c in std if passes(c)]
        reasons = collections.Counter(REASON_NAMES.get(w, w) for c in std for w in why(c))
        return {"checks": len(std), "pass": len(p),
                "pass, primary right": sum(bool(scores_of(c)["primary"]) for c in p),
                "pass, routing wrong": sum(not scores_of(c)["routing_number"] for c in p),
                "pass, account wrong": sum(not scores_of(c)["account_number"] for c in p),
                "pass, amount wrong": sum(not scores_of(c)["amount"] for c in p),
                "plain paper passes": sum(passes(c) for c in labels if sets.is_plain_paper(labels[c])),
                "reasons": dict(reasons)}

    accept = {"python": accept_counts(lambda c: py[c]["passes"], lambda c: py[c]["why"], lambda c: py[c]),
              "node": accept_counts(lambda c: not node[c]["reasons"], lambda c: node[c]["reasons"],
                                    lambda c: node[c]["scores"])}

    replay = Replay(args.replay) if args.replay else None
    diffs, causes = [], collections.Counter()
    for cid in sorted(labels):
        r, st, s = node[cid], py_steps[cid], py[cid]
        pf, nf = python_fields(s), r["fields"]
        fields = {k: {"python": pf[k], "node": nf[k], "label": labels[cid][k]} for k in FIELDS if pf[k] != nf[k]}
        p_why = [REASON_NAMES.get(w, w) for w in s["why"]]
        decision = {"python": "pass" if s["passes"] else "review", "node": "review" if r["reasons"] else "pass"}
        reasons_differ = sorted(p_why) != sorted(r["reasons"])
        if not fields and decision["python"] == decision["node"] and not reasons_differ:
            continue
        rec = {"id": cid, "fields": fields, "decision": decision, "reasons": {"python": p_why, "node": r["reasons"]},
               "bank_rule": r["bank"]["before_rule"] is not None, "plain_paper": sets.is_plain_paper(labels[cid]),
               "steps": []}
        if r["turned"] != st["D:orient"]["upside_down"]:
            rec["steps"].append({"step": "turn", "cause": "turned in one reading only"})
        whole = "full_turned" if r["turned"] else "full"
        prects = python_rects(labels[cid], st)
        # Each step whose reply is served (the whole photo and the three crops), where the replies differ.
        for step in (whole, *crops.CROP_TASKS):
            p_step = dict(STEP_PAIRS)[step]
            n, p = r["replies"].get(step), st.get(p_step, {}).get("output")
            if n == p:
                continue
            item = {"step": step, "python": p, "node": n}
            if step in crops.CROP_TASKS:
                key = crops.CROP_TASKS[step][0]
                pr, nr = prects[key], r["crops"][step]["rect"]
                item["same_rect"] = pr is not None and nr is not None and all(
                    abs(x - y) < 1e-9 for x, y in zip(pr[0], nr))
                if not item["same_rect"]:
                    item["cause"] = "batching: the locate box moved, so a different crop was cut"
                    item["rects"] = {"python": None if pr is None else [round(v, 2) for v in pr[0]],
                                     "node": None if nr is None else [round(v, 2) for v in nr]}
            if replay is not None and "cause" not in item:
                if step == "full":
                    again = replay.ask("full", jpeg_url(labels[cid]["image"]))
                elif step == "full_turned":
                    again = replay.ask("full", png_url(upright_photo(labels[cid], True)))
                else:
                    again = replay.ask(step, png_url(crops.cut(upright_photo(labels[cid], r["turned"]), prects[key][0])))
                item["replay"] = again
                item["cause"] = ("batching: the server answers Python's input as it answered Node's" if again == n
                                 else "pixels: the server answers PIL's input as Python did" if again == p
                                 else "neither reply comes back")
            rec["steps"].append(item)
        if r["bank"]["before_rule"] is not None and r["bank"]["before_rule"] != {k: nf[k] for k in reading.BANK_FIELDS}:
            rec["steps"].append({"step": "decision 5", "cause": "decision 5: the whole photo's bank numbers were served"})
        kinds = sorted({i.get("cause", "unexplained").split(":")[0] for i in rec["steps"]})
        rec["cause"] = " + ".join(kinds) if kinds else (
            "reasons only" if decision["python"] == decision["node"] else "same replies; the rules differ")
        causes[rec["cause"]] += 1
        diffs.append(rec)

    bank_rule = []
    for cid, r in sorted(node.items()):
        if r["bank"]["before_rule"] is None:
            continue
        lab = labels[cid]
        bank_rule.append({"id": cid, "served_from": r["bank"]["served_from"],
                          "before": r["bank"]["before_rule"],
                          "after": {k: r["fields"][k] for k in reading.BANK_FIELDS},
                          "label": {k: lab[k] for k in reading.BANK_FIELDS},
                          "right_before": [k for k in reading.BANK_FIELDS if r["bank"]["before_rule"][k] == lab[k]],
                          "right_after": [k for k in reading.BANK_FIELDS if r["fields"][k] == lab[k]],
                          "decision": "review" if r["reasons"] else "pass", "reasons": r["reasons"]})

    # Decision 9 on both readings' served fields, by the Python port (node/test/fixtures/reject.json
    # holds it to the Node.js one). A whole-photo reply that is not JSON is never rejected.
    def outcome_of(fields, valid, why):
        return rules.outcome(rules.reject_reasons(fields) if valid else [], why)

    outcomes, rejected_because, outcome_rows = {}, {}, []
    for who in ("python", "node"):
        counts = {g: collections.Counter() for g in ev.GROUPS}
        because = collections.Counter()
        for cid in labels:
            if who == "python":
                f, valid, why = py[cid]["fields"], py[cid]["fields"] is not None, py[cid]["why"]
            else:
                f, valid, why = node[cid]["fields"], node[cid]["whole_reading_valid"], node[cid]["reasons"]
            o = outcome_of(f, valid, why)
            counts[ev.group(labels[cid])][o] += 1
            if o == "reject":
                because.update(rules.reject_reasons(f))
            if who == "node":
                outcome_rows.append({"id": cid, "outcome": o, "plain": sets.is_plain_paper(labels[cid]),
                                     "reject": rules.reject_reasons(f) if o == "reject" else [],
                                     "primary_right": bool(node[cid]["scores"]["primary"]),
                                     "routing_right": bool(node[cid]["scores"]["routing_number"]),
                                     "account_right": bool(node[cid]["scores"]["account_number"])})
        outcomes[who] = {g: dict(c) for g, c in counts.items()}
        rejected_because[who] = dict(because)
    agreement = step_agreement(node, py_steps)
    pixels = compare_pixels(labels, node, node_dir)
    steps = ("decode", "full", "locate", "turn", "full_turned", "locate_turned", "cut", "micr_crop",
             "amount_numeric_crop", "amount_written_crop", "total")
    node_time = {k: sum(r["timings_ms"].get(k, 0) for r in node.values()) / len(node) / 1000 for k in steps}
    py_map = {"full": "full", "locate": "locate", "full_turned": "D:full", "locate_turned": "D:locate",
              "micr_crop": "D:micr_crop", "amount_numeric_crop": "D:amount_numeric_crop",
              "amount_written_crop": "D:amount_written_crop"}
    py_time = {k: sum(st.get(p, {}).get("seconds", 0) for st in py_steps.values()) / len(py_steps) for k, p in py_map.items()}
    py_time["total"] = sum(py[c]["seconds"] for c in labels) / len(labels)

    results = {"measures": measures, "accept": accept, "outcomes": outcomes, "rejected_because": rejected_because,
               "rejected_standard": [o for o in outcome_rows if o["outcome"] == "reject" and not o["plain"]], "scoring_port_disagreements": port,
               "step_agreement": agreement, "differences": diffs, "causes": dict(causes), "bank_rule": bank_rule,
               "pixels": pixels, "seconds": {"node": node_time, "python_batch_8": py_time},
               "turned": {"node": sum(r["turned"] for r in node.values()),
                          "python": sum(st["D:orient"]["upside_down"] for st in py_steps.values())}}
    (OUT / "results.json").write_text(json.dumps(results, indent=1))

    md = []
    for g in ev.GROUPS:
        rows = [[name, ev.pct(*measures["python"][g][k]), ev.pct(*measures["node"][g][k])] for k, name in MEASURES]
        md.append(ev.table(f"Development, {g}, mode D", ["Measure", "Python (report 08)", "Node.js"], rows))
    keys = [k for k in accept["python"] if k != "reasons"]
    md.append(ev.table("Accept decision", ["", "Python", "Node.js"],
                       [[k, str(accept["python"][k]), str(accept["node"][k])] for k in keys]))
    reasons = sorted(set(accept["python"]["reasons"]) | set(accept["node"]["reasons"]))
    md.append(ev.table("Not passed because (standard checks)", ["Reason", "Python", "Node.js"],
                       [[k, str(accept["python"]["reasons"].get(k, 0)), str(accept["node"]["reasons"].get(k, 0))]
                        for k in reasons]))
    md.append(ev.table("Outcomes (decision 9)", ["Outcome", "Python, standard", "Node.js, standard",
                                                   "Python, plain paper", "Node.js, plain paper"],
                       [[o] + [str(outcomes[w][g].get(o, 0)) for g in ev.GROUPS for w in ("python", "node")][::1]
                        for o in ("pass", "review", "reject")]))
    md.append("**Rejected because**\n\n```\n" + json.dumps({"by_reason": rejected_because, "standard_checks_rejected":
                                                            results["rejected_standard"]}, indent=1) + "\n```\n")
    md.append(ev.table("Same reply text, by step", ["Step", "Same"],
                       [[k, f"{a} of {b}"] for k, (a, b) in agreement.items()]))
    md.append(ev.table("Seconds per check, by step", ["Step", "Node.js, one at a time", "Python, batches of 8"],
                       [[k, f"{node_time[k]:.3f}", f"{py_time[k]:.3f}" if k in py_time else ""] for k in steps]))
    md.append("**Differences**\n\n```\n" + json.dumps({"causes": dict(causes), "checks": diffs}, indent=1) + "\n```\n")
    md.append("**Decision 5**\n\n```\n" + json.dumps(bank_rule, indent=1) + "\n```\n")
    md.append("**Pixels**\n\n```\n" + json.dumps(pixels, indent=1) + "\n```\n")
    md.append(f"Scoring ports disagree on {len(port)} checks.\n")
    (OUT / "tables.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
