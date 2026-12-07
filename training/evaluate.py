"""Score the generation runs of brief 05 and write the tables (no GPU).

    python -m training.evaluate

Reads runs/05/generate/ and the development and probe labels; writes runs/05/eval/results.json,
runs/05/eval/tables.md and one errors file per trained model.
"""

import json
import statistics
import sys

from training import scoring, sets
from training.sets import REPO

GEN = REPO / "runs" / "05" / "generate"
OUT = REPO / "runs" / "05" / "eval"
MODELS = {"qwen3.5-2b": "Qwen3.5-2B", "qwen3-vl-2b": "Qwen3-VL-2B"}
GROUPS = ("standard", "plain paper")
FIELD_ROWS = (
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
    ("payee", "Payee (case and spaces folded)"),
    ("payee_strict", "Payee, exact text"),
    ("payer_name", "Payer name (folded)"),
    ("payer_name_strict", "Payer name, exact"),
    ("payer_address", "Payer address (folded)"),
    ("payer_address_strict", "Payer address, exact"),
    ("bank_name", "Bank name (folded)"),
    ("bank_name_strict", "Bank name, exact"),
    ("memo", "Memo (folded)"),
    ("memo_strict", "Memo, exact"),
    ("signature_present", "Signature present"),
)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def group(label):
    return "plain paper" if sets.is_plain_paper(label) else "standard"


def pct(c, n):
    return "n/a" if not n else f"{100 * c / n:.1f}% ({c}/{n})"


def by_id(rows, mode=None):
    return {r["id"]: r for r in rows if mode is None or r["mode"] == mode}


def score_model(tag, labels, run_files, prepare=lambda text: text):
    """Scores of one model's runs on the development set, by configuration and group.

    prepare changes the output text before parsing; only the informational unfenced row uses it.
    """
    result = {}
    full_rows = by_id(read_jsonl(run_files["full"]))
    full_scores = {}
    for cid, row in full_rows.items():
        lab = labels[cid]
        out = scoring.parse(prepare(row["output"]))
        full_scores[cid] = scoring.score_full(lab, out)
        full_scores[cid]["seconds"] = row["seconds"]
        full_scores[cid]["cut_off"] = row["cut_off"]
    result["full"] = full_scores
    if "split" in run_files:
        split = read_jsonl(run_files["split"])
        figs, words = by_id(split, "amount_numeric"), by_id(split, "amount_written")
        split_scores = {}
        for cid in full_scores:
            lab = labels[cid]
            s = scoring.score_split(lab, scoring.parse(figs[cid]["output"]), scoring.parse(words[cid]["output"]), full_scores[cid])
            s["seconds"] = figs[cid]["seconds"] + words[cid]["seconds"]
            s["seconds_full_and_split"] = s["seconds"] + full_scores[cid]["seconds"]
            split_scores[cid] = s
        result["split"] = split_scores
    return result


def tallies(scores, labels):
    out = {}
    for g in GROUPS:
        chosen = [s for cid, s in scores.items() if group(labels[cid]) == g]
        keys = sorted({k for s in chosen for k in s if isinstance(s[k], bool)})
        t = scoring.tally(chosen, keys)
        secs = [s["seconds"] for s in chosen]
        t["seconds_mean"] = statistics.mean(secs) if secs else None
        t["checks"] = len(chosen)
        out[g] = t
    return out


def probe_results(tag, labels):
    out = {}
    full = by_id(read_jsonl(GEN / tag / "probes-full-first200.jsonl"))
    split = read_jsonl(GEN / tag / "probes-split-first200.jsonl")
    figs, words = by_id(split, "amount_numeric"), by_id(split, "amount_written")
    for mode in ("full", "split"):
        counts = dict.fromkeys(scoring.PROBE_OUTCOMES, 0)
        by_kind = {}
        for cid in full:
            lab = labels[cid]
            if mode == "full":
                o = scoring.parse(full[cid]["output"])
                f, w = scoring.get(o, "amount_numeric"), scoring.get(o, "amount_written")
            else:
                f = scoring.get(scoring.parse(figs[cid]["output"]), "amount_numeric")
                w = scoring.get(scoring.parse(words[cid]["output"]), "amount_written")
            outcome = scoring.probe_outcome(lab, f, w)
            counts[outcome] += 1
            by_kind.setdefault(lab["mismatch"], dict.fromkeys(scoring.PROBE_OUTCOMES, 0))[outcome] += 1
        out[mode] = {"counts": counts, "checks": len(full), "by_kind": by_kind}
    return out


def errors(tag, labels, model_scores, run_files):
    """Every wrong field of the trained model's full-prompt reading, label against output."""
    rows = by_id(read_jsonl(run_files["full"]))
    split = by_id(read_jsonl(run_files["split"]), "amount_numeric"), by_id(read_jsonl(run_files["split"]), "amount_written")
    out = []
    for cid, s in model_scores["full"].items():
        lab = labels[cid]
        parsed = scoring.parse(rows[cid]["output"])
        wrong = [k for k in scoring.MEASURES if k in s and not s[k] and not k.endswith("_strict") and k != "primary"]
        if not wrong and not s["invalid"]:
            continue
        out.append({
            "id": cid, "group": group(lab), "wrong": wrong, "invalid": s["invalid"],
            "label": {k: lab[k] for k in ("routing_number", "account_number", "check_number", "amount_numeric", "amount_written",
                                          "date", "payee", "payer_name", "payer_address", "bank_name", "memo", "signature_present")},
            "output": parsed if parsed is not None else rows[cid]["output"],
            "split": {"amount_numeric": split[0][cid]["output"], "amount_written": split[1][cid]["output"]},
            "style": lab["style"], "camera": lab["camera"], "mismatch": lab["mismatch"], "unseen_format": lab["unseen_format"],
        })
    return out


def table(title, header, rows):
    lines = [f"**{title}**", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def main():
    dev = {r["id"]: r for r in sets.load("development")}
    probes = {r["id"]: r for r in sets.load("probes")}
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for tag in MODELS:
        trained = score_model(tag, dev, {"full": GEN / tag / "development-full.jsonl", "split": GEN / tag / "development-split.jsonl"})
        base_file = {"full": GEN / (tag + "-base") / "development-full-one-per-unit.jsonl"}
        base = score_model(tag + "-base", dev, base_file)
        base_unfenced = score_model(tag + "-base", dev, base_file, prepare=scoring.unfence)
        results[tag] = {
            "trained_full": tallies(trained["full"], dev),
            "trained_split": tallies(trained["split"], dev),
            "base_full": tallies(base["full"], dev),
            "base_full_unfenced": tallies(base_unfenced["full"], dev),
            "probes": probe_results(tag, probes),
            "base_outputs_sample": [r["output"][:300] for r in read_jsonl(GEN / (tag + "-base") / "development-full-one-per-unit.jsonl")[:3]],
        }
        errs = errors(tag, dev, trained, {"full": GEN / tag / "development-full.jsonl", "split": GEN / tag / "development-split.jsonl"})
        with open(OUT / f"errors-{tag}.jsonl", "w") as f:
            for e in errs:
                f.write(json.dumps(e) + "\n")
    (OUT / "results.json").write_text(json.dumps(results, indent=2))

    md = []
    names = list(MODELS)
    for g in GROUPS:
        md.append(f"### {g.capitalize()} checks\n")
        cols = [f"{MODELS[t]}" for t in names]
        rows = []
        for cfg, label in (("trained_full", "Trained, full prompt"), ("trained_split", "Trained, amounts from the two single-amount prompts"), ("base_full", "Base, full prompt (one check per unit)"), ("base_full_unfenced", "Base, code fence removed (information only)")):
            rows.append([label] + [pct(*results[t][cfg][g]["primary"]) for t in names])
        md.append(table("Primary measure: routing, account and amount all correct", ["Configuration"] + cols, rows))
        rows = []
        for key, label in FIELD_ROWS:
            rows.append([label] + [pct(*results[t]["trained_full"][g][key]) for t in names] + [pct(*results[t]["base_full"][g][key]) for t in names])
        md.append(table("Field accuracy, full prompt", ["Field"] + [f"{MODELS[t]} trained" for t in names] + [f"{MODELS[t]} base" for t in names], rows))
        rows = []
        for key, label in (("amount", "Amount (words, else figures)"), ("amount_numeric", "Figures, by value"), ("amount_numeric_strict", "Figures, exact text"), ("amount_written", "Words, by value"), ("amount_written_strict", "Words, exact text")):
            rows.append([label] + [pct(*results[t]["trained_full"][g][key]) for t in names] + [pct(*results[t]["trained_split"][g][key]) for t in names])
        md.append(table("Amounts, trained models: full prompt against the two single-amount prompts", ["Field"] + [f"{MODELS[t]} full" for t in names] + [f"{MODELS[t]} single-amount" for t in names], rows))
        rows = [
            ["Full prompt, trained"] + [pct(*results[t]["trained_full"][g]["invalid"]) for t in names],
            ["Figures-only prompt, trained"] + [pct(*results[t]["trained_split"][g]["invalid_figures"]) for t in names],
            ["Words-only prompt, trained"] + [pct(*results[t]["trained_split"][g]["invalid_words"]) for t in names],
            ["Full prompt, base"] + [pct(*results[t]["base_full"][g]["invalid"]) for t in names],
            ["Full prompt, base, code fence removed (information only)"] + [pct(*results[t]["base_full_unfenced"][g]["invalid"]) for t in names],
            ["Full prompt, trained: output cut off at the token limit"] + [pct(*results[t]["trained_full"][g]["cut_off"]) for t in names],
        ]
        md.append(table("Invalid JSON", ["Run"] + cols, rows))
        f = lambda x: "n/a" if x is None else f"{x:.2f}"  # noqa: E731
        rows = [
            ["Full prompt, trained"] + [f(results[t]["trained_full"][g]["seconds_mean"]) for t in names],
            ["Both single-amount prompts, trained"] + [f(results[t]["trained_split"][g]["seconds_mean"]) for t in names],
            ["Full prompt, base"] + [f(results[t]["base_full"][g]["seconds_mean"]) for t in names],
        ]
        md.append(table("Seconds per check", ["Run"] + cols, rows))
    md.append("### Probes (first 200, every check mismatched)\n")
    rows = []
    for outcome in scoring.PROBE_OUTCOMES:
        rows.append([outcome] + [pct(results[t]["probes"][m]["counts"][outcome], results[t]["probes"][m]["checks"]) for t in names for m in ("full", "split")])
    md.append(table("Probe outcomes", ["Outcome"] + [f"{MODELS[t]} {m}" for t in names for m in ("full", "single-amount")], rows))
    (OUT / "tables.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
