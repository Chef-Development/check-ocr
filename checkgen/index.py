"""Build one index of every handwriting sample, with the writer of each.

Usage:
    python -m checkgen.index [--raw data/raw] [--out data/index/handwriting.csv]

Images stay inside the downloaded zip archives. Each row names the archive
(relative to the repository) and the member inside it. The index and its
summary go under data/, which is never committed.

Columns:
    dataset       nist_sd19 | cvl | cvl_digit_strings
    writer_id     NIST: the writer number yyyy of the form folder fyyyy_zz.
                  CVL and CVL Digit Strings: the 4-digit ID in the file names.
                  IDs are only unique within a dataset.
    kind          digit | upper | lower | word | digit_string
    label         the character, word transcription, or digit string
    archive       zip file, relative to the repository
    member        path of the image inside the zip
    field         NIST only: the form box the character came from
                  (digit, upper, lower, const = Constitution paragraph)
    text_no       CVL: text number as used in the file names (1-4, 6-8).
                  CVL Digit Strings: string number (01-26).
    language      CVL: en, or de for the German text. Empty otherwise.
    source_split  the dataset's own partition (NIST hsf_N, CVL trainset or
                  testset, CVL Digit Strings train or eval). Not our splits.

Layouts follow each source's documentation:

* NIST SD19 2nd edition user's guide (Grother and Hanaoka, 2016) and the 1st
  edition guide it refers to. by_write is organised by partition and writer;
  its 2nd-edition PNGs carry no class files. The class comes from by_class:
  each by_class/<hex class>/hsf_N.mit lists, per image, the by_write file it was
  taken from (guide section 6.4), so joining the two gives every by_write image
  its checked class. The train_* files in by_class repeat hsf_{0,1,2,3,6,7} and
  are skipped.
* CVL database readme and paper (Kleber et al., ICDAR 2013). Word images are
  named <writer>-<text>-<line>-<word>-<transcription>.tif. Text 6 in the file
  names is the German Goethe text: the paper's Figure 3 and Listing 1 show
  page 0901-6 holding "Verweile". The XML ground truth agrees with the file
  names for all but 2 of 99,904 words, both in the German text.
* CVL Digit Strings readme and the HDRC 2013 page: file names are
  <digit string>-<ID>-<string number>.png.
"""

import argparse
import collections
import csv
import json
import re
import statistics
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

COLUMNS = [
    "dataset", "writer_id", "kind", "label", "archive", "member",
    "field", "text_no", "language", "source_split",
]

NIST_DIR = "nist-sd19"
CVL_ZIP = "cvl/cvl-database-1-1.zip"
DIGIT_STRING_ZIPS = {
    "train": "cvl-digit-strings/cvl-strings-train.zip",
    "eval": "cvl-digit-strings/cvl-strings-eval.zip",
}
CVL_GERMAN_TEXT = "6"
NIST_FIELDS = {"d": "digit", "u": "upper", "l": "lower", "c": "const"}

DIGITS = "0123456789"
UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LOWER = UPPER.lower()

# Words a check amount is written with.
NUMBER_WORDS = [
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
    "eighty", "ninety",
]
CHECK_WORDS = NUMBER_WORDS + ["hundred", "thousand", "and", "dollars", "cents", "no", "only"]

# Totals stated in the documentation, for comparison.
DOC = {
    "nist_sd19": {
        # 1st edition guide, Table 5 (characters by partition and field).
        "by_partition_field": {
            "hsf_0": {"digit": 53449, "upper": 10790, "lower": 10968, "const": 99208},
            "hsf_1": {"digit": 53312, "upper": 10662, "lower": 10784, "const": 87965},
            "hsf_2": {"digit": 52467, "upper": 10863, "lower": 10883, "const": 61570},
            "hsf_3": {"digit": 63896, "upper": 12636, "lower": 12678, "const": 0},
            "hsf_4": {"digit": 58646, "upper": 11941, "lower": 12000, "const": 0},
            "hsf_6": {"digit": 61094, "upper": 12479, "lower": 12205, "const": 0},
            "hsf_7": {"digit": 60089, "upper": 12092, "lower": 11578, "const": 0},
        },
        "total_characters": 814255,
        # Table 4, "Forms" column of the SD19 1995 release (hsf_5 withheld, hsf_8 unsegmented).
        "forms_by_partition": {"hsf_0": 500, "hsf_1": 500, "hsf_2": 500, "hsf_3": 600,
                               "hsf_4": 500, "hsf_6": 499, "hsf_7": 500},
        # Table 6, all partitions and fields.
        "by_class": dict(zip(
            list(DIGITS) + list(UPPER) + list(LOWER),
            [40363, 44704, 40072, 41112, 39154, 36606, 39937, 41893, 39579, 39533,
             7469, 4526, 11833, 5341, 5785, 10622, 2964, 3673, 13994, 4388,
             2850, 5886, 10487, 9588, 29139, 9744, 3018, 5882, 24272, 11396,
             14604, 5433, 5501, 3203, 5541, 3165,
             11677, 6012, 3286, 11860, 28723, 2961, 4276, 10217, 3152, 2213,
             2957, 17853, 3109, 13316, 3215, 2816, 3499, 16425, 3136, 21227,
             3312, 3378, 3164, 3292, 2746, 3176],
        )),
    },
    "cvl": {
        "writers_readme": 310,   # readme and Zenodo record
        "writers_paper": 311,    # paper; the readme of v1.1 merges 0266 into 0265
        "words_paper": 99904,
        "pages": 27 * 7 + 283 * 5,
    },
    "cvl_digit_strings": {
        "train_images": 1262,
        "train_writers_approx": 120,
        "strings_train": 10,
        "hddb_writers": 303,     # HDRC 2013 paper, whole CVL Handwritten Digit database
        "hddb_strings": 26,
    },
}


def rel(path: Path) -> str:
    """Path relative to the repo, so no machine paths end up in the index."""
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return path.as_posix()


def char_kind(c: str) -> str:
    if c in DIGITS:
        return "digit"
    if c in UPPER:
        return "upper"
    if c in LOWER:
        return "lower"
    raise ValueError(f"unexpected class {c!r}")


def parse_mit(text: str):
    """A .mit file: an integer count, then one '<png> <by_write path>' line per entry."""
    lines = [ln.split() for ln in text.splitlines() if ln.strip()]
    count = int(lines[0][0])
    entries = [ln for ln in lines[1:]]
    if len(entries) != count or any(len(e) != 2 for e in entries):
        raise ValueError(f"malformed .mit: header says {count}, found {len(entries)} entries")
    return entries


def normalize_origin(origin: str) -> str:
    """Rewrite a .mit origin to the by_write PNG name.

    The guide (2nd edition, section 1.2) names each PNG <mis name>_<index>.png
    with the index counted from 00000, and by_write uses five digits throughout.
    The 2nd-edition .mit files write indexes of 100 and above with six digits
    (d3600_46_000107.png for entry 107), so the index is re-read as a number.
    """
    m = re.fullmatch(r"f(\d{4}_\d{2})/([dulc])\1/\2\1_(\d+)\.png", origin)
    if not m:
        raise ValueError(f"unexpected .mit origin {origin!r}")
    form, field, idx = m.groups()
    return f"f{form}/{field}{form}/{field}{form}_{int(idx):05d}.png"


def index_nist(raw: Path):
    class_zip = raw / NIST_DIR / "by_class.zip"
    write_zip = raw / NIST_DIR / "by_write.zip"
    labels = {}
    mit_re = re.compile(r"^by_class/([0-9a-f]{2})/(hsf_\d)\.mit$")
    png_counts = collections.Counter()
    with zipfile.ZipFile(class_zip) as zc:
        names = zc.namelist()
        for name in names:
            m = re.match(r"^by_class/([0-9a-f]{2})/(hsf_\d)/[^/]+\.png$", name)
            if m:
                png_counts[m.groups()] += 1
        for name in names:
            m = mit_re.match(name)
            if not m:
                continue
            hexcls, part = m.groups()
            cls = chr(int(hexcls, 16))
            entries = parse_mit(zc.read(name).decode("ascii"))
            if len(entries) != png_counts[(hexcls, part)]:
                raise ValueError(f"{name}: {len(entries)} entries but "
                                 f"{png_counts[(hexcls, part)]} images")
            for _png, origin in entries:
                member = f"by_write/{part}/{normalize_origin(origin)}"
                if labels.setdefault(member, cls) != cls:
                    raise ValueError(f"{member} has two classes")

    rows, unlabeled = [], []
    folders = collections.defaultdict(set)
    with zipfile.ZipFile(write_zip) as zw:
        for member in zw.namelist():
            if not member.endswith(".png"):
                continue
            # by_write/hsf_N/fyyyy_zz/<p>yyyy_zz/<p>yyyy_zz_nnnnn.png
            _, part, form, misdir, _fname = member.split("/")
            writer = form[1:5]
            folders[writer].add(f"{part}/{form}")
            cls = labels.pop(member, None)
            if cls is None:
                unlabeled.append(member)
                continue
            field = NIST_FIELDS[misdir[0]]
            rows.append(("nist_sd19", writer, char_kind(cls), cls, rel(write_zip), member,
                         field, "", "", part))
    if labels:
        raise ValueError(f"{len(labels)} by_class entries point to missing by_write files")
    if unlabeled:
        raise ValueError(f"{len(unlabeled)} by_write images have no class, e.g. {unlabeled[:3]}")
    # The guide says the writer number identifies the writer. A writer number with
    # two form folders is kept as one writer, so both forms land in the same set.
    multi = {w: sorted(f) for w, f in folders.items() if len(f) > 1}
    return rows, multi


def index_cvl(raw: Path):
    path = raw / CVL_ZIP
    rows = []
    with zipfile.ZipFile(path) as z:
        for member in z.namelist():
            parts = member.split("/")
            if len(parts) != 5 or parts[2] != "words" or not member.endswith(".tif"):
                continue
            split = parts[1]
            writer, text_no, _line, _word, label = parts[4][:-4].split("-", 4)
            if writer != parts[3]:
                raise ValueError(f"{member}: folder and file name disagree on the writer")
            lang = "de" if text_no == CVL_GERMAN_TEXT else "en"
            rows.append(("cvl", writer, "word", label, rel(path), member, "", text_no, lang, split))
    german = {r[7] for r in rows if r[3] == "Verweile"}
    if german != {CVL_GERMAN_TEXT}:
        raise ValueError(f"'Verweile' found in texts {german}, expected only {CVL_GERMAN_TEXT}")
    return rows


def index_digit_strings(raw: Path):
    rows = []
    name_re = re.compile(r"^(\d+)-(\d{4})-(\d{2})\.png$")
    for split, zrel in DIGIT_STRING_ZIPS.items():
        path = raw / zrel
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():
                if not member.endswith(".png"):
                    continue
                m = name_re.match(member.rsplit("/", 1)[-1])
                if not m:
                    raise ValueError(f"unexpected file name {member}")
                digits, writer, string_no = m.groups()
                rows.append(("cvl_digit_strings", writer, "digit_string", digits, rel(path),
                             member, "", string_no, "", split))
    return rows


# ---------------------------------------------------------------- statistics

def nist_class_counts(rows):
    """{writer_id: Counter(class -> samples)} over all fields of the form."""
    counts = collections.defaultdict(collections.Counter)
    for r in rows:
        if r[0] == "nist_sd19":
            counts[r[1]][r[3]] += 1
    return counts


def _five_of_every_digit(c):
    return all(c[d] >= 5 for d in DIGITS)


# Eligibility rules for a NIST writer, over the writer's classes from all form fields.
# "brief" is the rule in brief 02. The others are alternatives for the project owner.
ELIGIBILITY_RULES = {
    "brief": lambda c: (_five_of_every_digit(c)
                        and all(c[x] >= 1 for x in UPPER) and all(c[x] >= 1 for x in LOWER)),
    "uppercase": lambda c: _five_of_every_digit(c) and all(c[x] >= 1 for x in UPPER),
    "either-case": lambda c: (_five_of_every_digit(c)
                              and all(c[u] + c[l] >= 1 for u, l in zip(UPPER, LOWER))),
}


def nist_is_eligible(counter, rule="brief") -> bool:
    return ELIGIBILITY_RULES[rule](counter)


def nist_eligible(rows, rule="brief"):
    counts = nist_class_counts(rows)
    return sorted(w for w, c in counts.items() if nist_is_eligible(c, rule))


def cvl_english_writers(rows):
    return sorted({r[1] for r in rows if r[0] == "cvl" and r[8] == "en"})


def summarize(rows):
    s = {}
    nist = [r for r in rows if r[0] == "nist_sd19"]
    by_pf = collections.defaultdict(collections.Counter)
    for r in nist:
        by_pf[r[9]][r[6]] += 1
    writers_by_part = collections.defaultdict(set)
    for r in nist:
        writers_by_part[r[9]].add(r[1])
    by_class = collections.Counter(r[3] for r in nist)
    counts = nist_class_counts(rows)
    field_only = collections.defaultdict(collections.Counter)
    for r in nist:
        if r[6] != "const":
            field_only[r[1]][r[3]] += 1
    eligible = [w for w, c in counts.items() if nist_is_eligible(c)]
    digits_ok = [w for w, c in counts.items() if all(c[d] >= 5 for d in DIGITS)]
    upper_ok = [w for w, c in counts.items() if all(c[x] >= 1 for x in UPPER)]
    lower_ok = [w for w, c in counts.items() if all(c[x] >= 1 for x in LOWER)]
    s["nist_sd19"] = {
        "samples": len(nist),
        "writers": len(counts),
        "writers_by_partition": {p: len(w) for p, w in sorted(writers_by_part.items())},
        "samples_by_partition_field": {p: dict(c) for p, c in sorted(by_pf.items())},
        "samples_by_class": dict(sorted(by_class.items())),
        "samples_by_kind": dict(collections.Counter(r[2] for r in nist)),
        "eligible_writers": len(eligible),
        "eligible_writers_by_partition": dict(collections.Counter(
            next(iter(p for p, ws in writers_by_part.items() if w in ws)) for w in eligible)),
        "writers_with_5_of_every_digit": len(digits_ok),
        "writers_with_every_uppercase": len(upper_ok),
        "writers_with_every_lowercase": len(lower_ok),
        "eligible_writers_without_constitution_box": sum(
            nist_is_eligible(c) for c in field_only.values()),
        "eligible_writers_by_rule": {
            rule: sum(nist_is_eligible(c, rule) for c in counts.values())
            for rule in ELIGIBILITY_RULES},
    }
    doc = DOC["nist_sd19"]
    s["nist_sd19"]["differences_from_documentation"] = {
        "by_partition_field": {
            f"{p}/{f}": {"documented": n, "indexed": by_pf[p][f]}
            for p, fields in doc["by_partition_field"].items() for f, n in fields.items()
            if by_pf[p][f] != n},
        "by_class": {c: {"documented": n, "indexed": by_class[c]}
                     for c, n in doc["by_class"].items() if by_class[c] != n},
        "writers_vs_forms": {p: {"documented_forms": n, "indexed_writers": len(writers_by_part[p])}
                             for p, n in doc["forms_by_partition"].items()
                             if len(writers_by_part[p]) != n},
        "total": {"documented": doc["total_characters"], "indexed": len(nist)},
    }

    cvl = [r for r in rows if r[0] == "cvl"]
    en = [r for r in cvl if r[8] == "en"]
    cvl_writers = sorted({r[1] for r in cvl})
    en_writers = sorted({r[1] for r in en})
    per_writer = {w: collections.Counter() for w in en_writers}
    for r in en:
        per_writer[r[1]][r[3].lower()] += 1
    words = {}
    for word in CHECK_WORDS:
        n = [per_writer[w][word] for w in en_writers]
        words[word] = {
            "total": sum(n),
            "writers_with_any": sum(1 for x in n if x),
            "mean_per_writer": round(sum(n) / len(n), 3) if n else 0,
            "median_per_writer": statistics.median(n) if n else 0,
            "min_per_writer": min(n) if n else 0,
            "max_per_writer": max(n) if n else 0,
        }
    pages = {(r[1], r[7]) for r in cvl}
    s["cvl"] = {
        "words": len(cvl),
        "english_words": len(en),
        "german_words": len(cvl) - len(en),
        "writers": len(cvl_writers),
        "writers_with_english": len(en_writers),
        "pages_with_words": len(pages),
        "words_by_text": dict(sorted(collections.Counter(r[7] for r in cvl).items())),
        "writers_by_text": dict(sorted(collections.Counter(t for _, t in pages).items())),
        "english_vocabulary_exact": len({r[3] for r in en}),
        "english_vocabulary_lowercased": len({r[3].lower() for r in en}),
        "english_vocabulary_lowercased_letters_only": len(
            {r[3].lower() for r in en if re.fullmatch(r"[A-Za-z]+", r[3])}),
        "source_split_writers": {sp: len({r[1] for r in cvl if r[9] == sp})
                                 for sp in sorted({r[9] for r in cvl})},
        "check_words_per_writer": words,
        "documented": DOC["cvl"],
    }

    ds = [r for r in rows if r[0] == "cvl_digit_strings"]
    ds_writers = {r[1] for r in ds}
    s["cvl_digit_strings"] = {
        "images": len(ds),
        "images_by_split": dict(collections.Counter(r[9] for r in ds)),
        "writers": len(ds_writers),
        "writers_by_split": {sp: len({r[1] for r in ds if r[9] == sp}) for sp in DIGIT_STRING_ZIPS},
        "distinct_strings": len({r[3] for r in ds}),
        "ids_also_cvl_database_ids": len(ds_writers & set(cvl_writers)),
        "documented": DOC["cvl_digit_strings"],
    }
    return s


def write_index(rows, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)
    tmp.replace(out)


def read_index(path: Path):
    """Rows as tuples in COLUMNS order."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r)
        if header != COLUMNS:
            raise ValueError(f"unexpected index columns {header}")
        return [tuple(row) for row in r]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=Path, default=REPO / "data" / "raw")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "index" / "handwriting.csv")
    args = ap.parse_args(argv)

    nist_rows, multi_form = index_nist(args.raw)
    rows = nist_rows + index_cvl(args.raw) + index_digit_strings(args.raw)
    rows.sort(key=lambda r: (r[0], r[1], r[5]))
    write_index(rows, args.out)
    summary = summarize(rows)
    summary["nist_sd19"]["forms"] = len({r[5].split("/")[2] for r in nist_rows})
    summary["nist_sd19"]["writers_with_more_than_one_form"] = len(multi_form)
    (args.out.parent / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"wrote {len(rows):,} rows to {rel(args.out)}")
    json.dump(summary, sys.stdout, indent=2, ensure_ascii=False)
    print()


if __name__ == "__main__":
    main()
