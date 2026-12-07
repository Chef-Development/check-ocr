"""Write sets.sha256: each rendered set's check count and the SHA-256 of its labels.jsonl.

Usage:
    python -m checkgen.sethashes training calibration probes test development development_clean

The file holds nothing else about the sets; the sets themselves stay under data/.
"""

import hashlib
import sys

from checkgen.index import REPO

OUT = REPO / "sets.sha256"


def render_hashes(names) -> str:
    lines = ["# SHA-256 of each rendered set's labels.jsonl. The sets stay on the training machine",
             "# (data/ is never committed); only their label hashes and check counts are public.",
             "# Checks per set:"]
    rows = []
    for name in names:
        data = (REPO / "data" / "sets" / name / "labels.jsonl").read_bytes()
        lines.append(f"# {name}: {data.count(b'\n')}")
        rows.append(f"{hashlib.sha256(data).hexdigest()}  data/sets/{name}/labels.jsonl")
    return "\n".join(lines + rows) + "\n"


def main(argv=None):
    names = sys.argv[1:] if argv is None else argv
    OUT.write_text(render_hashes(names))
    print(OUT.read_text(), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
