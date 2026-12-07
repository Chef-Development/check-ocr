"""The print file for a clean-rendered set: one unit per US Letter page, checks at true size.

Usage:
    python -m checkgen.printsheet --src data/sets/development_clean --out data/print/development.pdf

Each page holds one unit's clean checks (300 dpi PNGs), stacked and centred at
true size, with thin cut lines just outside each check and the unit's position
in small type in the top margin. Nothing is drawn on a check. Every check is
embedded as its own image (JPEG, quality 95, no chroma subsampling) and placed
by its 300 dpi size, so it prints at true size when the printer does not scale.

A business check (8.5 by 3.5 inches) is as wide as a Letter page, so its left
and right edges fall in the margin most printers leave unprinted (1/8 to 1/4
inch). Three business checks would not fit with any gap, but a unit's three
checks have never been all business in the development set.
"""

import argparse
import collections
import io
import json
import sys
from pathlib import Path

from PIL import Image

PAGE_PT = (612.0, 792.0)        # US Letter, 8.5 by 11 inches
TOP_BAND_PT = 22.0              # top margin holding the unit's position
MAX_GAP_PT = 36.0
CUT_OFFSET_PT = 1.5             # cut lines sit this far outside the check
CUT_WIDTH_PT = 0.3
DPI = 300


def _jpeg(path: Path):
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=95, subsampling=0)
        return buf.getvalue(), rgb.size


def layout(sizes_px):
    """(x, y, w, h) in points for checks stacked top to bottom below the top band."""
    sizes = [(w * 72 / DPI, h * 72 / DPI) for w, h in sizes_px]
    free = PAGE_PT[1] - TOP_BAND_PT - sum(h for _, h in sizes)
    if free < 0:
        raise ValueError("the checks do not fit on one page")
    gap = min(MAX_GAP_PT, free / (len(sizes) + 1))   # a gap above each check and below the last
    out, top = [], PAGE_PT[1] - TOP_BAND_PT
    for w, h in sizes:
        top -= gap
        out.append(((PAGE_PT[0] - w) / 2, top - h, w, h))
        top -= h
    return out


class _Pdf:
    """A minimal PDF writer: pages of images, lines and Helvetica text."""

    def __init__(self):
        self.objects = []

    def add(self, body: bytes) -> int:
        self.objects.append(body)
        return len(self.objects)

    def stream(self, header: str, data: bytes) -> int:
        return self.add(f"<< {header} /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream")

    def write(self, path: Path, page_ids, font_id, pages_id):
        kids = " ".join(f"{p} 0 R" for p in page_ids)
        self.objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode()
        catalog = self.add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode())
        out = io.BytesIO()
        out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = []
        for i, body in enumerate(self.objects, 1):
            offsets.append(out.tell())
            out.write(f"{i} 0 obj\n".encode() + body + b"\nendobj\n")
        xref = out.tell()
        out.write(f"xref\n0 {len(self.objects) + 1}\n0000000000 65535 f \n".encode())
        for off in offsets:
            out.write(f"{off:010d} 00000 n \n".encode())
        out.write(f"trailer\n<< /Size {len(self.objects) + 1} /Root {catalog} 0 R >>\nstartxref\n{xref}\n%%EOF\n"
                  .encode())
        path.write_bytes(out.getvalue())


def build(src: Path, out: Path):
    labels = [json.loads(line) for line in (src / "labels.jsonl").read_text().splitlines() if line.strip()]
    units = collections.defaultdict(list)
    for lab in labels:
        u = lab["unit"]
        units[(u["set"], u["position"])].append(u["check"])
    pdf = _Pdf()
    pages_id = pdf.add(b"")
    font_id = pdf.add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids = []
    for (set_name, position), checks in sorted(units.items()):
        images, ops = [], []
        paths = [src / f"{set_name}-{position:04d}-{i:02d}.png" for i in sorted(checks)]
        encoded = [_jpeg(p) for p in paths]
        for k, ((data, (w, h)), (x, y, pw, ph)) in enumerate(zip(encoded, layout([e[1] for e in encoded]))):
            images.append(pdf.stream(f"/Type /XObject /Subtype /Image /Width {w} /Height {h} "
                                     "/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode", data))
            ops.append(f"q {pw:.3f} 0 0 {ph:.3f} {x:.3f} {y:.3f} cm /Im{k} Do Q")
            o = CUT_OFFSET_PT
            ops.append(f"q 0.6 G {CUT_WIDTH_PT} w {x - o:.3f} {y - o:.3f} {pw + 2 * o:.3f} {ph + 2 * o:.3f} re S Q")
        ops.append(f"BT /F1 7 Tf 0.35 g 36 {PAGE_PT[1] - 14:.1f} Td ({set_name} unit {position:04d}) Tj ET")
        content = pdf.stream("", "\n".join(ops).encode())
        xobjects = " ".join(f"/Im{k} {i} 0 R" for k, i in enumerate(images))
        page_ids.append(pdf.add(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 {PAGE_PT[0]:.0f} {PAGE_PT[1]:.0f}] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> /XObject << {xobjects} >> >> "
            f"/Contents {content} 0 R >>".encode()))
    out.parent.mkdir(parents=True, exist_ok=True)
    pdf.write(out, page_ids, font_id, pages_id)
    return len(page_ids)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    pages = build(args.src, args.out)
    print(f"wrote {pages} pages to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
