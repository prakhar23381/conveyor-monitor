#!/usr/bin/env python
"""Assemble the submission demo video from annotated runs (needs ffmpeg with drawtext).

    python tools/make_demo.py --out out/demo/conveyor_monitor_demo.mp4

Segments (each produced by `python -m conveyor ... --save-video`):
  real parcels clip with injected slow-down / stop / dimmed lights,
  real airport baggage clip, and a simulated stress test with a belt reversal.
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

FONT_DIRS = ["/System/Library/Fonts/Supplemental", "/usr/share/fonts/truetype/dejavu", "/Library/Fonts"]


def find_font(names):
    for d in FONT_DIRS:
        for n in names:
            p = Path(d) / n
            if p.exists():
                return p
    raise SystemExit("no TTF font found; edit FONT_DIRS")


def run(cmd):
    subprocess.run(cmd, check=True)


def esc_path(p: Path) -> str:
    return str(p).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'").replace(" ", "\\ ")


def textfile(tmp: Path, name: str, text: str) -> str:
    p = tmp / f"{name}.txt"
    p.write_text(text)
    return esc_path(p)


def title(tmp, out, dur, lines, bold, reg, size=(1680, 720)):
    w, h = size
    filters = []
    y = 210
    for i, line in enumerate(lines):
        if not line:
            continue
        tf = textfile(tmp, f"{Path(out).stem}_{i}", line)
        font = bold if i == 0 else reg
        fs = 46 if i == 0 else 27
        col = "white" if i < 2 else "0xb0b0b0"
        filters.append(f"drawtext=fontfile={esc_path(font)}:textfile={tf}:fontcolor={col}:fontsize={fs}:x=(w-tw)/2:y={y}")
        y += 100 if i == 0 else 48
    run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=0x1c1c1c:s={w}x{h}:d={dur}:r=30",
         "-vf", ",".join(filters), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)])


def captioned(tmp, src, out, line1, line2, bold, reg, trim=None):
    t1, t2 = textfile(tmp, f"{Path(out).stem}_a", line1), textfile(tmp, f"{Path(out).stem}_b", line2)
    vf = ("drawbox=x=0:y=652:w=1280:h=68:color=black@0.65:t=fill,"
          f"drawtext=fontfile={esc_path(bold)}:textfile={t1}:fontcolor=white:fontsize=24:x=16:y=660,"
          f"drawtext=fontfile={esc_path(reg)}:textfile={t2}:fontcolor=0xdddddd:fontsize=20:x=16:y=692")
    cmd = ["ffmpeg", "-v", "error", "-y"]
    if trim:
        cmd += ["-ss", str(trim[0]), "-t", str(trim[1])]
    cmd += ["-i", str(src), "-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-r", "30", str(out)]
    run(cmd)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="out/demo/conveyor_monitor_demo.mp4")
    ap.add_argument("--parcels", default="out/real_parcels_perturbed/annotated.mp4")
    ap.add_argument("--baggage", default="out/real_baggage/annotated.mp4")
    ap.add_argument("--sim", default="out/demo_yolo_s21/annotated.mp4")
    ap.add_argument("--parcels-note", default="Ground truth 9 crossings  -  counted 9")
    ap.add_argument("--baggage-note", default="Ground truth 21 crossings  -  counted 21, no false counts")
    ap.add_argument("--sim-note", default="Ground truth 26 crossings  -  counted 26 (YOLO11n-seg)")
    args = ap.parse_args()
    bold = find_font(["Arial Bold.ttf", "DejaVuSans-Bold.ttf"])
    reg = find_font(["Arial.ttf", "DejaVuSans.ttf"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        parts = []

        def p(name):
            q = tmp / name
            parts.append(q)
            return q

        title(tmp, p("00.mp4"), 5, ["Conveyor monitor",
                                    "Live: objects passed  |  speed of each object  |  belt speed",
                                    "One fixed, off-angle camera at 720p. Detection, tracking and counting on the belt plane.",
                                    "Real footage (free Pexels clips) scored against hand counts, then a simulated stress test."],
              bold, reg)
        title(tmp, p("01t.mp4"), 4, ["1. Real parcel belt",
                                     "Touching parcels, tall boxes, low camera angle, handheld shake (stabilised)",
                                     "Injected into the real clip: smooth slow-down 5-11 s, full stop 13.7-16.7 s, lights dimmed 19-21.5 s",
                                     args.parcels_note], bold, reg)
        captioned(tmp, args.parcels, p("01.mp4"), "Real footage: parcel sorting belt",
                  "slow-down 5-11 s, stop 13.7-16.7 s, lights dimmed 19-21.5 s. mm/s assume a 1.0 m wide belt",
                  bold, reg)
        title(tmp, p("02t.mp4"), 4, ["2. Real airport baggage belt",
                                     "74 s: uneven spacing, empty stretches, people walking in front, strong camera drift",
                                     args.baggage_note, ""], bold, reg)
        captioned(tmp, args.baggage, p("02.mp4"), "Real footage: airport baggage belt",
                  "people pass between camera and belt at 0-1 s, 19-21 s, 35-38 s and 47-48 s. Belt about 0.45 m/s",
                  bold, reg)
        if args.sim and Path(args.sim).exists():
            title(tmp, p("03t.mp4"), 4, ["3. Simulated stress test (exact ground truth)",
                                         "Speed ramps, 4 s stop, belt reversal, hands, lights off, moving shadow",
                                         args.sim_note, ""], bold, reg)
            captioned(tmp, args.sim, p("03.mp4"), "Simulated scene (unseen random seed)",
                      "belt stops at 22-26 s, reverses at 41-44 s; the count stays net of the back-and-forth",
                      bold, reg, trim=(18, 32))
        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{q}'\n" for q in parts))
        run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "medium", "-movflags", "+faststart", str(out)])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
