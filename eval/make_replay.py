"""Draw a replay of one recorded InteractivePlanner game as an animated GIF (docs/replay.gif).

Nothing is run again: the task, plan, commands and game replies are read from
eval/results/valid_unseen/interactive_lora.jsonl.gz. Needs Pillow.

Usage:
    python eval/make_replay.py
    python eval/make_replay.py --task "salt shaker in the cabinet" --out docs/replay.gif
"""
import argparse
import gzip
import json
import os
import textwrap

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
W, H, PAD, SIZE, LINE = 960, 640, 28, 17, 24
BG, TEXT, MUTED, ACCENT, DONE = "#0d1117", "#e6edf3", "#8b949e", "#00b894", "#f0b429"


def find_game(task):
    path = os.path.join(ROOT, "eval", "results", "valid_unseen", "interactive_lora.jsonl.gz")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if task.lower() in r["task_desc"].lower():
                return r
    raise SystemExit(f"no game with {task!r}")


def frame(rec, shown, finished):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    font, bold = ImageFont.truetype(FONT, SIZE), ImageFont.truetype(BOLD, SIZE)
    small = ImageFont.truetype(FONT, SIZE - 3)
    y = PAD
    d.text((PAD, y), "ALFWorld valid_unseen: a room never seen in training", font=small, fill=MUTED)
    y += LINE
    d.text((PAD, y), "InteractivePlanner (LoRA), replay of a recorded run", font=small, fill=MUTED)
    y += LINE + 10
    d.text((PAD, y), "Task: " + rec["task_desc"], font=bold, fill=TEXT)
    y += LINE + 4
    d.text((PAD, y), "Plan from TaskDecomposer:", font=font, fill=MUTED)
    y += LINE
    for i, step in enumerate(rec["plan"], 1):
        for j, part in enumerate(textwrap.wrap(step, 80)):
            d.text((PAD + 14, y), (f"{i}. " if j == 0 else "   ") + part, font=small, fill=MUTED)
            y += LINE - 4
    y += 12
    d.line((PAD, y, W - PAD, y), fill="#30363d", width=1)
    y += 12
    trace = rec["trace"][:shown]
    rows = 7
    first = max(0, len(trace) - rows)
    for k, t in enumerate(trace[first:], first + 1):
        new = k == len(trace)
        d.text((PAD, y), f"{k:>2} > {t['command']}", font=bold if new else font, fill=ACCENT if new else TEXT)
        y += LINE - 2
        reply = textwrap.shorten(t["obs"], 86, placeholder=" ...")
        d.text((PAD + 50, y), reply, font=small, fill=TEXT if new else MUTED)
        y += LINE + 2
    if finished:
        msg = f"Task finished in {len(rec['trace'])} commands (limit 50)."
        d.rectangle((0, H - 46, W, H), fill="#161b22")
        d.text((PAD, H - 36), msg, font=bold, fill=DONE)
    return img.convert("P", palette=Image.ADAPTIVE, colors=32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="salt shaker in the cabinet beside the fridge")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "replay.gif"))
    args = ap.parse_args()
    rec = find_game(args.task)
    n = len(rec["trace"])
    frames = [frame(rec, 0, False)] + [frame(rec, k, False) for k in range(1, n + 1)] + [frame(rec, n, True)]
    durations = [2500] + [1300] * n + [4000]
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(args.out, os.path.getsize(args.out), "bytes,", len(frames), "frames,", "won" if rec["success"] else "lost")


if __name__ == "__main__":
    main()
