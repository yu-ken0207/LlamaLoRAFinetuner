"""Draw the valid_unseen charts: per-step scores per agent (docs/eval-*.png) and game success (docs/game-*.png)."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "eval", "results", "valid_unseen")
OUT = os.path.join(ROOT, "docs")

PANELS = [
    ("TaskActionClassifier", "classifier", "accuracy", "accuracy", True),
    ("SubTaskPlanner", "planner", "normalized_match", "command match", True),
    ("TaskDecomposer", "decomposer", "rougeL_f1", "ROUGE-L F1", False),
]
VARIANTS = [("base", "Base, training prompt"), ("prompted", "Base, prompted (few-shot)"),
            ("lora", "With LoRA")]
THEMES = {
    "light": {"bg": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e6e6e6",
              "series": ["#257de0", "#f47230", "#00b894"], "published": "#bdbdbd"},
    "dark": {"bg": "#0d1117", "text": "#efefef", "muted": "#9c9c9c", "grid": "#30363d",
             "series": ["#338ced", "#e76624", "#00a888"], "published": "#555b63"},
}


def load(task, variant):
    with open(os.path.join(RES, f"{task}_{variant}.summary.json"), encoding="utf-8") as f:
        return json.load(f)


def draw(theme):
    t = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), dpi=150)
    fig.patch.set_facecolor(t["bg"])
    for ax, (name, task, key, metric, is_pct) in zip(axes, PANELS):
        ax.set_facecolor(t["bg"])
        vals = [load(task, v)[key] for v, _ in VARIANTS]
        for i, v in enumerate(vals):
            ax.bar(i, v, width=0.62, color=t["series"][i], zorder=3)
            label = f"{100 * v:.1f}%" if is_pct else f"{v:.3f}"
            ax.text(i, v + 0.025, label, ha="center", va="bottom", color=t["text"], fontsize=10.5)
        ax.set_ylim(0, 1.12)
        ax.set_xlim(-0.6, 2.6)
        ax.set_xticks([])
        ticks = [0, 0.25, 0.5, 0.75, 1.0]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{int(100 * x)}%" for x in ticks] if is_pct else [f"{x:.2f}" for x in ticks],
                           color=t["muted"], fontsize=9)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", color=t["grid"], linewidth=0.8, zorder=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.axhline(0, color=t["muted"], linewidth=0.8, zorder=4)
        ax.set_title(f"{name}\n", color=t["text"], fontsize=11.5, fontweight="bold", loc="left")
        ax.text(0, 1.035, metric, transform=ax.transAxes, color=t["muted"], fontsize=9.5, va="bottom")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in t["series"]]
    leg = fig.legend(handles, [h for _, h in VARIANTS], loc="lower center", ncol=3, frameon=False,
                     fontsize=10, bbox_to_anchor=(0.5, -0.01))
    for txt in leg.get_texts():
        txt.set_color(t["text"])
    fig.text(0.01, 0.995, "ALFWorld valid_unseen (rooms not seen in training), greedy decoding",
             color=t["muted"], fontsize=9.5, va="top")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"eval-{theme}.png")
    fig.savefig(path, facecolor=t["bg"])
    plt.close(fig)
    print(path)


# Published results on the same 134 valid_unseen games, under different setups (see README).
PUBLISHED = [("ETO, Llama-2-7B (Song et al., 2024)", 0.724), ("ReAct, PaLM-540B (Yao et al., 2023)", 0.71),
             ("SFT, Llama-2-7B (Song et al., 2024)", 0.672), ("BUTLER (Shridhar et al., 2021)", 0.37)]


def draw_game(theme):
    """Game success on valid_unseen: this repo's four set-ups, then published numbers in gray."""
    t = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    ours = [("InteractivePlanner (LoRA), picks from the list", load("interactive", "lora")["success"], t["series"][2]),
            ("InteractivePlanner (LoRA), writes its commands", load("interactive", "writer")["success"], t["series"][2]),
            ("Base model, prompted, reads the game", load("interactive", "prompted")["success"], t["series"][1]),
            ("First agents chained, without seeing the game", load("closed_loop", "lora")["success_mapped"],
             t["series"][0])]
    rows = ours + [(n, v, t["published"]) for n, v in PUBLISHED]
    fig, ax = plt.subplots(figsize=(10, 4.7), dpi=150)
    fig.patch.set_facecolor(t["bg"])
    ax.set_facecolor(t["bg"])
    ys = [0, 1, 2, 3, 4.6, 5.6, 6.6, 7.6]
    for y, (name, v, c) in zip(ys, rows):
        ax.barh(y, v, height=0.62, color=c, zorder=3)
        ax.text(v + 0.012, y, f"{100 * v:.1f}%", va="center", color=t["text"], fontsize=10.5)
        ax.text(-0.012, y, name, va="center", ha="right", color=t["text"] if c != t["published"] else t["muted"],
                fontsize=10.5)
    ax.text(-0.012, 3.95, "Published, different setups (see README)", ha="right",
            va="center", color=t["muted"], fontsize=9.5, style="italic")
    ax.set_ylim(8.2, -0.6)
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ticks = [0, 0.25, 0.5, 0.75, 1.0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(100 * x)}%" for x in ticks], color=t["muted"], fontsize=9)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", color=t["grid"], linewidth=0.8, zorder=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axvline(0, color=t["muted"], linewidth=0.8, zorder=4)
    fig.text(0.01, 0.985, "Tasks finished in ALFWorld valid_unseen (134 games in rooms not seen in training)",
             color=t["text"], fontsize=11.5, fontweight="bold", va="top")
    fig.subplots_adjust(left=0.42, right=0.93, top=0.88, bottom=0.08)
    path = os.path.join(OUT, f"game-{theme}.png")
    fig.savefig(path, facecolor=t["bg"])
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    for th in THEMES:
        draw(th)
        draw_game(th)
