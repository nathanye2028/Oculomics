#!/usr/bin/env python3
"""The camera atlas in one figure: sensitivity at the shipped cutoff (left) and specificity at the
shipped cutoff against a perfectly placed one (right), per camera; dots are means over the 25 runs,
lines their range. Reads camera_atlas.py's atlas_runs.csv.

    python3 overnight/figures/make_atlas_figure.py overnight/results/exp_atlas/atlas/atlas_runs.csv \
        overnight/figures/atlas_operating_point.png
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SHIPPED, ORACLE = "#257de0", "#f47230"          # categorical slots 1 and 2 (validated, light mode)
ROWS = [("mbrset_phone", "Phone, mBRSET\n(trained camera)"),
        ("brset_canon", "Canon, BRSET\n(trained camera)"),
        ("brset_nikon", "Nikon, BRSET\n(never trained on)"),
        ("aptos", "APTOS, India\n(never trained on)"),
        ("ddr", "DDR, China\n(never trained on)")]


def main(src: str, out: str) -> None:
    r = pd.read_csv(src)
    r["key"] = r["dataset"].str.split(" ").str[0]
    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT, "axes.edgecolor": GRID})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, facecolor=SURFACE)
    ys = list(range(len(ROWS)))[::-1]

    def series(ax, col, color, marker, dy, label):
        for (key, _), y in zip(ROWS, ys):
            v = r.loc[r["key"] == key, col]
            ax.plot([v.min(), v.max()], [y + dy, y + dy], color=color, lw=2, solid_capstyle="round", zorder=2)
            ax.scatter([v.mean()], [y + dy], s=64, color=color, marker=marker, edgecolor=SURFACE,
                       linewidth=2, zorder=3, label=label if y == ys[0] else None)

    a, b = axes
    series(a, "sens_0.85", SHIPPED, "o", 0, "shipped cutoff")
    a.axvline(0.85, color=TEXT2, lw=1, ls=(0, (3, 3)), zorder=1)
    a.text(0.852, ys[0] + 0.45, "target 0.85", color=TEXT2, fontsize=8, va="bottom")
    a.set_title("Sensitivity at the shipped cutoff", loc="left", fontsize=10, color=TEXT)

    series(b, "spec_0.85", SHIPPED, "o", 0.13, "shipped cutoff")
    series(b, "oracle_spec_0.85", ORACLE, "D", -0.13, "oracle: cutoff placed on the camera's own\nlabels at sensitivity 0.85")
    b.axvline(0.825, color=TEXT2, lw=1, ls=(0, (3, 3)), zorder=1)
    b.text(0.827, ys[0] + 0.45, "target 0.825", color=TEXT2, fontsize=8, va="bottom")
    b.set_title("Specificity", loc="left", fontsize=10, color=TEXT)
    b.legend(loc="upper left", bbox_to_anchor=(0.0, 0.745), frameon=False, fontsize=8, labelcolor=TEXT)
    # direct labels on the DDR row, where the two series separate most
    ddr_y = ys[[k for k, _ in ROWS].index("ddr")]
    b.annotate("shipped", (r.loc[r.key == "ddr", "spec_0.85"].mean(), ddr_y + 0.13), xytext=(6, 6),
               textcoords="offset points", fontsize=8, color=TEXT)
    b.annotate("oracle", (r.loc[r.key == "ddr", "oracle_spec_0.85"].mean(), ddr_y - 0.13), xytext=(6, -10),
               textcoords="offset points", fontsize=8, color=TEXT)

    for ax in axes:
        ax.set_xlim(0.6, 1.005)
        ax.set_ylim(-0.6, len(ROWS) - 0.2)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    a.set_yticks(ys)
    a.set_yticklabels([lab for _, lab in ROWS])
    fig.text(0.01, 0.01, "Dots: mean of the 25 frozen cross-validation runs; lines: range over runs. Phone row: each run "
             "on its own fold (257 patients). DDR and APTOS scored per photo.", fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=200, facecolor=SURFACE)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
