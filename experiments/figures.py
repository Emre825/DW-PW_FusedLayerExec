"""Figures of Step 13, from the CSV files of experiments.network.

    python -m experiments.figures        # writes results/figures/*.pdf (for the report) and *.png

  network_traffic  traffic of the whole network against the block RAM budget, by grouping
  network_groups   the groups chosen along each network, for four budgets
  network_pairs    MobileNetV2's 17 depthwise->pointwise pairs: what fusion saves, and the memory it needs
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

from experiments.runs import RESULTS  # noqa: E402

INK, MUTED, GRID, BASE = "#191919", "#666666", "#e4e4e4", "#b9b9b9"
COLORS = {"unfused": MUTED, "rtl": "#257de0", "block": "#f47230", "any": "#00b894"}
LABELS = {"unfused": "Unfused", "rtl": "Pairs fused", "block": "Whole blocks fused", "any": "Any run of layers fused"}
TITLES = {"mobilenet_v2": "MobileNetV2", "resnet18": "ResNet-18"}
DEVICE = 140  # BRAM36 of the XC7Z020

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": INK,
                     "axes.edgecolor": BASE, "axes.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
                     "axes.titlelocation": "left", "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "pdf.fonttype": 42, "legend.frameon": False})


def read(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


def save(fig, name: str) -> None:
    folder = RESULTS / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None})  # the same file for the same data
    fig.savefig(folder / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"results/figures/{name}.pdf and .png written")


def network_traffic() -> None:
    rows = read("network_traffic.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), layout="constrained")
    for ax, (network, title) in zip(axes, TITLES.items()):
        own = [r for r in rows if r["network"] == network]
        for groups, color in COLORS.items():
            if network == "resnet18" and groups in ("rtl", "block"):
                continue  # no depthwise layers: the same as unfused
            line = [r for r in own if r["groups"] == groups]
            x, y = [int(r["bram36"]) for r in line], [int(r["total_bytes"]) / 1e6 for r in line]
            ax.plot(x, y, color=color, linewidth=2, solid_capstyle="round")
            label = LABELS[groups] + (" (pairs and blocks: the same)" if network == "resnet18" and groups == "unfused" else "")
            ax.annotate(f"{label}, {y[-1]:.1f}", (x[-1], y[-1]), (0, -5 if groups == "any" else 5), textcoords="offset points",
                        ha="right", va="top" if groups == "any" else "bottom", fontsize=8)
        ax.set(title=title, xlabel="On-chip memory budget (BRAM36)", xlim=(8, 142), ylim=0,
               xticks=(16, 32, 64, 96, DEVICE))
        ax.yaxis.set_major_locator(MultipleLocator(5 if network == "mobilenet_v2" else 10))
        ax.grid(axis="y")
        ax.tick_params(length=0)
    axes[0].set_ylabel("Off-chip traffic per image (MB)")
    save(fig, "network_traffic")


def network_groups() -> None:
    rows = read("network_groups.csv")
    shown = [("mobilenet_v2", g) for g in ("rtl", "block", "any")] + [("resnet18", "any")]
    budgets = sorted({int(r["bram36"]) for r in rows})
    layers = {n: max(int(r["stop"]) for r in rows if r["network"] == n) for n in TITLES}
    fig, axes = plt.subplots(len(shown), 1, figsize=(7.4, 5.6), layout="constrained")
    for ax, (network, groups) in zip(axes, shown):
        for y, budget in enumerate(budgets):
            for r in rows:
                if (r["network"], r["groups"], int(r["bram36"])) == (network, groups, budget):
                    start, count = int(r["start"]), int(r["stop"]) - int(r["start"])
                    ax.barh(y, count - 0.2, left=start + 0.1, height=0.62, color=COLORS[groups] if count > 1 else "#d6d6d6")
        ax.set(title=f"{TITLES[network]}: {LABELS[groups].lower()}", yticks=range(len(budgets)), yticklabels=budgets,
               xlim=(0, layers[network]), ylim=(len(budgets) - 0.5, -0.5))
        ax.tick_params(length=0)
        ax.spines[["left", "bottom"]].set_visible(False)
        ticks = range(0, layers[network], 5)
        ax.set_xticks([t + 0.5 for t in ticks], [t + 1 for t in ticks])
    axes[-1].set_xlabel("Layer, in execution order. Coloured: layers fused in one group. Gray: a layer on its own.")
    fig.supylabel("On-chip memory budget (BRAM36)", fontsize=9)
    save(fig, "network_groups")


def network_pairs() -> None:
    rows = read("network_pairs.csv")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.4, 5.0), sharex=True, layout="constrained")
    x = range(len(rows))
    for offset, key, color, label in ((-0.2, "byte_saving", COLORS["rtl"], "Off-chip traffic"),
                                      (0.2, "cycle_saving", COLORS["block"], "Cycles (T = 1, two banks)")):
        top.bar([i + offset for i in x], [100 * float(r[key]) for r in rows], 0.36, color=color, label=label)
    top.set(title="Saved by fusing the pair (%)", ylim=(0, 72))
    top.legend(loc="upper right", ncols=2, fontsize=8)
    for key, color, marker, label in (("on_chip_bram36", COLORS["rtl"], "o", "Weights on chip, one-row tiles (the RTL's way)"),
                                      ("streamed_bram36", COLORS["any"], "D", "Weights streamed, one tile of the whole image")):
        bottom.plot(x, [float(r[key]) for r in rows], marker, color=color, markersize=8, markeredgecolor="white", label=label)
    bottom.axhline(DEVICE, color=MUTED, linewidth=1)
    bottom.annotate("XC7Z020: 140", (len(rows) - 0.5, DEVICE), (0, 3), textcoords="offset points", ha="right", fontsize=8)
    bottom.set_yscale("log")
    bottom.set(title="Memory to fuse the pair and read each weight once (BRAM36, log scale)", ylim=(4, 1500),
               yticks=(5, 10, 20, 50, 100, 200, 500), xlim=(-0.6, len(rows) - 0.4))
    bottom.yaxis.set_major_formatter("{x:g}")
    bottom.minorticks_off()
    bottom.legend(loc="upper right", fontsize=8)
    bottom.set_xticks(x, [f"{r['hin']}²{'*' if r['stride'] == '2' else ''}\n{r['expanded']}\n{r['cout']}" for r in rows])
    bottom.set_xlabel("Pair: input size (* stride 2), expanded channels, output channels.\n"
                      "The two pairs at 112² are too large for the RTL's buffers.")
    for ax in (top, bottom):
        ax.grid(axis="y")
        ax.tick_params(length=0)
    save(fig, "network_pairs")


if __name__ == "__main__":
    network_traffic()
    network_groups()
    network_pairs()
