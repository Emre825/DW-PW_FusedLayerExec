"""Figures of the final report on the three blocks, from the CSV files of Steps 11 and 12.

    python -m experiments.report_figures   # from the repository root, in WSL; writes results/figures/

  block_breakdown  where the bytes and the cycles of each depthwise->pointwise pair go, T = 1, two banks
  block_memory     cycles of the pair against the accelerator's block RAM: tile heights and bank counts
  block_bandwidth  cycles saved by fusing the pair with a slower DRAM

The bytes, the cycles and the block RAM are the measured ones. The parts of the cycles come from the terms of
the controller's formula (rtl/controller.sv), and must add up to the measured cycles.
"""
import matplotlib.pyplot as plt

from experiments.figures import COLORS, INK, MUTED, read, save
from experiments.runs import BLOCKS, LATENCY, MODES, bram36, jobs_of, load_cycles, unpack

PARTS = {"weights": ("Weights and parameters", "#8f8f8f"), "rows": ("Other rows in and out", "#d0d0d0"),
         "array": ("Systolic array computing", COLORS["rtl"]), "dw": ("Depthwise engine computing alone", COLORS["any"]),
         "intermediate": ("Intermediate to DRAM and back", COLORS["block"])}


def measured() -> dict[tuple, dict[str, str]]:
    return {(r["block"], r["mode"], int(r["tile"]), int(r["banks"])): r for r in read("blocks.csv")
            if (r["scope"], r["source"]) == ("pair", "measured")}


def byte_parts(block: str, mode: str, row: dict[str, str]) -> dict[str, int]:
    dw = unpack(jobs_of(block, "unfused")[1])
    intermediate = 2 * dw.hin * dw.win * dw.cin if mode == "unfused" else 0
    return {"weights": int(row["weight_bytes"]), "rows": int(row["activation_bytes"]) - intermediate,
            "intermediate": intermediate}


def cycle_parts(block: str, mode: str) -> dict[str, int]:
    """The pair's cycles at T = 1 with two banks. Every row is a tile, the stride is 1, and the array is the
    slower engine, so a fused job hides the depthwise engine's time except in its first step."""
    _, dw, project = (unpack(job) for job in jobs_of(block, "unfused"))
    h, w, g, g_out = dw.hin, dw.win, dw.cin // 8, project.cout // 8
    row_in, row_out = w * g, w * g_out  # words of an input or intermediate row, and of an output row
    depthwise = g * (9 + w + 1) + 9
    return {"weights": load_cycles(block),
            # a depthwise job loads the first two input rows in one transfer, so h - 1 transfers
            "rows": h * row_in + (h - 1) * LATENCY + project.residual * h * (row_out + LATENCY) + h * (row_out + 2),
            "array": h * (g_out * g * (w + 8) + 21),
            "dw": depthwise * (h if mode == "unfused" else 1),
            "intermediate": h * (row_in + 2) + h * (row_in + LATENCY) if mode == "unfused" else 0}


def block_breakdown() -> None:
    rows = measured()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True, layout="constrained")
    labels, places = [], []
    for b, block in enumerate(BLOCKS):
        for m, mode in enumerate(MODES):
            y, row = 2.5 * b + m, rows[block, mode, 1, 2]
            labels.append(f"{block.capitalize()}, {mode}")
            places.append(y)
            bytes_, cycles = byte_parts(block, mode, row), cycle_parts(block, mode)
            assert sum(bytes_.values()) == int(row["total_bytes"]) and sum(cycles.values()) == int(row["cycles"])
            print(f"  {block:<6} {mode:<7} cycles {cycles}")
            for ax, parts in zip(axes, (bytes_, cycles)):
                left = 0
                for name, (_, color) in PARTS.items():
                    n = parts.get(name, 0) / 1000
                    ax.barh(y, n, left=left, height=0.8, color=color, edgecolor="white", linewidth=0.8 if n else 0)
                    left += n
                ax.annotate(f"{left:,.0f}", (left, y), (3, 0), textcoords="offset points", va="center", fontsize=8)
    for ax, title, end in zip(axes, ("Off-chip traffic (KB)", "Cycles (thousands)"), (1700, 660)):
        ax.set(title=title, xlim=(0, end))
        ax.grid(axis="x")
        ax.tick_params(length=0)
        ax.spines["bottom"].set_visible(False)
    axes[0].set_yticks(places, labels, color=INK)
    axes[0].invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, color in PARTS.values()]
    fig.legend(handles, [label for label, _ in PARTS.values()], loc="outside lower center", ncols=3, fontsize=8)
    save(fig, "block_breakdown")


def block_memory() -> None:
    rows = measured()
    tiles = sorted({key[2] for key in rows})
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), layout="constrained")
    lines = (("unfused", 2, 0, MUTED, "s", "Unfused, no fusion buffer"), ("fused", 1, 1, COLORS["any"], "D", "Fused, one bank"),
             ("fused", 2, 2, COLORS["rtl"], "o", "Fused, two banks"))
    for ax, block in zip(axes, BLOCKS):
        for mode, run, banks, color, marker, label in lines:  # an unfused run needs no fusion buffer
            x = [bram36(t, banks) for t in tiles]
            y = [int(rows[block, mode, t, run]["cycles"]) / 1000 for t in tiles]
            ax.plot(x, y, color=color, marker=marker, linewidth=2, markersize=6, markeredgecolor="white", label=label)
            if banks == 2:
                for t, a, b in zip(tiles, x, y):
                    above = block == "late"  # where this line is the highest
                    ax.annotate(f"T={t}" if t == 1 else f"{t}", (a, b), (4, 4) if above else (0, -6),
                                textcoords="offset points", ha="left" if above else "center",
                                va="bottom" if above else "top", fontsize=8)
        ax.set(title=f"{block.capitalize()} pair", xlim=(80, 142), xticks=(80, 100, 120, 140),
               ylim=(0, 1.08 * max(int(rows[block, "unfused", t, 2]["cycles"]) for t in tiles) / 1000))
        ax.grid(axis="y")
        ax.tick_params(length=0)
    axes[0].set_ylabel("Cycles (thousands)")
    axes[1].set_xlabel("Block RAM of the accelerator (BRAM36)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=8)
    save(fig, "block_memory")


def block_bandwidth() -> None:
    rows, runs = read("bandwidth.csv"), measured()
    fig, ax = plt.subplots(figsize=(4.6, 2.7), layout="constrained")
    for block in BLOCKS:
        line = [r for r in rows if r["block"] == block]
        x, y = [float(r["mb_per_s"]) for r in line], [100 * float(r["saving"]) for r in line]
        u, f = (int(runs[block, mode, 1, 2]["total_bytes"]) for mode in MODES)
        limit = 100 * (1 - f / u)
        ax.plot([0, x[-1]], [limit, y[-1]], color=COLORS["rtl"], linewidth=1, linestyle=(0, (4, 3)))
        ax.plot(x, y, color=COLORS["rtl"], marker="o", linewidth=2, markersize=6, markeredgecolor="white")
        ax.plot(0, limit, "o", color="white", markeredgecolor=COLORS["rtl"], markersize=6, clip_on=False, zorder=3)
        ax.annotate(block.capitalize(), (x[0], y[0]), (7, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set(xlabel="DRAM bandwidth at 100 MHz (MB/s)", ylabel="Cycles saved by fusion (%)", xlim=(0, 920), ylim=(0, 65),
           xticks=(0, 200, 400, 600, 800))
    ax.grid(axis="y")
    ax.tick_params(length=0)
    save(fig, "block_bandwidth")


if __name__ == "__main__":
    block_breakdown()
    block_memory()
    block_bandwidth()
