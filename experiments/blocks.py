"""Experiments 1 to 3 of Step 11: fused against unfused, tile height, and one against two banks.

    python -m experiments.blocks      # from the repository root, in WSL; writes results/blocks.csv

The early, middle and late block run unfused and fused for each tile height, the fused ones with one
bank and with two. The banks do not change an unfused run, so it runs with two only.

Each run gives two rows, by `scope`: the depthwise->pointwise pair, and the whole block, which adds
the expand layer (the same job in both modes). Bytes and cycles are measured. A PE's utilization is
the MACs over the MACs its engine could do in all cycles of the row: 64 per cycle in the array, 72 in
the depthwise engine. BRAM36 is the whole accelerator's (`runs.bram36`).

Rows with source "calculated" are the pairs of experiment 1 for a batch of 8 images whose weights and
parameters are loaded once. They follow from the measured row: 8 times the activations, and 8 times
the cycles less 7 loads. The RTL reloads the weights for every job, so it cannot run this yet.
"""
from experiments.runs import BLOCKS, COUNTS, MODES, activations, bram36, load_cycles, macs, simulate_all, total, write_csv

TILES = (1, 2, 4, 7)
BATCH = 8


def row(block: str, scope: str, mode: str, tile: int, banks: int, counts: dict[str, int], batch: int = 1) -> dict:
    work = macs(block)
    array = work["project"] + (work["expand"] if scope == "block" else 0)
    return {"block": block, "scope": scope, "mode": mode, "tile": tile, "banks": banks, "batch": batch,
            "source": "measured" if batch == 1 else "calculated",
            **{name: counts[name] for name in COUNTS[:-1]},
            "activation_bytes": activations(counts), "weight_bytes": counts["weights"] + counts["params"],
            "total_bytes": sum(counts[name] for name in COUNTS[:-1]), "cycles": counts["cycles"],
            "array_utilization": round(batch * array / (64 * counts["cycles"]), 4),
            "dw_utilization": round(batch * work["dw"] / (72 * counts["cycles"]), 4),
            "bram36": bram36(tile, banks)}


def batched(block: str, counts: dict[str, int]) -> dict[str, int]:
    """The pair's counts for BATCH images that share one load of the weights and parameters."""
    out = {name: BATCH * n for name, n in counts.items()}
    out |= {name: counts[name] for name in ("weights", "params")}
    out["cycles"] -= (BATCH - 1) * load_cycles(block)
    return out


def change(new: dict, old: dict, name: str) -> str:
    return f"{new[name] / old[name] - 1:+.1%}"


if __name__ == "__main__":
    runs = [(block, mode, tile, banks, 0) for block in BLOCKS for tile in TILES for banks in (2, 1) for mode in MODES
            if mode == "fused" or banks == 2]
    results = simulate_all("blocks", runs)
    rows = []
    for block, mode, tile, banks, stall in runs:
        jobs = results[block, mode, tile, banks, stall]
        rows += [row(block, "pair", mode, tile, banks, total(jobs[1:])),
                 row(block, "block", mode, tile, banks, total(jobs))]
        if (tile, banks) == (1, 2):
            rows.append(row(block, "pair", mode, tile, banks, batched(block, total(jobs[1:])), BATCH))
    write_csv("blocks.csv", rows)

    at = {(r["block"], r["scope"], r["mode"], r["tile"], r["banks"], r["batch"]): r for r in rows}
    print("\n1. Fused against unfused, T = 1, two banks")
    for block in BLOCKS:
        for scope, batch in (("pair", 1), ("block", 1), ("pair", BATCH)):
            u, f = (at[block, scope, mode, 1, 2, batch] for mode in MODES)
            print(f"  {block:<6} {scope:<5} batch {batch}: bytes {u['total_bytes']:>10,} -> {f['total_bytes']:>9,}"
                  f" ({change(f, u, 'total_bytes')}), cycles {u['cycles']:>9,} -> {f['cycles']:>9,}"
                  f" ({change(f, u, 'cycles')}), array {u['array_utilization']:.0%} -> {f['array_utilization']:.0%}")
    print("\n2. Tile height: cycles of the pair, against T = 1")
    for block in BLOCKS:
        for mode in MODES:
            line = [at[block, "pair", mode, t, 2, 1] for t in TILES]
            print(f"  {block:<6} {mode:<7} " + "  ".join(
                f"T={r['tile']}: {r['cycles']:>7,} ({change(r, line[0], 'cycles')})" for r in line))
    print("  BRAM36 " + ", ".join(f"T={t}: {bram36(t, 2)}" for t in TILES))
    print("\n3. Two banks against one: cycles of the fused pair")
    for block in BLOCKS:
        print(f"  {block:<6} " + "  ".join(
            f"T={t}: {change(at[block, 'pair', 'fused', t, 2, 1], at[block, 'pair', 'fused', t, 1, 1], 'cycles')}"
            for t in TILES))
    print("  BRAM36 " + ", ".join(f"T={t}: +{bram36(t, 2) - bram36(t, 1)}" for t in TILES))
