"""Experiment 4 of Step 11: fusion against an unfused design that spends its memory on taller tiles.

    python -m experiments.equal_memory   # after experiments.blocks; writes results/equal_memory.csv

Each fused design (two banks) is compared with the unfused design of the tallest measured tile that
takes no more block RAM. An unfused-only accelerator needs no fusion buffer, as its depthwise rows can
go through the output buffer (FUSION_BANKS = 0), so its BRAM36 are counted without one; Step 12 synthesized
it at T = 1, 4 and 7. No design is simulated for this: bytes and cycles are the measured ones of
results/blocks.csv, for the depthwise->pointwise pair, and the tests check that an accelerator without a
fusion buffer has the same ones.
"""
import csv

from experiments.runs import BLOCKS, RESULTS, bram36, write_csv

if __name__ == "__main__":
    with (RESULTS / "blocks.csv").open() as f:
        measured = {(r["block"], r["mode"], int(r["tile"])): r for r in csv.DictReader(f)
                    if (r["scope"], r["banks"], r["batch"]) == ("pair", "2", "1")}
    tiles = sorted({tile for _, _, tile in measured})
    rows = []
    for tile in tiles:
        other = max(t for t in tiles if bram36(t, 0) <= bram36(tile, 2))
        for block in BLOCKS:
            fused, unfused = measured[block, "fused", tile], measured[block, "unfused", other]
            rows.append({"block": block, "fused_tile": tile, "fused_bram36": bram36(tile, 2),
                         "unfused_tile": other, "unfused_bram36": bram36(other, 0),
                         **{f"{mode}_{name}": int(r[name]) for name in ("total_bytes", "cycles")
                            for mode, r in (("fused", fused), ("unfused", unfused))}})
            r = rows[-1]
            print(f"{block:<6} fused T={tile} ({r['fused_bram36']}) against unfused T={other} ({r['unfused_bram36']}):"
                  f" bytes {r['fused_total_bytes'] / r['unfused_total_bytes'] - 1:+.1%},"
                  f" cycles {r['fused_cycles']:,} against {r['unfused_cycles']:,}"
                  f" ({r['fused_cycles'] / r['unfused_cycles'] - 1:+.1%})")
    write_csv("equal_memory.csv", rows)
