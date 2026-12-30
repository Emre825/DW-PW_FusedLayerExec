"""Experiment 5 of Step 11: fused against unfused with a slower DRAM.

    python -m experiments.bandwidth      # from the repository root, in WSL; writes results/bandwidth.csv

Each port of the DRAM model refuses requests at random, in 0, 30, 50 and 75% of the cycles (+stall of
tb/dram.sv, in 256ths), at T = 1 with two banks. The rows are of the depthwise->pointwise pair. A port
that never refuses moves 8 bytes per cycle, which is 800 MB/s at 100 MHz.
"""
from experiments.runs import BLOCKS, MODES, simulate_all, total, write_csv

STALLS = (0, 77, 128, 192)

if __name__ == "__main__":
    runs = [(block, mode, 1, 2, stall) for block in BLOCKS for stall in STALLS for mode in MODES]
    results = simulate_all("bandwidth", runs)
    rows = []
    for block in BLOCKS:
        for stall in STALLS:
            u, f = (total(results[block, mode, 1, 2, stall][1:])["cycles"] for mode in MODES)
            rows.append({"block": block, "refused": round(stall / 256, 3), "mb_per_s": 800 * (256 - stall) / 256,
                         "unfused_cycles": u, "fused_cycles": f, "saving": round(1 - f / u, 4)})
            print(f"{block:<6} {stall / 256:>4.0%} refused: {u:>9,} -> {f:>9,} cycles ({f / u - 1:+.1%})")
    write_csv("bandwidth.csv", rows)
