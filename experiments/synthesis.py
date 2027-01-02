"""Resources and timing of Step 12's configurations, from the Vivado reports in syn/step12.

    python -m experiments.synthesis      # from the repository root; writes results/synthesis.csv

A folder is named <banks>_T<tile height>_<what was run>. Each gives a row of post-synthesis estimates
and, if the design was placed and routed, a row of post-route results. Slacks are in ns, at a clock
period of 10 ns; the maximum clock follows from the setup slack.
"""
import csv
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BANKS = {"no_fusion_buffer": 0, "one_bank": 1, "two_banks": 2}
RESOURCES = {"luts": "Slice LUTs", "lutram": "LUT as Distributed RAM", "flip_flops": "Slice Registers",
             "bram36": "Block RAM Tile", "dsp": "DSPs"}


def row(folder: Path, prefix: str) -> dict:
    banks, tile = re.match(r"(\w+)_T(\d+)_synth", folder.name).groups()
    utilization = (folder / f"{prefix}utilization.rpt").read_text()
    used = {name: float(re.search(rf"^\|\s*{label}\*?\s*\|\s*([\d.]+)", utilization, re.M)[1])
            for name, label in RESOURCES.items()}
    timing = (folder / f"{prefix}timing.rpt").read_text()
    wns, _, _, _, whs = re.search(r"WNS\(ns\).*\n[\s-]*\n\s*(.*)", timing)[1].split()[:5]
    return {"tile": int(tile), "banks": BANKS[banks], "stage": "routed" if prefix else "synthesis",
            **{name: n if name == "bram36" else int(n) for name, n in used.items()},
            "setup_slack_ns": float(wns), "hold_slack_ns": float(whs), "max_mhz": round(1000 / (10 - float(wns)), 1)}


if __name__ == "__main__":
    folders = [f for f in (REPO / "syn" / "step12").iterdir() if f.is_dir()]
    rows = [row(f, prefix) for f in folders for prefix in ("", "routed_") if (f / f"{prefix}timing.rpt").exists()]
    rows.sort(key=lambda r: (r["stage"] == "routed", r["banks"], r["tile"]))
    with (REPO / "results" / "synthesis.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print("  ".join(f"{name} {value}" for name, value in r.items()))
