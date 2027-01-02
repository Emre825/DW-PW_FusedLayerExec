"""Step 13, model validation: the analytical model against the RTL, in bytes of traffic and of buffers.

    python -m experiments.validation     # from the repository root, in WSL

results/validation_traffic.csv: for every measured run of results/blocks.csv, the bytes that the DRAM
model counted in simulation and the analytical model's traffic of the same jobs, by stream;
`largest_difference` is that of the worst stream, in bytes. The RTL loads the weights and parameters
once per job, so this checks the model only where it reads them once.

results/validation_buffers.csv: for every configuration of results/synthesis.csv, the bytes of each
memory that the model asks for, the largest over the jobs of the three blocks with the weights on
chip, and the bytes that the RTL's parameters give it. The rows "block RAM" add up the memories that
the RTL keeps in block RAM and compare them, in BRAM36 of 4,096 bytes, with the synthesis result.
"""
import csv
import re
from dataclasses import asdict

import torchvision

from experiments.runs import BLOCKS, COUNTS, RESULTS, write_csv
from sw.analytical import BRAM36_BYTES, Network, Traffic
from sw.capture import fold_bn, layer_table, trace
from sw.fusion import find_block
from tb.sim import REPO

LUTRAM = ("skip tile", "parameters", "accumulators")  # the RTL's memories that are not in block RAM


def read(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


def parameters() -> dict[str, int]:
    """The default parameters of rtl/accelerator.sv."""
    source = (REPO / "rtl" / "accelerator.sv").read_text()
    return {name: int(value) for name, value in re.findall(r"^    parameter int (\w+) = (\d+)", source, re.M)}


def model_buffers(net: Network, tile: int, banks: int) -> dict[str, int]:
    """Bytes of each memory that the model asks for, to run the three blocks unfused and, with a
    fusion buffer, fused."""
    need = {}

    def ask(**sizes: int) -> None:
        for name, size in sizes.items():
            need[name] = max(need.get(name, 0), size)

    for channels in BLOCKS.values():
        i = find_block(net.layers, *channels)
        expand, dw, project = (net.buffers(j, j + 1, tile) for j in (i, i + 1, i + 2))
        pair = net.buffers(i + 1, i + 3, tile, max(banks, 1))
        ask(line=max(expand.inputs, dw.inputs), skip=pair.inputs - dw.inputs, fusion=pair.intermediates if banks else 0,
            output=max(expand.outputs, dw.outputs if banks == 0 else 0, project.outputs),
            pw_weights=max(expand.weights, project.weights), dw_weights=dw.weights,
            pw_params=max(expand.params, project.params), dw_params=dw.params,
            accumulators=max(expand.accumulators, project.accumulators))
    return {"line buffer": need["line"], "fusion buffer": need["fusion"], "output buffer": need["output"],
            "weights": need["pw_weights"] + need["dw_weights"], "skip tile": need["skip"],
            "parameters": need["pw_params"] + need["dw_params"], "accumulators": need["accumulators"]}


def rtl_buffers(p: dict[str, int], tile: int, banks: int) -> dict[str, int]:
    """Bytes of the same memories in the accelerator built with this tile height and bank count."""
    return {"line buffer": 8 * 3 * ((tile + 4) // 3) * p["ROW_WORDS"], "fusion buffer": 8 * banks * tile * p["ROW_WORDS"],
            "output buffer": 8 * tile * p["ROW_WORDS"], "weights": 8 * (p["WEIGHT_WORDS"] + p["DW_WEIGHT_WORDS"]),
            "skip tile": 8 * tile * p["SKIP_WORDS"], "parameters": 8 * 2 * 8 * p["PARAM_ROWS"],
            "accumulators": 4 * 8 * tile * p["PIXELS"]}


def error(model: float, rtl: float) -> float:
    return round(model / rtl - 1, 4) if rtl else 0.0


if __name__ == "__main__":
    net = Network(layer_table(fold_bn(trace(torchvision.models.mobilenet_v2(weights=None)))))

    rows = []
    for r in read("blocks.csv"):
        if r["source"] != "measured":
            continue
        i = find_block(net.layers, *BLOCKS[r["block"]])
        groups = [(i + 1, i + 3)] if r["mode"] == "fused" else [(i + 1, i + 2), (i + 2, i + 3)]
        if r["scope"] == "block":
            groups.append((i, i + 1))
        model = sum((net.traffic(*g) for g in groups), Traffic())
        streams = asdict(model)
        assert set(streams) == set(COUNTS) - {"cycles"}
        rows.append({**{name: r[name] for name in ("block", "scope", "mode", "tile", "banks")},
                     **{f"{side}_{name}": n for name in streams
                        for side, n in (("model", streams[name]), ("rtl", int(r[name])))},
                     "model_total": model.total, "rtl_total": int(r["total_bytes"]),
                     "error": error(model.total, int(r["total_bytes"])),
                     "largest_difference": max(abs(n - int(r[name])) for name, n in streams.items())})
    write_csv("validation_traffic.csv", rows)
    print(f"  largest difference of any stream in any run: {max(r['largest_difference'] for r in rows)} bytes")

    rows = []
    for r in read("synthesis.csv"):
        if r["stage"] != "synthesis":
            continue
        tile, banks, synthesized = int(r["tile"]), int(r["banks"]), float(r["bram36"])
        model, rtl = model_buffers(net, tile, banks), rtl_buffers(parameters(), tile, banks)
        for name in model:
            rows.append({"tile": tile, "banks": banks, "memory": name, "unit": "bytes", "model": model[name],
                         "rtl": rtl[name], "error": error(model[name], rtl[name])})
        blocks = sum(size for name, size in model.items() if name not in LUTRAM) / BRAM36_BYTES
        rows.append({"tile": tile, "banks": banks, "memory": "block RAM", "unit": "BRAM36", "model": round(blocks, 1),
                     "rtl": synthesized, "error": error(blocks, synthesized)})
        print(f"  T={tile}, {banks} banks: " + ", ".join(
            f"{x['memory']} {x['error']:+.1%}" for x in rows[-len(model) - 1:]))
    write_csv("validation_buffers.csv", rows)
