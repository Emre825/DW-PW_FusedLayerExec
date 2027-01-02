"""Step 13, whole networks: what fusion saves over all layers of MobileNetV2 and ResNet-18, by the
analytical model. Nothing is simulated here.

    python -m experiments.network        # from the repository root, in WSL

Four ways to group the layers (sw.analytical.Network.supported): "unfused"; "rtl", the
depthwise->pointwise pairs that the accelerator can fuse; "block", also whole inverted residual blocks;
and "any" run of layers. The model picks the groups of least traffic within a budget of block RAM. It
may stream the weights through one tall tile instead of keeping them on chip, which the RTL cannot do.

  results/network_traffic.csv  traffic of each network by grouping and budget. `weight_reads` is how often a
                               weight is read on average; above 1, the model re-fetches weights, which the
                               RTL never does, so those rows are predictions that no measurement backs.
  results/network_groups.csv   the groups chosen under four of the budgets
  results/network_pairs.csv    the 17 depthwise->pointwise pairs of MobileNetV2: traffic, cycles at T = 1, and
                               the memory for reading every weight once, with the weights on chip (one-row tiles,
                               the RTL's way) or streamed (one tile of the whole image)
  results/network_cycles.csv   cycles of MobileNetV2 without its stem, every pair unfused or fused, by the
                               controller's formula (tb.test_accelerator.schedule), with two banks. "all" layers
                               assumes buffers large enough for each; "fitting" counts those the RTL can run.
"""
import csv

import torchvision

from experiments.runs import BLOCKS, RESULTS, write_csv
from experiments.validation import parameters
from sw.analytical import BRAM36_BYTES, Network, Traffic, param_bytes, weight_bytes
from sw.capture import Layer, fold_bn, layer_table, trace
from sw.fusion import DW, FUSED, PW, Job, find_block
from tb.test_accelerator import schedule

NETWORKS = ("mobilenet_v2", "resnet18")
GROUPS = ("unfused", "rtl", "block", "any")
BUDGETS = range(12, 141, 4)         # BRAM36; 8 are too few for MobileNetV2's largest layer
SHOWN = (16, 32, 64, 140)           # the budgets of network_groups.csv
TILES = (1, 2, 4, 7)


def fits(l: Layer) -> bool:
    """Whether the accelerator can run the layer: the checks of rtl/controller.sv (`fits`)."""
    p = parameters()
    g_in, g_out = l.cin // 8, l.cout // 8
    weights = 9 * g_in <= p["DW_WEIGHT_WORDS"] if l.kind == "dw" else 8 * g_in * g_out <= p["WEIGHT_WORDS"]
    return (l.kind in ("dw", "pw") and l.win <= p["PIXELS"] and l.win * g_in <= p["ROW_WORDS"]
            and l.wout * g_out <= p["ROW_WORDS"] and weights and g_out <= p["PARAM_ROWS"]
            and (l.residual is None or l.wout * g_out <= p["SKIP_WORDS"]))


def cycles(net: Network, start: int, stop: int, tile: int) -> int:
    """Cycles of layers[start:stop] as one job; the formula needs only its sizes."""
    first, last = net.layers[start], net.layers[stop - 1]
    mode = FUSED if stop - start == 2 else DW if first.kind == "dw" else PW
    return schedule(Job(hin=first.hin, win=first.win, cin=first.cin, cout=last.cout, mode=mode, stride=first.stride,
                        residual=int(last.residual is not None), input=0, output=0, weights=0, params=0), 2, tile)


def traffic_rows(name: str, net: Network) -> tuple[list[dict], list[dict]]:
    """The rows of network_traffic.csv and of network_groups.csv of one network."""
    stored = sum(weight_bytes(l) + param_bytes(l) for l in net.layers)
    rows, chosen = [], []
    for budget in BUDGETS:
        for groups in GROUPS:
            plan = net.select(budget * BRAM36_BYTES, groups)
            t = sum((g.traffic for g in plan), Traffic())
            if groups == "unfused":
                unfused = t.total
            rows.append({"network": name, "groups": groups, "bram36": budget, "activation_bytes": t.activations,
                         "weight_bytes": t.weights + t.params, "total_bytes": t.total,
                         "saving": round(1 - t.total / unfused, 4),
                         "weight_reads": round((t.weights + t.params) / stored, 3),
                         "jobs": len(plan), "fused_groups": sum(g.stop - g.start > 1 for g in plan)})
            if budget in SHOWN:
                chosen += [{"network": name, "groups": groups, "bram36": budget, "start": g.start, "stop": g.stop,
                            "first": net.layers[g.start].name, "last": net.layers[g.stop - 1].name,
                            "tile": g.tile, "weights_on_chip": int(g.resident), "total_bytes": g.traffic.total,
                            "buffer_bram36": round(g.buffers.total / BRAM36_BYTES, 1)} for g in plan]
    return rows, chosen


def pair_rows(net: Network, pairs: list[int]) -> list[dict]:
    rows = []
    for i in pairs:
        dw, pw = net.layers[i], net.layers[i + 1]
        unfused, fused = net.traffic(i, i + 1) + net.traffic(i + 1, i + 2), net.traffic(i, i + 2)
        before, after = cycles(net, i, i + 1, 1) + cycles(net, i + 1, i + 2, 1), cycles(net, i, i + 2, 1)
        memory = {"on_chip_bram36": net.buffers(i, i + 2, 1), "streamed_bram36": net.buffers(i, i + 2, pw.hout,
                                                                                            resident=False)}
        rows.append({"layer": i, "name": dw.name, "hin": dw.hin, "stride": dw.stride, "expanded": dw.cin,
                     "cout": pw.cout, "fits_rtl": int(fits(dw) and fits(pw)),
                     "unfused_bytes": unfused.total, "fused_bytes": fused.total,
                     "saved_bytes": unfused.total - fused.total, "byte_saving": round(1 - fused.total / unfused.total, 4),
                     "unfused_cycles": before, "fused_cycles": after, "cycle_saving": round(1 - after / before, 4),
                     **{name: round(b.total / BRAM36_BYTES, 1) for name, b in memory.items()}})
    return rows


def cycle_rows(net: Network, pairs: list[int]) -> list[dict]:
    rows = []
    for tile in TILES:
        for scope in ("all", "fitting"):
            layers = [i for i in range(1, len(net.layers)) if scope == "all" or fits(net.layers[i])]
            fusible = [i for i in pairs if i in layers and i + 1 in layers]
            unfused = sum(cycles(net, i, i + 1, tile) for i in layers)
            fused = unfused - sum(cycles(net, i, i + 1, tile) + cycles(net, i + 1, i + 2, tile)
                                  - cycles(net, i, i + 2, tile) for i in fusible)
            rows.append({"tile": tile, "layers": scope, "layer_count": len(layers), "pairs": len(fusible),
                         "unfused_cycles": unfused, "fused_cycles": fused, "saving": round(1 - fused / unfused, 4)})
    return rows


def check_cycles(net: Network) -> None:
    """The formula must give the cycles measured in simulation, where there are any."""
    with (RESULTS / "blocks.csv").open() as f:
        for r in csv.DictReader(f):
            if (r["scope"], r["banks"], r["source"]) == ("pair", "2", "measured"):
                i, tile = find_block(net.layers, *BLOCKS[r["block"]]) + 1, int(r["tile"])
                jobs = [(i, i + 2)] if r["mode"] == "fused" else [(i, i + 1), (i + 1, i + 2)]
                assert sum(cycles(net, *job, tile) for job in jobs) == int(r["cycles"]), r


if __name__ == "__main__":
    nets = {name: Network(layer_table(fold_bn(trace(getattr(torchvision.models, name)(weights=None)))))
            for name in NETWORKS}
    traffic, chosen = [], []
    for name, net in nets.items():
        rows, groups = traffic_rows(name, net)
        traffic += rows
        chosen += groups
    write_csv("network_traffic.csv", traffic)
    write_csv("network_groups.csv", chosen)
    for name in NETWORKS:
        print(f"\n{name}: MB in total (saving; reads per weight), by grouping and budget")
        for budget in SHOWN:
            print(f"  {budget:>3} BRAM36  " + "  ".join(
                f"{r['groups']} {r['total_bytes'] / 1e6:5.2f} ({r['saving']:.1%}; {r['weight_reads']:.2f})"
                for r in traffic if (r["network"], r["bram36"]) == (name, budget)))

    net = nets["mobilenet_v2"]
    check_cycles(net)
    pairs = [i for i, l in enumerate(net.layers) if l.kind == "dw" and net.supported(i, i + 2, "rtl")]
    print()
    rows = pair_rows(net, pairs)
    write_csv("network_pairs.csv", rows)
    for r in rows:
        print(f"  {r['hin']:>3}x{r['hin']:<3} s{r['stride']} {r['expanded']:>3}->{r['cout']:<3} bytes -{r['byte_saving']:.1%},"
              f" cycles -{r['cycle_saving']:.1%}, BRAM36 {r['on_chip_bram36']} on chip, {r['streamed_bram36']} streamed"
              + ("" if r["fits_rtl"] else "  (too large for the RTL)"))
    print()
    rows = cycle_rows(net, pairs)
    write_csv("network_cycles.csv", rows)
    for r in rows:
        print(f"  T={r['tile']}, {r['layer_count']} layers, {r['pairs']} pairs: {r['unfused_cycles']:,} ->"
              f" {r['fused_cycles']:,} (-{r['saving']:.1%})")
