"""Simulations shared by the experiments: the three MobileNetV2 blocks of build/, run unfused or
fused on the accelerator built with a given tile height and bank count.

Every run is checked like the tests of tb/test_accelerator.py: the outputs against the reference
model's, the DRAM's byte counts against the analytical model's traffic and, if the DRAM never
stalls, the cycles against the controller's formula. A run that fails stops the experiment before
it writes its CSV file.
"""
import csv
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torchvision

import tb.sim
from sw.analytical import Network, Traffic
from sw.capture import fold_bn, layer_table, trace
from sw.fusion import BLOCKS, DW, PW
from tb.test_accelerator import FILES, LATENCY, POISON, check_counts, check_output, read_hex, run, schedule, unpack

BUILD = tb.sim.REPO / "build"
RESULTS = tb.sim.REPO / "results"
MODES = ("unfused", "fused")
COUNTS = ("inputs", "residuals", "outputs", "weights", "params", "cycles")


def jobs_of(block: str, mode: str) -> list[list[int]]:
    """The descriptors of a block's job list, five words each: the expand layer's job first, then
    the pair's, two jobs unfused and one fused."""
    path = BUILD / block / f"jobs_{mode}.hex"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run python -m sw.fusion")
    words = [int(line, 16) for line in path.read_text().split()]
    return [words[i:i + 5] for i in range(0, len(words), 5)]


def simulate(block: str, mode: str, tile: int, banks: int, stall: int, traffic: list[Traffic]) -> list[dict[str, int]]:
    """Run a block's jobs one at a time, check them, and return the counts of each."""
    folder, jobs = BUILD / block, jobs_of(block, mode)
    with tempfile.TemporaryDirectory() as tmp:
        counts, memory = run(Path(tmp), [folder / f"{f}.hex" for f in ("weights", "params", "input")], jobs,
                             stall=stall, banks=banks, tile=tile)
    for name in FILES[1:]:
        address, want = read_hex(folder / f"{name}.hex")
        if mode == "fused" and name == "depthwise":
            assert (memory[address:address + len(want)] == POISON).all(), "the depthwise output reached the DRAM"
        else:
            check_output(memory, address, want, f"{block} {mode} {name}")
    check_counts(counts, traffic, None if stall else [schedule(unpack(job), banks, tile) for job in jobs])
    return counts


def _simulate_all(experiment: str, build: tuple[int, int, int], runs: list[tuple], traffic: dict) -> dict:
    tile, banks, stall = build
    tb.sim.BUILD = Path.home() / ".cache" / "dwpw" / "experiments" / experiment / f"stall{stall}"  # one process per folder
    return {(block, mode, tile, banks, stall): simulate(block, mode, tile, banks, stall, traffic[block, mode])
            for block, mode, *_ in runs}


def simulate_all(experiment: str, runs: list[tuple[str, str, int, int, int]]) -> dict[tuple, list[dict[str, int]]]:
    """The counts of every job of the runs, (block, mode, tile, banks, stall) each. The runs of one
    build of the accelerator follow each other; different builds run in parallel. Each experiment
    builds in folders of its own, so that two experiments can run at the same time."""
    net = Network(layer_table(fold_bn(trace(torchvision.models.mobilenet_v2(weights=None)))))
    traffic = {}  # of each job, by the analytical model
    pairs = [(l.cin, l.cout) for l in net.layers]
    for block, (cin, mid, cout) in BLOCKS.items():
        i = next(i for i in range(len(pairs)) if pairs[i:i + 3] == [(cin, mid), (mid, mid), (mid, cout)])
        traffic[block, "unfused"] = [net.traffic(j, j + 1) for j in range(i, i + 3)]
        traffic[block, "fused"] = [net.traffic(i, i + 1), net.traffic(i + 1, i + 3)]
    builds = {}
    for r in runs:
        builds.setdefault(r[2:], []).append(r)
    with ProcessPoolExecutor(max_workers=8) as pool:
        parts = [pool.submit(_simulate_all, experiment, build, group, traffic) for build, group in builds.items()]
        return {key: counts for part in parts for key, counts in part.result().items()}


def total(counts: list[dict[str, int]]) -> dict[str, int]:
    return {name: sum(c[name] for c in counts) for name in COUNTS}


def activations(row: dict) -> int:
    return row["inputs"] + row["residuals"] + row["outputs"]


def macs(block: str) -> dict[str, int]:
    """MACs of the block's expand, depthwise and project layers."""
    expand, dw, project = (unpack(job) for job in jobs_of(block, "unfused"))
    assert (expand.mode, dw.mode, project.mode) == (PW, DW, PW) and dw.stride == 1
    pixels = dw.hin * dw.win
    return {"expand": pixels * expand.cin * expand.cout, "dw": pixels * dw.cin * 9,
            "project": pixels * project.cin * project.cout}


def load_cycles(block: str) -> int:
    """Cycles in which the pair's jobs load weights and parameters, the same fused and unfused: four
    transfers, each of its words and the DRAM's latency."""
    dw, project = (unpack(job) for job in jobs_of(block, "unfused")[1:])
    return 9 * dw.cin // 8 + dw.cin + project.cin * project.cout // 8 + project.cout + 4 * LATENCY


def bram36(tile: int, banks: int) -> float:
    """Block RAM of the accelerator, counted from the depths of its memories, split as rtl/ram.sv
    splits them; `banks` = 0 leaves the fusion buffer out. The count equals the synthesis of T = 1, 4
    and 7 with two banks: 90, 112.5 and 136.5 (ROADMAP.md, Step 12)."""
    def memory(words: int) -> float:  # 64 bits wide
        blocks = 0.0
        for size, cost in ((8192, 15), (4096, 7.5), (2048, 4), (1024, 2)):
            blocks += words // size * cost
            words %= size
        assert words == 0
        return blocks

    row = 1024  # ROW_WORDS
    weights = 75 + 3  # pointwise and depthwise
    slots = 3 * memory((tile + 4) // 3 * row)
    return weights + slots + (banks + 1) * memory(tile * row)  # the output buffer is as deep as a bank


def write_csv(name: str, rows: list[dict]) -> None:
    path = RESULTS / name
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows written to {path.relative_to(tb.sim.REPO)}")
