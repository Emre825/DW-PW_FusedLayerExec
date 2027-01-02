"""End-to-end tests of the accelerator (rtl/accelerator.sv): pointwise, depthwise and fused jobs,
from DRAM to DRAM.

The testbench (tb/accelerator_tb.sv) connects the accelerator to a DRAM model (tb/dram.sv) that
counts the bytes read and written. A test loads the DRAM with images in the formats of
sw/fusion.py, sends the job descriptors, waits for each job to finish and then compares
  - every output word in DRAM with the reference model's output;
  - the bytes the DRAM counted for each job with the analytical model's traffic of that layer;
  - if the DRAM never stalls, the cycles of each job with the controller's schedule.
The DRAM holds only what the jobs read; every other word, the outputs' places included, holds a
poison value until it is written. After a fused job, the place of the depthwise output, which the
unfused jobs write, must still hold it.

The MobileNetV2 blocks come from the untrained test model (conftest.py) and from the pretrained
model, whose images `python -m sw.fusion` writes to build/. The three blocks of the fusion pass
have stride-1 depthwise layers; two other blocks of the test model give stride-2 ones.

The accelerator is built for each tile height of TILES. The images and the jobs do not depend on it,
and neither do the outputs and the traffic; only the cycles do. Without a fusion buffer (0 banks), it runs
the unfused jobs, in the same cycles.
"""
import json
import os
from dataclasses import asdict, fields
from math import ceil
from pathlib import Path

import cocotb
import numpy as np
import pytest
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, RisingEdge, with_timeout

from sw.analytical import BRAM36_BYTES, Traffic
from sw.fusion import (BLOCKS, DW, FUSED, PW, WIDTHS, Job, activation_words, build, find_block, pack, param_words,
                       weight_words, write, write_hex)
from sw.reference import QLayer, run_layer
from tb.sim import REPO, simulate

LATENCY = 32  # DRAM read latency, the default of tb/accelerator_tb.sv
STALL = 77    # in the tests with stalls, each DRAM port refuses requests with probability 77/256 (30%)
SOURCES = ["delay.sv", "pe.sv", "accumulators.sv", "systolic_array.sv", "postprocess.sv", "ram.sv",
           "param_buffer.sv", "depthwise.sv", "fusion_buffer.sv", "dram_writer.sv", "controller.sv",
           "accelerator.sv"]
TB_SOURCES = ["dram.sv", "accelerator_tb.sv"]
STREAMS = ("weights", "params", "inputs", "residuals")  # the DRAM's read counters, as Traffic fields
FILES = ("input", "expand", "depthwise", "project")     # a block's tensors: layer i reads FILES[i], writes FILES[i + 1]
# Blocks of the test model with a stride-2 depthwise layer that fits the buffers, by input and output size
STRIDE_2 = {"56to28": (24, 144, 32), "14to7": (96, 576, 160)}
POISON = 0xDEAD_BEEF_DEAD_BEEF  # of tb/dram.sv
TILES = (1, 4, 7)               # tile heights (TILE_ROWS) of the tests on MobileNetV2 blocks
SMALL_TILES = (1, 2, 3, 4, 7)   # ... and of those on small layers: line buffer slots of 1, 2 and 3 rows


def unpack(words) -> Job:
    """The job of five descriptor words: the inverse of sw.fusion.pack."""
    value = sum(int(word) << 64 * i for i, word in enumerate(words))
    values = {}
    for field, bits in zip(fields(Job), WIDTHS, strict=True):
        v = value & ((1 << bits) - 1)
        value >>= bits
        values[field.name] = v - (1 << bits) if field.name.startswith("z_") and v >> (bits - 1) else v
    return Job(**values)


def schedule(job: Job, banks: int = 2, tile: int = 1) -> int:
    """Cycles of a job when the DRAM never stalls: the formulas of rtl/controller.sv, for tiles of
    `tile` rows. Only those of a fused job depend on the fusion buffer's banks."""
    g, g_out, h, w, s = job.cin // 8, job.cout // 8, job.hin, job.win, job.stride
    h_out, w_out = (h - 1) // s + 1, (w - 1) // s + 1
    if s == 2:  # a tile's 2 * tile + 1 input rows must fit in the line buffer
        line_rows = 3 * ceil((tile + 2) / 3)
        tile = min(tile, (line_rows - 1) // 2)
    tiles = [min(tile, h_out - row) for row in range(0, h_out, tile)]

    def array(t: int) -> int:
        return g_out * g * (t * w_out + 8)

    if job.mode == PW:
        return (g * g_out * 8 + LATENCY) + (job.cout + LATENCY) + sum(
            (t * w * g + LATENCY) + job.residual * (t * w * g_out + LATENCY) + array(t) + 21 + (t * w * g_out + 2)
            for t in tiles)

    columns = w + 1 if s == 1 or w % 2 else w  # with the padding column if the last output needs it
    depthwise = [g * (9 + t * columns) + 9 for t in tiles]
    loads, done, loaded = [], 0, 0
    for t in tiles:
        done += t
        bottom = min(s * (done - 1) + 1, h - 1)  # the last input row of the tile's last window
        rows, loaded = bottom + 1 - loaded, bottom + 1
        loads.append(rows * w * g + LATENCY if rows else 0)
    cycles = (9 * g + LATENCY) + (job.cin + LATENCY)
    if job.mode == DW:
        return cycles + sum(loads) + sum(depthwise) + sum(t * w_out * g + 2 for t in tiles)

    cycles += (8 * g * g_out + LATENCY) + (job.cout + LATENCY) + sum(loads)
    cycles += sum(job.residual * (t * w_out * g_out + LATENCY) + (t * w_out * g_out + 2) for t in tiles)
    cycles += depthwise[0] + array(tiles[-1]) + 21
    for t, d in zip(tiles, depthwise[1:]):  # a depthwise tile with the pointwise tile before it
        cycles += max(array(t) + 21, d) if banks == 2 else array(t) + max(21, d)
    return cycles


# ---------------------------------------------------------------------------------------------
# cocotb


def counters(dut) -> dict[str, int]:
    reads = dut.read_bytes.value.to_unsigned()
    return {"cycles": dut.busy_cycles.value.to_unsigned(),
            **{name: reads >> 64 * i & (2**64 - 1) for i, name in enumerate(STREAMS)},
            "outputs": dut.write_bytes.value.to_unsigned()}


async def send(dut, word: int) -> None:
    """Offer a descriptor word at a falling edge; return at the falling edge after it is taken."""
    dut.job_valid.value = 1
    dut.job_data.value = word
    while not dut.job_ready.value:
        await RisingEdge(dut.job_ready)
        await FallingEdge(dut.clk)
    await FallingEdge(dut.clk)


@cocotb.test()
async def run_jobs(dut):
    """Run the jobs of the $CONFIG file, one at a time or back to back, then write the DRAM's
    counts for each batch of jobs to the results file and the DRAM to the dump file."""
    config = json.loads(Path(os.environ["CONFIG"]).read_text())
    Clock(dut.clk, 10, unit="ns").start()
    dut.job_valid.value = 0
    dut.dump.value = 0
    dut.rst.value = 1
    await ClockCycles(dut.clk, 3)
    await FallingEdge(dut.clk)
    dut.rst.value = 0

    batches = [config["jobs"]] if config["back_to_back"] else [[job] for job in config["jobs"]]
    results = []
    for batch in batches:
        before = counters(dut)
        for job in batch:  # a job's first word waits until the previous job has finished
            for word in job:
                await send(dut, word)
        dut.job_valid.value = 0
        await with_timeout(FallingEdge(dut.busy), 100, "ms")
        await FallingEdge(dut.clk)
        after = counters(dut)
        results.append({name: after[name] - before[name] for name in after})

    dut.dump.value = 1
    await FallingEdge(dut.clk)
    dut.dump.value = 0
    await FallingEdge(dut.clk)
    Path(config["results"]).write_text(json.dumps(results))


# ---------------------------------------------------------------------------------------------
# pytest


def read_hex(path: Path) -> tuple[int, np.ndarray]:
    """DRAM address and words of an image file of sw/fusion.py."""
    address, *words = path.read_text().split()
    return int(address[1:], 16), np.array([int(word, 16) for word in words], np.uint64)


def run(tmp_path: Path, images: list[Path], jobs: list[list[int]], back_to_back: bool = False,
        stall: int = 0, banks: int = 2, tile: int = 1) -> tuple[list[dict[str, int]], np.ndarray]:
    """Simulate the jobs with the DRAM loaded from the image files, on the accelerator built with
    `banks` banks in the fusion buffer and tiles of `tile` rows. Return the DRAM's counts for each
    batch of jobs, and its final content."""
    dram, dump, results, config = (tmp_path / name for name in ("dram.hex", "dump.hex", "results.json", "config.json"))
    dram.write_text("".join(path.read_text() for path in images))
    config.write_text(json.dumps({"jobs": jobs, "back_to_back": back_to_back, "results": str(results)}))
    simulate("accelerator_tb", SOURCES, "tb.test_accelerator", {"CONFIG": str(config)}, TB_SOURCES,
             [f"+dram={dram}", f"+dump={dump}", f"+stall={stall}"], {"FUSION_BANKS": banks, "TILE_ROWS": tile})
    words = [int(line, 16) for line in dump.read_text().split() if not line.startswith(("//", "@"))]
    return json.loads(results.read_text()), np.array(words, np.uint64)


def check_output(memory: np.ndarray, address: int, want: np.ndarray, name: str) -> None:
    got = memory[address:address + len(want)]
    bad = np.flatnonzero(got != want)
    assert not bad.size, (f"{name}: {bad.size} of {len(want)} words differ, the first at word {bad[0]}:"
                          f" got {int(got[bad[0]]):016x}, want {int(want[bad[0]]):016x}")


def check_counts(results: list[dict[str, int]], traffic: list[Traffic], cycles: list[int] | None) -> None:
    """The DRAM's counts against the analytical model's traffic and, if given, the schedule."""
    for result, t, c in zip(results, traffic, cycles or [None] * len(traffic), strict=True):
        assert {name: result[name] for name in asdict(t)} == asdict(t)
        if c is not None:
            assert result["cycles"] == c


def check_block(folder: Path, net, plan, channels: tuple[int, int, int], tmp_path: Path,
                tile: int, layers: tuple[int, ...] = (0, 2), back_to_back: bool = False, stall: int = 0,
                banks: int = 2) -> None:
    """Run the jobs of the block's `layers` (0 expand, 1 depthwise, 2 project) from the unfused job
    list that sw.fusion wrote to `folder`. The DRAM holds the block's weights, parameters and input,
    and the input of every layer that no earlier job of the run writes."""
    words = [int(line, 16) for line in (folder / "jobs_unfused.hex").read_text().split()]
    jobs = [words[i:i + 5] for i in range(0, len(words), 5)]
    assert [unpack(job).mode for job in jobs] == [PW, DW, PW]
    jobs = [jobs[i] for i in layers]
    loaded = ["weights", "params", "input"] + [FILES[i] for i in layers if i > 0 and i - 1 not in layers]
    results, memory = run(tmp_path, [folder / f"{f}.hex" for f in loaded], jobs, back_to_back, stall, banks, tile)
    for i in layers:
        check_output(memory, *read_hex(folder / f"{FILES[i + 1]}.hex"), FILES[i + 1])

    # The analytical model's traffic of each layer, a group of its own. (For the late block's
    # layers the model streams the weights through one tile of all 7 rows instead of keeping them
    # on chip: a smaller buffer for the same traffic, every weight read once.)
    start = find_block(net.layers, *channels)
    groups = [next(g for g in plan if g.start == start + i) for i in layers]
    assert all(g.stop == g.start + 1 for g in groups)
    traffic = [g.traffic for g in groups]
    cycles = None if stall else [schedule(unpack(job), tile=tile) for job in jobs]
    if back_to_back:
        traffic, cycles = [sum(traffic, Traffic())], cycles and [sum(cycles)]
    check_counts(results, traffic, cycles)


def check_fused_block(folder: Path, net, plan, fused_plan, channels: tuple[int, int, int], tmp_path: Path,
                      banks: int, tile: int, back_to_back: bool = False, stall: int = 0) -> None:
    """Run the fused job list that sw.fusion wrote to `folder`: the expand layer, then the depthwise
    and project layers as one job. The DRAM holds the block's weights, parameters and input. The
    outputs are compared with the same images as those of the unfused jobs."""
    words = [int(line, 16) for line in (folder / "jobs_fused.hex").read_text().split()]
    jobs = [words[i:i + 5] for i in range(0, len(words), 5)]
    assert [unpack(job).mode for job in jobs] == [PW, FUSED]
    results, memory = run(tmp_path, [folder / f"{f}.hex" for f in ("weights", "params", "input")], jobs,
                          back_to_back, stall, banks, tile)
    for name in ("expand", "project"):
        check_output(memory, *read_hex(folder / f"{name}.hex"), name)
    address, intermediate = read_hex(folder / "depthwise.hex")
    assert (memory[address:address + len(intermediate)] == POISON).all(), "the depthwise output reached the DRAM"

    # The traffic of the fused plan's groups, which is that of the unfused layers less the
    # intermediate's round trip.
    start = find_block(net.layers, *channels)
    traffic = [next(g for g in fused_plan if (g.start, g.stop) == at).traffic
               for at in ((start, start + 1), (start + 1, start + 3))]
    unfused = sum((g.traffic for g in plan if start <= g.start < start + 3), Traffic())
    assert unfused.total - sum(traffic, Traffic()).total == 2 * 8 * len(intermediate)
    cycles = None if stall else [schedule(unpack(job), banks, tile) for job in jobs]
    if back_to_back:
        traffic, cycles = [sum(traffic, Traffic())], cycles and [sum(cycles)]
    check_counts(results, traffic, cycles)


@pytest.fixture(scope="module")
def plan(model):
    """The unfused plan, with the budget of python -m sw.fusion."""
    return model[0].select(140 * BRAM36_BYTES, "unfused")


@pytest.fixture(scope="module")
def fused_plan(model):
    """The plan with depthwise->pointwise pairs fused, with the budget of python -m sw.fusion."""
    return model[0].select(140 * BRAM36_BYTES, "rtl")


@pytest.fixture(scope="module")
def blocks(model, plan, fused_plan, tmp_path_factory) -> dict[str, Path]:
    """The folders of the files sw.fusion writes for the blocks of the test model: its three blocks,
    and the two stride-2 ones."""
    net, qlayers, tensors = model
    folders = {}
    for label, channels in (BLOCKS | STRIDE_2).items():
        images, jobs = build(net, qlayers, tensors, find_block(net.layers, *channels),
                             {"unfused": plan, "fused": fused_plan})
        folders[label] = tmp_path_factory.mktemp(label)
        write(folders[label], images, jobs)
    return folders


def random_layer(rng, cin: int, cout: int, residual: bool) -> QLayer:
    """A pointwise layer with random parameters, scaled so that most outputs fall inside int8."""
    skip = (dict(skip_mult=int(rng.integers(2**14, 2**15)), skip_shift=int(rng.integers(14, 17)),
                 z_skip=int(rng.integers(-128, 128))) if residual else {})
    return QLayer("pw", 1, rng.integers(-127, 128, (cout, cin), dtype=np.int8),
                  rng.integers(-2**12, 2**12, cout).astype(np.int32), rng.integers(2**14, 2**15, cout),
                  rng.integers(21, 26, cout), 0, int(rng.integers(-128, 128)), **skip)


@pytest.mark.parametrize("tile", SMALL_TILES)
def test_small_layers(tmp_path, tile):
    """Layers of one or two channel groups, so that every pass is both the first and the last of
    its output group: 8 -> 8 channels with a residual on 3 x 5 pixels, and 8 -> 16 channels on
    rows of a single pixel (4 x 1), the shortest passes. A taller image, 16 -> 8 channels with a
    residual on 17 x 3 pixels, takes several tiles at every tile height."""
    rng = np.random.default_rng(0)
    images, outputs, jobs, traffic = [], [], [], []
    end = 0

    def place(name: str, words: np.ndarray, load: bool = True) -> int:
        """Place an image after the previous ones; write it to a file if the DRAM loads it."""
        nonlocal end
        address, end = end, end + len(words)
        if load:
            images.append(tmp_path / f"{name}.hex")
            write_hex(images[-1], words, address)
        return address

    for n, (cin, cout, h, w, residual) in enumerate([(8, 8, 3, 5, True), (8, 16, 4, 1, False),
                                                       (16, 8, 17, 3, True)]):
        q = random_layer(rng, cin, cout, residual)
        x = rng.integers(-128, 128, (cin, h, w), dtype=np.int8)
        skip = rng.integers(-128, 128, (cout, h, w), dtype=np.int8) if residual else None
        out = activation_words(run_layer(q, x, skip))
        job = Job(hin=h, win=w, cin=cin, cout=cout, mode=PW, stride=1, residual=int(residual),
                  z_pw=q.z_out, z_skip=q.z_skip, skip_shift=q.skip_shift, skip_mult=q.skip_mult,
                  weights=place(f"weights{n}", weight_words(q)), params=place(f"params{n}", param_words(q)),
                  input=place(f"input{n}", activation_words(x)),
                  skip=place(f"skip{n}", activation_words(skip)) if residual else 0,
                  output=place(f"output{n}", out, load=False))
        jobs.append(pack(job))
        outputs.append((job.output, out))
        traffic.append(Traffic(inputs=x.size, residuals=skip.size if residual else 0, outputs=out.size * 8,
                               weights=q.weight.size, params=8 * cout))

    results, memory = run(tmp_path, images, jobs, tile=tile)
    for n, (address, want) in enumerate(outputs):
        check_output(memory, address, want, f"layer {n}")
    check_counts(results, traffic, [schedule(unpack(job), tile=tile) for job in jobs])


def random_depthwise(rng, c: int, stride: int) -> QLayer:
    """A depthwise layer with random parameters, scaled so that most outputs fall inside int8."""
    return QLayer("dw", stride, rng.integers(-127, 128, (c, 3, 3), dtype=np.int8),
                  rng.integers(-2**12, 2**12, c).astype(np.int32), rng.integers(2**14, 2**15, c),
                  rng.integers(19, 24, c), int(rng.integers(-128, 128)), int(rng.integers(-128, 128)))


@pytest.mark.parametrize("tile", SMALL_TILES)
@pytest.mark.parametrize("banks", (0, 1, 2))
def test_small_depthwise(tmp_path, banks, tile):
    """Depthwise layers of one or two channel groups on small images, at both strides: odd and
    even sizes, so that the padding column and row at the right and bottom come and go, and images
    of a single row or column; and taller images, of several tiles at every tile height, whose
    last tile is full, shorter, or a single row that loads no input. With each bank count of the
    fusion buffer, which every output row goes through, and without one."""
    rng = np.random.default_rng(1)
    images, outputs, jobs, traffic = [], [], [], []
    end = 0

    def place(name: str, words: np.ndarray, load: bool = True) -> int:
        """Place an image after the previous ones; write it to a file if the DRAM loads it."""
        nonlocal end
        address, end = end, end + len(words)
        if load:
            images.append(tmp_path / f"{name}.hex")
            write_hex(images[-1], words, address)
        return address

    shapes = [(8, 3, 5, 1), (16, 4, 6, 1), (8, 5, 7, 2), (16, 4, 6, 2), (8, 1, 1, 1), (8, 1, 1, 2),
              (16, 1, 4, 1), (8, 5, 1, 2),
              (16, 17, 3, 1), (8, 15, 2, 1), (8, 14, 4, 1), (16, 19, 4, 2), (8, 17, 3, 2), (8, 16, 5, 2)]
    for n, (c, h, w, stride) in enumerate(shapes):
        q = random_depthwise(rng, c, stride)
        x = rng.integers(-128, 128, (c, h, w), dtype=np.int8)
        out = activation_words(run_layer(q, x))
        job = Job(hin=h, win=w, cin=c, cout=c, mode=DW, stride=stride, z_pad=q.z_in, z_dw=q.z_out,
                  weights=place(f"weights{n}", weight_words(q)), params=place(f"params{n}", param_words(q)),
                  input=place(f"input{n}", activation_words(x)), output=place(f"output{n}", out, load=False))
        jobs.append(pack(job))
        outputs.append((job.output, out))
        traffic.append(Traffic(inputs=x.size, outputs=out.size * 8, weights=q.weight.size, params=8 * c))

    results, memory = run(tmp_path, images, jobs, banks=banks, tile=tile)
    for n, (address, want) in enumerate(outputs):
        check_output(memory, address, want, f"layer {n} {shapes[n]}")
    check_counts(results, traffic, [schedule(unpack(job), tile=tile) for job in jobs])


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("label", BLOCKS)
def test_block(model, plan, blocks, label, tile, tmp_path):
    """The expand and project layers of a block of the test model, one job at a time."""
    check_block(blocks[label], model[0], plan, BLOCKS[label], tmp_path, tile)


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("label", BLOCKS)
def test_block_with_stalls(model, plan, blocks, label, tile, tmp_path):
    """The same, back to back (the project job's first word waits at the job port while the expand
    job runs), with both DRAM ports refusing 30% of the requests."""
    check_block(blocks[label], model[0], plan, BLOCKS[label], tmp_path, tile, back_to_back=True, stall=STALL)


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("label", BLOCKS)
def test_pretrained_block(model, plan, label, tile, tmp_path):
    """The expand and project layers of a block of the pretrained MobileNetV2, from build/. Its
    layer table, and so the analytical model's traffic, is that of the test model."""
    folder = REPO / "build" / label
    if not folder.exists():
        pytest.skip("build/ holds no images of the pretrained model: run python -m sw.fusion")
    check_block(folder, model[0], plan, BLOCKS[label], tmp_path, tile)


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("label", BLOCKS | STRIDE_2)
def test_depthwise(model, plan, blocks, label, tile, tmp_path):
    """The depthwise layer of a block of the test model: the three blocks of the fusion pass at
    stride 1, and two blocks at stride 2."""
    check_block(blocks[label], model[0], plan, (BLOCKS | STRIDE_2)[label], tmp_path, tile, layers=(1,))


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("label", BLOCKS)
def test_pretrained_depthwise(model, plan, label, tile, tmp_path):
    """The depthwise layer of a block of the pretrained MobileNetV2, from build/."""
    folder = REPO / "build" / label
    if not folder.exists():
        pytest.skip("build/ holds no images of the pretrained model: run python -m sw.fusion")
    check_block(folder, model[0], plan, BLOCKS[label], tmp_path, tile, layers=(1,))


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("label", BLOCKS)
def test_unfused_block_with_stalls(model, plan, blocks, label, tile, tmp_path):
    """A whole block of the test model unfused: expand, depthwise and project back to back, with
    both DRAM ports refusing 30% of the requests. The DRAM starts with only the weights, the
    parameters and the block's input; each layer reads its input from where the previous one wrote
    it, and the traffic is that of the unfused plan for the block."""
    check_block(blocks[label], model[0], plan, BLOCKS[label], tmp_path, tile, layers=(0, 1, 2), back_to_back=True,
                stall=STALL)


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("stall", (0, STALL))
@pytest.mark.parametrize("label", BLOCKS | STRIDE_2)
def test_block_without_fusion_buffer(model, plan, blocks, label, stall, tile, tmp_path):
    """A whole block of the test model unfused, on the accelerator built without a fusion buffer: one job
    at a time, or back to back with stalls. The outputs, the traffic and the cycles are those of the
    accelerator with one."""
    check_block(blocks[label], model[0], plan, (BLOCKS | STRIDE_2)[label], tmp_path, tile, layers=(0, 1, 2),
                back_to_back=stall > 0, stall=stall, banks=0)


@pytest.mark.parametrize("tile", SMALL_TILES)
@pytest.mark.parametrize("banks", (1, 2))
def test_small_fused(tmp_path, banks, tile):
    """Fused pairs of a few channel groups on small images, with each bank count of the fusion
    buffer: both strides, odd and even sizes, single rows and columns, with and without a residual.
    The array is the slower engine except in the jobs with 16 input groups and one output group. A
    depthwise tile that loads no input row follows the first step at once if the image has one row
    more than a tile. The last jobs have taller images, of several tiles at every tile height.
    Depthwise jobs and a pointwise job run between the fused ones: each kind must leave the fusion
    buffer ready for the next."""
    rng = np.random.default_rng(2)
    images, outputs, jobs, traffic, intermediates = [], [], [], [], []
    end = 0

    def place(name: str, words: np.ndarray, load: bool = True) -> int:
        """Place an image after the previous ones; write it to a file if the DRAM loads it."""
        nonlocal end
        address, end = end, end + len(words)
        if load:
            images.append(tmp_path / f"{name}.hex")
            write_hex(images[-1], words, address)
        return address

    shapes = [(FUSED, 8, 8, 3, 5, 1, True), (FUSED, 16, 8, 4, 6, 1, False), (FUSED, 8, 16, 5, 7, 2, False),
              (DW, 16, 16, 3, 4, 1, False), (FUSED, 16, 8, 4, 6, 2, False), (FUSED, 8, 8, 1, 1, 1, True),
              (PW, 16, 8, 3, 4, 1, True), (FUSED, 8, 8, 1, 1, 2, False), (FUSED, 8, 8, 2, 1, 1, False),
              (FUSED, 16, 8, 2, 3, 1, True), (FUSED, 16, 16, 2, 9, 1, False), (FUSED, 16, 16, 1, 4, 1, False),
              (FUSED, 8, 8, 5, 1, 2, False), (FUSED, 24, 16, 6, 5, 2, True),
              (FUSED, 128, 8, 4, 4, 1, False), (FUSED, 16, 8, 17, 3, 1, True), (FUSED, 8, 16, 15, 2, 1, False),
              (FUSED, 8, 8, 8, 3, 1, False), (FUSED, 8, 8, 5, 3, 1, False), (FUSED, 16, 8, 19, 4, 2, True),
              (DW, 8, 8, 9, 2, 1, False), (FUSED, 8, 16, 16, 5, 2, False), (FUSED, 128, 8, 9, 4, 1, False)]
    for n, (mode, cin, cout, h, w, stride, residual) in enumerate(shapes):
        x = out = rng.integers(-128, 128, (cin, h, w), dtype=np.int8)
        weights, params, engines = [], [], {}
        if mode != PW:
            q = random_depthwise(rng, cin, stride)
            out = run_layer(q, x)
            weights, params = [weight_words(q)], [param_words(q)]
            engines.update(z_pad=q.z_in, z_dw=q.z_out)
            if mode == FUSED:
                intermediates.append((place(f"depthwise{n}", activation_words(out), load=False), out.size // 8))
        if mode != DW:
            q = random_layer(rng, cin, cout, residual)
            skip = rng.integers(-128, 128, (cout, *out.shape[1:]), dtype=np.int8) if residual else None
            out = run_layer(q, out, skip)
            weights, params = weights + [weight_words(q)], params + [param_words(q)]
            engines.update(z_pw=q.z_out, z_skip=q.z_skip, skip_shift=q.skip_shift, skip_mult=q.skip_mult)
            if residual:
                engines.update(residual=1, skip=place(f"skip{n}", activation_words(skip)))
        weights, params, words = np.concatenate(weights), np.concatenate(params), activation_words(out)
        job = Job(hin=h, win=w, cin=cin, cout=cout, mode=mode, stride=stride,
                  weights=place(f"weights{n}", weights), params=place(f"params{n}", params),
                  input=place(f"input{n}", activation_words(x)), output=place(f"output{n}", words, load=False),
                  **engines)
        jobs.append(pack(job))
        outputs.append((job.output, words))
        traffic.append(Traffic(inputs=x.size, residuals=out.size * residual, outputs=out.size,
                               weights=8 * len(weights), params=8 * len(params)))

    results, memory = run(tmp_path, images, jobs, banks=banks, tile=tile)
    for n, (address, want) in enumerate(outputs):
        check_output(memory, address, want, f"job {n} {shapes[n]}")
    for address, count in intermediates:
        assert (memory[address:address + count] == POISON).all(), "a depthwise output reached the DRAM"
    check_counts(results, traffic, [schedule(unpack(job), banks, tile) for job in jobs])


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("banks", (1, 2))
@pytest.mark.parametrize("label", BLOCKS | STRIDE_2)
def test_fused_block(model, plan, fused_plan, blocks, label, banks, tile, tmp_path):
    """A block of the test model with its depthwise and project layers fused, one job at a time: the
    three blocks of the fusion pass, and the two with a stride-2 depthwise layer."""
    check_fused_block(blocks[label], model[0], plan, fused_plan, (BLOCKS | STRIDE_2)[label], tmp_path, banks, tile)


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("banks", (1, 2))
@pytest.mark.parametrize("label", BLOCKS)
def test_fused_block_with_stalls(model, plan, fused_plan, blocks, label, banks, tile, tmp_path):
    """The same, back to back, with both DRAM ports refusing 30% of the requests."""
    check_fused_block(blocks[label], model[0], plan, fused_plan, BLOCKS[label], tmp_path, banks, tile,
                      back_to_back=True, stall=STALL)


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("banks", (1, 2))
@pytest.mark.parametrize("label", BLOCKS)
def test_pretrained_fused_block(model, plan, fused_plan, label, banks, tile, tmp_path):
    """A block of the pretrained MobileNetV2, from build/, with its depthwise and project layers fused."""
    folder = REPO / "build" / label
    if not folder.exists():
        pytest.skip("build/ holds no images of the pretrained model: run python -m sw.fusion")
    check_fused_block(folder, model[0], plan, fused_plan, BLOCKS[label], tmp_path, banks, tile)
