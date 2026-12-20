"""End-to-end tests of the accelerator (rtl/accelerator.sv): pointwise jobs, from DRAM to DRAM.

The testbench (tb/accelerator_tb.sv) connects the accelerator to a DRAM model (tb/dram.sv) that
counts the bytes read and written. A test loads the DRAM with images in the formats of
sw/fusion.py, sends the job descriptors, waits for each job to finish and then compares
  - every output word in DRAM with the reference model's output;
  - the bytes the DRAM counted for each job with the analytical model's traffic of that layer;
  - if the DRAM never stalls, the cycles of each job with the controller's schedule.
The DRAM holds only what the jobs read; every other word, the outputs' places included, holds a
poison value until it is written.

The MobileNetV2 blocks come from the untrained test model (conftest.py) and from the pretrained
model, whose images `python -m sw.fusion` writes to build/.
"""
import json
import os
from dataclasses import asdict, fields
from pathlib import Path

import cocotb
import numpy as np
import pytest
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, RisingEdge, with_timeout

from sw.analytical import BRAM36_BYTES, Traffic
from sw.fusion import (BLOCKS, PW, WIDTHS, Job, activation_words, build, find_block, pack, param_words,
                       weight_words, write, write_hex)
from sw.reference import QLayer, run_layer
from tb.sim import REPO, simulate

LATENCY = 32  # DRAM read latency, the default of tb/accelerator_tb.sv
STALL = 77    # in the tests with stalls, each DRAM port refuses requests with probability 77/256 (30%)
SOURCES = ["delay.sv", "pe.sv", "accumulators.sv", "systolic_array.sv", "postprocess.sv", "ram.sv",
           "dram_writer.sv", "controller.sv", "accelerator.sv"]
TB_SOURCES = ["dram.sv", "accelerator_tb.sv"]
STREAMS = ("weights", "params", "inputs", "residuals")  # the DRAM's read counters, as Traffic fields


def unpack(words) -> Job:
    """The job of five descriptor words: the inverse of sw.fusion.pack."""
    value = sum(int(word) << 64 * i for i, word in enumerate(words))
    values = {}
    for field, bits in zip(fields(Job), WIDTHS, strict=True):
        v = value & ((1 << bits) - 1)
        value >>= bits
        values[field.name] = v - (1 << bits) if field.name.startswith("z_") and v >> (bits - 1) else v
    return Job(**values)


def schedule(job: Job) -> int:
    """Cycles of a pointwise job when the DRAM never stalls: the formula of rtl/controller.sv."""
    g_in, g_out, w = job.cin // 8, job.cout // 8, job.win
    row = ((w * g_in + LATENCY) + job.residual * (w * g_out + LATENCY) + g_out * g_in * (w + 8) + 21
           + (w * g_out + 2))
    return (g_in * g_out * 8 + LATENCY) + (job.cout + LATENCY) + job.hin * row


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
        stall: int = 0) -> tuple[list[dict[str, int]], np.ndarray]:
    """Simulate the jobs with the DRAM loaded from the image files. Return the DRAM's counts for
    each batch of jobs, and its final content."""
    dram, dump, results, config = (tmp_path / name for name in ("dram.hex", "dump.hex", "results.json", "config.json"))
    dram.write_text("".join(path.read_text() for path in images))
    config.write_text(json.dumps({"jobs": jobs, "back_to_back": back_to_back, "results": str(results)}))
    simulate("accelerator_tb", SOURCES, "tb.test_accelerator", {"CONFIG": str(config)}, TB_SOURCES,
             [f"+dram={dram}", f"+dump={dump}", f"+stall={stall}"])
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


def check_block(folder: Path, net, plan, label: str, tmp_path: Path, back_to_back: bool = False,
                stall: int = 0) -> None:
    """Run the pointwise jobs (expand and project) of the block whose images sw.fusion wrote to
    `folder`, from its unfused job list. The DRAM holds the block's weights, parameters, input and
    depthwise output, the project layer's input."""
    words = [int(line, 16) for line in (folder / "jobs_unfused.hex").read_text().split()]
    jobs = [job for job in (words[i:i + 5] for i in range(0, len(words), 5)) if unpack(job).mode == PW]
    assert len(jobs) == 2
    results, memory = run(tmp_path, [folder / f"{f}.hex" for f in ("weights", "params", "input", "depthwise")],
                          jobs, back_to_back, stall)
    for name in ("expand", "project"):
        check_output(memory, *read_hex(folder / f"{name}.hex"), name)

    # The analytical model's traffic of each layer, a group of its own. (For the late block's
    # layers the model streams the weights through one tile of all 7 rows instead of keeping them
    # on chip: a smaller buffer for the same traffic, every weight read once.)
    start = find_block(net.layers, *BLOCKS[label])
    groups = [next(g for g in plan if g.start == i) for i in (start, start + 2)]
    assert all(g.stop == g.start + 1 for g in groups)
    traffic = [g.traffic for g in groups]
    cycles = None if stall else [schedule(unpack(job)) for job in jobs]
    if back_to_back:
        traffic, cycles = [sum(traffic, Traffic())], cycles and [sum(cycles)]
    check_counts(results, traffic, cycles)


@pytest.fixture(scope="module")
def plan(model):
    """The unfused plan, with the budget of python -m sw.fusion."""
    return model[0].select(140 * BRAM36_BYTES, "unfused")


@pytest.fixture(scope="module")
def blocks(model, plan, tmp_path_factory) -> dict[str, Path]:
    """The folders of the files sw.fusion writes for the blocks of the test model."""
    net, qlayers, tensors = model
    folders = {}
    for label, channels in BLOCKS.items():
        images, jobs = build(net, qlayers, tensors, find_block(net.layers, *channels), {"unfused": plan})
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


def test_small_layers(tmp_path):
    """Layers of one or two channel groups, so that every pass is both the first and the last of
    its output group: 8 -> 8 channels with a residual on 3 x 5 pixels, and 8 -> 16 channels on
    rows of a single pixel (4 x 1), the shortest passes."""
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

    for n, (cin, cout, h, w, residual) in enumerate([(8, 8, 3, 5, True), (8, 16, 4, 1, False)]):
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

    results, memory = run(tmp_path, images, jobs)
    for n, (address, want) in enumerate(outputs):
        check_output(memory, address, want, f"layer {n}")
    check_counts(results, traffic, [schedule(unpack(job)) for job in jobs])


@pytest.mark.parametrize("label", BLOCKS)
def test_block(model, plan, blocks, label, tmp_path):
    """The expand and project layers of a block of the test model, one job at a time."""
    check_block(blocks[label], model[0], plan, label, tmp_path)


@pytest.mark.parametrize("label", BLOCKS)
def test_block_with_stalls(model, plan, blocks, label, tmp_path):
    """The same, back to back (the project job's first word waits at the job port while the expand
    job runs), with both DRAM ports refusing 30% of the requests."""
    check_block(blocks[label], model[0], plan, label, tmp_path, back_to_back=True, stall=STALL)


@pytest.mark.parametrize("label", BLOCKS)
def test_pretrained_block(model, plan, label, tmp_path):
    """The expand and project layers of a block of the pretrained MobileNetV2, from build/. Its
    layer table, and so the analytical model's traffic, is that of the test model."""
    folder = REPO / "build" / label
    if not folder.exists():
        pytest.skip("build/ holds no images of the pretrained model: run python -m sw.fusion")
    check_block(folder, model[0], plan, label, tmp_path)
