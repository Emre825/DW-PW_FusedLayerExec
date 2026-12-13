"""Tests of the post-processing unit (rtl/postprocess.sv) against the reference model.

Each input is the eight sums of one pixel and output group, with the parameter words of the
group's channels and the skip tensor's word. The inputs come in the order the array produces
them: row, output group, pixel. The words come from the image functions of sw/fusion.py, and
the expected outputs from sw/reference.py.
"""
import os
import random
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge

from sw.fusion import BLOCKS, activation_words, find_block, param_words
from sw.reference import QLayer, accumulate, postprocess
from tb.sim import simulate

LATENCY = 4  # cycles from an input to its output word
FIELDS = ("bias", "mult", "shift", "z_out", "skip_mult", "skip_shift", "z_skip")
ONE = (2**14, 14)   # multiplier and shift that multiply by 1
HALF = (2**14, 15)  # ... by 0.5
MAX = 2**31 - 1     # largest |sum + bias| that the reference model allows


def layer(bias, mult, shift, z_out=0, skip_mult=0, skip_shift=0, z_skip=0) -> QLayer:
    """A layer with these parameters; its weights do not matter here."""
    bias = np.asarray(bias, np.int32)
    return QLayer("pw", 1, np.zeros((len(bias), 1), np.int8), bias, np.asarray(mult), np.asarray(shift),
                  0, z_out, skip_mult, skip_shift, z_skip)


def pack(values, bits: int) -> int:
    """Values as one integer of len(values) fields, the first in the lowest bits."""
    return sum((int(v) & ((1 << bits) - 1)) << bits * i for i, v in enumerate(values))


def inputs(q: QLayer, acc: np.ndarray, skip: np.ndarray | None) -> tuple[list[tuple], list[int]]:
    """In the array's order, the input (sums, parameter words, skip word) of every pixel and
    output group of the sums acc (c, h, w), and the expected output words."""
    c, h, w = acc.shape
    groups = c // 8
    params = param_words(q).reshape(groups, 8)
    # Without a residual, the unit must ignore the skip word, so it carries noise.
    noise = np.random.default_rng(0).integers(-128, 128, acc.shape, dtype=np.int8)
    skips = activation_words(noise if skip is None else skip).reshape(h, w, groups)
    want = activation_words(postprocess(q, acc, skip)).reshape(h, w, groups)
    cycles, words = [], []
    for row in range(h):
        for group in range(groups):
            for pixel in range(w):
                sums = acc[8 * group:8 * group + 8, row, pixel]
                cycles.append((pack(sums, 32), pack(params[group], 64), int(skips[row, pixel, group])))
                words.append(int(want[row, pixel, group]))
    return cycles, words


async def start(dut) -> None:
    Clock(dut.clk, 10, unit="ns").start()
    dut.in_valid.value = 0
    dut.rst.value = 1
    await ClockCycles(dut.clk, 3)


async def check(dut, q: QLayer, acc: np.ndarray, skip: np.ndarray | None = None, gaps: float = 0.0) -> None:
    """Run one job on the sums acc (c, h, w), residual if skip is given, and compare every output
    word, and the cycle it appears in, with the reference. Before each input, idle cycles follow
    one another with probability `gaps`."""
    cycles, want = inputs(q, acc, skip)
    rng = random.Random(0)
    schedule = []
    for item in cycles:
        while rng.random() < gaps:
            schedule.append(None)
        schedule.append(item)

    # The job constants; the previous job has left the pipeline. Without a residual, the skip
    # constants must be ignored too, so they get values that would change the outputs.
    skip_constants = (q.z_skip, q.skip_mult, q.skip_shift) if skip is not None else (-77, 2**14, 9)
    dut.residual.value = int(skip is not None)
    dut.z_out.value = int(q.z_out)
    dut.z_skip.value, dut.skip_mult.value, dut.skip_shift.value = map(int, skip_constants)

    outputs = []
    for cycle, item in enumerate(schedule + [None] * (LATENCY + 1)):
        # Inputs are applied at the falling edge and sampled at the next rising edge; an output
        # read at this falling edge comes from the input of cycle `cycle - LATENCY`.
        await FallingEdge(dut.clk)
        dut.rst.value = 0
        if dut.out_valid.value:
            outputs.append((cycle, dut.out_data.value.to_unsigned()))
        dut.in_valid.value = int(item is not None)
        if item is not None:
            dut.in_sums.value, dut.in_params.value, dut.in_skip.value = item

    sent = [cycle for cycle, item in enumerate(schedule) if item is not None]
    assert [cycle for cycle, _ in outputs] == [cycle + LATENCY for cycle in sent]
    got = [word for _, word in outputs]
    bad = next((i for i, (g, w) in enumerate(zip(got, want)) if g != w), None)
    assert bad is None, f"input {bad}: got {got[bad]:016x}, want {want[bad]:016x}"


def random_job(rng, groups: int, z_out: int, skip_shift: int | None = None):
    """One pixel for each of `groups` output groups, with random parameters over the reference
    model's full ranges: multipliers in [2**14, 2**15), shifts from 1 to 47. Half of the channels
    have sum + bias anywhere in (-2**31, 2**31); the other half are scaled so that the output
    lands near the int8 range. A residual job if `skip_shift` is given."""
    n = 8 * groups
    mult = rng.integers(2**14, 2**15, n)
    shift = rng.integers(1, 48, n)
    bound = np.clip((300 << shift) >> 14, 1, MAX)
    bound[::2] = MAX
    total = rng.integers(-bound, bound + 1)  # sum + bias
    bias = rng.integers(np.maximum(-2**31, total - MAX), np.minimum(MAX, total + 2**31) + 1)  # the sum is an int32
    acc = (total - bias)[:, None, None]
    if skip_shift is None:
        return layer(bias, mult, shift, z_out), acc, None
    q = layer(bias, mult, shift, z_out, int(rng.integers(2**14, 2**15)), skip_shift, int(rng.integers(-128, 128)))
    return q, acc, rng.integers(-128, 128, (n, 1, 1), dtype=np.int8)


def corner_job(cases: list[tuple], z_out: int = 0, skip_mult: int = 0, skip_shift: int = 0, z_skip: int = 0):
    """One channel for each case (sum, bias, multiplier, shift, skip), padded with zeros to whole
    output groups. A residual job if skip_mult is not 0."""
    cases = cases + [(0, 0, *ONE, 0)] * (-len(cases) % 8)
    acc, bias, mult, shift, skip = (np.array(column) for column in zip(*cases))
    skip = skip.astype(np.int8)[:, None, None] if skip_mult else None
    return layer(bias, mult, shift, z_out, skip_mult, skip_shift, z_skip), acc[:, None, None], skip


@cocotb.test()
async def random_values(dut):
    """Random parameters and sums, with new parameters on every cycle and no idle cycle. The
    zero-points include -128 (the ReLU6 layers) and 127."""
    await start(dut)
    rng = np.random.default_rng(0)
    for z_out in (-128, 0, 127, int(rng.integers(-128, 128))):
        await check(dut, *random_job(rng, 500, z_out))


@cocotb.test()
async def random_residual(dut):
    """Random residual jobs, with skip shifts from 1 to 47."""
    await start(dut)
    rng = np.random.default_rng(1)
    for skip_shift in (1, 8, 14, 15, 16, 17, 30, 47):
        await check(dut, *random_job(rng, 250, int(rng.integers(-128, 128)), skip_shift))


@cocotb.test()
async def random_gaps(dut):
    """Idle cycles at random between inputs."""
    await start(dut)
    rng = np.random.default_rng(2)
    await check(dut, *random_job(rng, 500, int(rng.integers(-128, 128)), 15), gaps=0.3)


@cocotb.test()
async def rounding(dut):
    """Ties round toward +infinity for both signs, in the main path and in the skip path."""
    await start(dut)
    # sum + bias from -5 to 5, halved: -2.5 -> -2, -1.5 -> -1, -0.5 -> 0, 0.5 -> 1, 1.5 -> 2, 2.5 -> 3.
    cases = [(v - 7, 7, *HALF, 0) for v in range(-5, 6)]
    # Divided by 2**26: ties at odd multiples of 2**25, and the values next to them.
    cases += [(v, 0, 2**14, 40, 0) for v in (-3 * 2**25, -2**25 - 1, -2**25, -2**25 + 1, 2**25 - 1, 2**25, 3 * 2**25)]
    await check(dut, *corner_job(cases))
    # The skip tensor halved, from -5 to 5, with a zero main path.
    await check(dut, *corner_job([(0, 0, *ONE, s) for s in range(-5, 6)], skip_mult=HALF[0], skip_shift=HALF[1]))


@cocotb.test()
async def saturation(dut):
    """The widest values and the edges of the int8 range."""
    await start(dut)
    widest = 2**15 - 1
    await check(dut, *corner_job([
        (MAX, 0, widest, 1, 0), (-MAX, 0, widest, 1, 0),           # the largest products, shifted the least
        (MAX, 0, widest, 47, 0), (-MAX, 0, widest, 47, 0),         # ... and the most
        (-2**31, 1, widest, 1, 0), (MAX - 5, 5, widest, 1, 0),     # the int32 extremes of the sum itself
        (0, MAX, widest, 47, 0), (0, -MAX, widest, 46, 0),         # ... and of the bias
        *[(v, 0, *ONE, 0) for v in (126, 127, 128, 1000, -127, -128, -129, -1000)]]))  # around the range
    # The extreme output zero-points; -128 is that of a ReLU6 layer.
    await check(dut, *corner_job([(v, 0, *ONE, 0) for v in (0, 1, -255, -256)], z_out=127))
    await check(dut, *corner_job([(v, 0, *ONE, 0) for v in (-1, 0, 255, 256)], z_out=-128))
    # The saturation comes after the skip addition: 130 - 10 gives 120, not 117 or 127.
    await check(dut, *corner_job([(130, 0, *ONE, -10), (-140, 0, *ONE, 10), (-135, 0, *ONE, 10),
                                  (200, 0, *ONE, -100), (127, 0, *ONE, 1), (-128, 0, *ONE, -1)],
                                 skip_mult=ONE[0], skip_shift=ONE[1]))
    # The widest skip terms: skip - z_skip = +-255 with the largest multiplier, shifted the least and the most.
    for z_skip, skip_shift in ((-128, 1), (127, 1), (-128, 47), (127, 47)):
        await check(dut, *corner_job([(0, 0, *ONE, s) for s in (-128, 0, 127)],
                                     skip_mult=widest, skip_shift=skip_shift, z_skip=z_skip))


@cocotb.test()
async def real_layers(dut):
    """Two rows of the test model's early depthwise layer (ReLU6) and project layer (residual),
    compared with the model's int8 outputs."""
    await start(dut)
    for kind in ("dw", "pw"):
        data = np.load(Path(os.environ["LAYERS"]) / f"{kind}.npz")
        q = layer(*(data[field] for field in FIELDS))
        skip = data["skip"] if "skip" in data.files else None
        assert np.array_equal(postprocess(q, data["acc"], skip), data["want"])
        await check(dut, q, data["acc"], skip)


def test_postprocess(model, tmp_path):
    net, qlayers, tensors = model
    start = find_block(net.layers, *BLOCKS["early"])
    expand, depthwise, project = net.layers[start:start + 3]
    dw, pw = qlayers[depthwise.name], qlayers[project.name]
    assert dw.z_out == -128 and project.residual  # what real_layers covers
    for kind, q, x, skip, want in (("dw", dw, tensors[expand.name], {}, tensors[depthwise.name]),
                                   ("pw", pw, tensors[depthwise.name], {"skip": tensors[project.residual][:, :2]},
                                    tensors[project.name])):
        np.savez(tmp_path / f"{kind}.npz", acc=accumulate(q, x)[:, :2], want=want[:, :2], **skip,
                 **{field: getattr(q, field) for field in FIELDS})
    simulate("postprocess", ["delay.sv", "postprocess.sv"], "tb.test_postprocess", {"LAYERS": str(tmp_path)})
