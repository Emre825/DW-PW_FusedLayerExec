"""Tests of the depthwise engine (rtl/depthwise.sv) against the reference model.

A layer is run the way the controller runs it: one tile of output rows at a time, and for each group
of 8 channels one pass: the group's 9 tap words, then for each row of the tile the columns of the
window's three input rows.
The words come from the image functions of sw/fusion.py, and the expected sums from
sw/reference.py. Words that the engine must replace by padding carry noise.
"""
import os
import random

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge

from sw.fusion import BLOCKS, activation_words, find_block, weight_words
from sw.reference import QLayer, accumulate
from tb.sim import simulate

LATENCY = 4  # cycles from the column that completes a window to its sums at the output
# in_valid, in_weight, in_tap, in_rows, in_first, in_pad_column, in_pad_row, in_emit
IDLE = (0, 0, 0, 0, 0, 0, 0, 0)


def depthwise(weight: np.ndarray, stride: int, z_in: int) -> QLayer:
    """A depthwise layer with these int8 weights (c, 3, 3); the other fields do not affect the sums."""
    c = len(weight)
    return QLayer("dw", stride, weight, np.zeros(c, np.int32), np.full(c, 2**14), np.full(c, 15), z_in, 0)


def out_size(n: int, stride: int) -> int:
    return (n - 1) // stride + 1


def words(layer: QLayer, x: np.ndarray, rows: range | None = None, gaps: float = 0.0, seed: int = 0,
          tile: int = 1) -> list[tuple]:
    """Input of every cycle that computes the output `rows` (all by default) of `layer` on the
    int8 tensor x (c, h, w), in tiles of `tile` rows. Before each word, idle cycles follow one another with probability `gaps`."""
    c, h, w = x.shape
    s = layer.stride
    groups = c // 8
    taps = weight_words(layer).reshape(groups, 9)
    pixels = activation_words(x).reshape(h, w, groups)
    last = w if s == 1 or w % 2 else w - 1  # the padding column x = w is sent if the last output needs it
    rng = random.Random(seed)
    cycles = []

    def send(word):
        while rng.random() < gaps:
            cycles.append(IDLE)
        cycles.append(word)

    rows = rows or range(out_size(h, s))
    for start in range(rows.start, rows.stop, tile):
        for g in range(groups):
            for t in range(9):
                send((1, 1, int(taps[g, t]), 0, 0, 0, 0, 0))
            for r in range(start, min(start + tile, rows.stop)):
                mid = s * r
                for col in range(last + 1):
                    column, pad_rows = 0, 0
                    for i, row in enumerate((mid - 1, mid, mid + 1)):
                        inside = 0 <= row < h and col < w
                        word = int(pixels[row, col, g]) if inside else rng.getrandbits(64)
                        column |= word << 64 * i
                        pad_rows |= (not 0 <= row < h) << i
                    emit = col >= 1 if s == 1 else col % 2 == 1
                    send((1, 0, rng.getrandbits(64), column, int(col == 0), int(col == w), pad_rows, int(emit)))
    return cycles


async def run(dut, z_pad: int, cycles: list[tuple]) -> list[tuple[int, list[int]]]:
    """After a reset, apply one input per cycle and return the cycle and the eight sums of every
    output. The test has started the clock."""
    dut.rst.value = 1
    dut.z_pad.value = z_pad & 0xFF
    await ClockCycles(dut.clk, 3)
    outputs = []
    for cycle, word in enumerate(cycles + [IDLE] * (LATENCY + 1)):
        # Inputs are applied at the falling edge and sampled at the next rising edge; an output
        # read at this falling edge comes from the input of cycle `cycle - LATENCY`.
        await FallingEdge(dut.clk)
        dut.rst.value = 0
        if dut.out_valid.value:
            value = dut.out_sums.value.to_unsigned()
            sums = [(value >> 32 * k) & 0xFFFF_FFFF for k in range(8)]
            outputs.append((cycle, [s - 2**32 if s >= 2**31 else s for s in sums]))
        (dut.in_valid.value, dut.in_weight.value, dut.in_tap.value, dut.in_rows.value, dut.in_first.value,
         dut.in_pad_column.value, dut.in_pad_row.value, dut.in_emit.value) = word
    return outputs


async def check(dut, layer: QLayer, x: np.ndarray, rows: range | None = None, gaps: float = 0.0,
                tile: int = 1) -> None:
    """Compute the output `rows` of `layer` on x and compare every output, and the cycle it
    appears in, with the reference."""
    cycles = words(layer, x, rows, gaps, tile=tile)
    outputs = await run(dut, layer.z_in, cycles)
    emitted = [cycle for cycle, (valid, weight, *_, emit) in enumerate(cycles) if valid and not weight and emit]
    assert [cycle for cycle, _ in outputs] == [cycle + LATENCY for cycle in emitted]
    # The reference's sums in the same order: tile, group, row, pixel; 8 channels per output.
    sums = accumulate(layer, x)
    if rows is not None:
        sums = sums[:, rows.start:rows.stop]
    c, h, w = sums.shape
    want = np.concatenate([sums[:, r:r + tile].reshape(c // 8, 8, -1).transpose(0, 2, 1).reshape(-1, 8)
                           for r in range(0, h, tile)])
    assert np.array_equal(np.array([s for _, s in outputs]), want)


def random_layer(rng, c: int, h: int, w: int, stride: int) -> tuple[QLayer, np.ndarray]:
    weight = rng.integers(-127, 128, (c, 3, 3), dtype=np.int8)
    return depthwise(weight, stride, int(rng.integers(-128, 128))), rng.integers(-128, 128, (c, h, w), dtype=np.int8)


@cocotb.test()
async def stride_1(dut):
    """Two groups on 5 x 7 pixels: every padding edge, odd sizes."""
    Clock(dut.clk, 10, unit="ns").start()
    await check(dut, *random_layer(np.random.default_rng(0), 16, 5, 7, 1))


@cocotb.test()
async def stride_2(dut):
    """Odd sizes (5 x 7: a padding column and row at the right and bottom) and even ones (6 x 6:
    none there)."""
    Clock(dut.clk, 10, unit="ns").start()
    rng = np.random.default_rng(1)
    await check(dut, *random_layer(rng, 16, 5, 7, 2))
    await check(dut, *random_layer(rng, 16, 6, 6, 2))


@cocotb.test()
async def tiny(dut):
    """Images of 1 x 1, 1 x 2, 2 x 1 and 2 x 2 pixels at both strides: windows with padding on
    several sides at once."""
    Clock(dut.clk, 10, unit="ns").start()
    rng = np.random.default_rng(2)
    for h, w in ((1, 1), (1, 2), (2, 1), (2, 2)):
        for stride in (1, 2):
            await check(dut, *random_layer(rng, 8, h, w, stride))


@cocotb.test()
async def back_to_back_passes(dut):
    """The early block's 144 channels on rows of 56 pixels: 18 passes per output row, every pass
    right after the previous one, with no idle cycle. A pass then takes 9 + 57 cycles."""
    Clock(dut.clk, 10, unit="ns").start()
    layer, x = random_layer(np.random.default_rng(3), 144, 3, 56, 1)
    assert len(words(layer, x)) == 3 * 18 * (9 + 57)
    await check(dut, layer, x)


@cocotb.test()
async def tiles(dut):
    """Several rows for each load of the taps: tiles of 4 and of 7 rows, the last one shorter, at both
    strides, with and without idle cycles."""
    Clock(dut.clk, 10, unit="ns").start()
    rng = np.random.default_rng(5)
    for tile in (4, 7):
        for stride in (1, 2):
            layer, x = random_layer(rng, 16, 17, 5, stride)
            await check(dut, layer, x, tile=tile)
            await check(dut, layer, x, gaps=0.3, tile=tile)


@cocotb.test()
async def random_gaps(dut):
    """Idle cycles at random between any two words, tap words included, at both strides."""
    Clock(dut.clk, 10, unit="ns").start()
    rng = np.random.default_rng(4)
    await check(dut, *random_layer(rng, 24, 4, 9, 1), gaps=0.3)
    await check(dut, *random_layer(rng, 24, 4, 9, 2), gaps=0.3)


@cocotb.test()
async def extreme_values(dut):
    """The largest sums of both signs: activations and padding -128 and 127, weights -128 and 127,
    so that a window adds up to 9 x 128 x 128 = 147,456."""
    Clock(dut.clk, 10, unit="ns").start()
    weight = np.full((16, 3, 3), -128, np.int8)
    weight[1::2] = 127                     # odd channels: 127
    weight[8:, 1, 1] = -128                # second group: mixed signs
    x = np.full((16, 3, 4), -128, np.int8)
    x[:, 1] = 127                          # the middle row: 127
    x[::3, 2, ::2] = 127                   # a few mixed pixels in the last row
    await check(dut, depthwise(weight, 1, -128), x)
    await check(dut, depthwise(weight, 2, 127), x)


@cocotb.test()
async def real_layer(dut):
    """The first two output rows of the test model's early depthwise layer, 144 channels at 56 x 56."""
    Clock(dut.clk, 10, unit="ns").start()
    data = np.load(os.environ["LAYER"])
    await check(dut, depthwise(data["weight"], int(data["stride"]), int(data["z_in"])), data["x"], range(2))


def test_depthwise(model, tmp_path):
    net, qlayers, tensors = model
    start = find_block(net.layers, *BLOCKS["early"])
    expand, dw = net.layers[start:start + 2]
    q = qlayers[dw.name]
    layer = tmp_path / "layer.npz"
    np.savez(layer, weight=q.weight, stride=q.stride, z_in=q.z_in, x=tensors[expand.name])
    simulate("depthwise", ["delay.sv", "depthwise.sv"], "tb.test_depthwise", {"LAYER": str(layer)})
