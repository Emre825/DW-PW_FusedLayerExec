"""Tests of the systolic array and its accumulators (rtl/systolic_array.sv) against the reference model.

A layer is run the way the controller will run it: one row of pixels at a time, and for each
group of 8 output channels one pass per group of 8 input channels. A pass is the eight words of
its weight tile followed by the row's pixel words. The words come from the image functions of
sw/fusion.py, and the expected sums from sw/reference.py.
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

PIXELS = 56   # accumulator entries in the build: one row of the early block
LATENCY = 16  # cycles from a pixel word to its sums at the output
IDLE = (0, 0, 0, 0, 0, 0)  # in_valid, in_weight, in_data, in_pixel, in_first, in_last

def pointwise(weight: np.ndarray) -> QLayer:
    """A pointwise layer with these int8 weights (cout, cin); the other fields do not affect the sums."""
    cout = len(weight)
    return QLayer("pw", 1, weight, np.zeros(cout, np.int32), np.full(cout, 2**14), np.full(cout, 15), 0, 0)

def words(layer: QLayer, x: np.ndarray, gaps: float = 0.0, seed: int = 0) -> list[tuple]:
    """Input of every cycle that runs `layer` on the int8 tensor x (cin, h, w), one row at a time.
    Before each word, idle cycles follow one another with probability `gaps`."""
    cin, h, w = x.shape
    groups = cin // 8
    tiles = weight_words(layer).reshape(-1, groups, 8)  # [output group][input group][array row]
    pixels = activation_words(x).reshape(h, w, groups)  # [row][pixel][input group]
    rng = random.Random(seed)
    cycles = []

    def send(word):
        while rng.random() < gaps:
            cycles.append(IDLE)
        cycles.append(word)

    for row in range(h):
        for out_group in range(len(tiles)):
            for in_group in range(groups):
                for word in tiles[out_group, in_group]:
                    send((1, 1, int(word), 0, 0, 0))
                for pixel in range(w):
                    send((1, 0, int(pixels[row, pixel, in_group]), pixel, int(in_group == 0),
                          int(in_group == groups - 1)))
    return cycles

async def run(dut, cycles: list[tuple]) -> list[tuple[int, list[int]]]:
    """After a reset, apply one input per cycle and return the cycle and the eight sums of every
    output. The test has started the clock."""
    rng = random.Random(0)
    dut.rst.value = 1
    await ClockCycles(dut.clk, 3)
    outputs = []
    for cycle, word in enumerate(cycles + [IDLE] * (LATENCY + 1)):
        # Inputs are applied at the falling edge and sampled at the next rising edge; an output
        # read at this falling edge comes from the input of cycle `cycle - LATENCY`.
        await FallingEdge(dut.clk)
        dut.rst.value = 0
        if dut.out_valid.value:
            value = dut.out_sums.value.to_unsigned()
            sums = [(value >> 32 * j) & 0xFFFF_FFFF for j in range(8)]
            outputs.append((cycle, [s - 2**32 if s >= 2**31 else s for s in sums]))
        (dut.in_valid.value, dut.in_weight.value,
         dut.in_pixel.value, dut.in_first.value, dut.in_last.value) = word[:2] + word[3:]
        # A word goes to the port of its kind; the other port carries noise.
        noise = rng.getrandbits(64)
        dut.in_tile.value, dut.in_data.value = (word[2], noise) if word[1] else (noise, word[2])
    return outputs

async def check(dut, layer: QLayer, x: np.ndarray, gaps: float = 0.0) -> None:
    """Run `layer` on x and compare every output, and the cycle it appears in, with the reference."""
    cycles = words(layer, x, gaps)
    outputs = await run(dut, cycles)
    # Every pixel of a last pass comes out LATENCY cycles after its word, in input order.
    last = [cycle for cycle, (valid, weight, _, _, _, is_last) in enumerate(cycles) if valid and not weight and is_last]
    assert [cycle for cycle, _ in outputs] == [cycle + LATENCY for cycle in last]
    # The reference's sums in the same order: row, output group, pixel; 8 channels per output.
    sums = accumulate(layer, x)
    cout, h, w = sums.shape
    want = sums.reshape(cout // 8, 8, h, w).transpose(2, 0, 3, 1).reshape(-1, 8)
    assert np.array_equal(np.array([s for _, s in outputs]), want)

def random_layer(rng, cin, cout, h, w):
    return pointwise(rng.integers(-127, 128, (cout, cin), dtype=np.int8)), rng.integers(-128, 128, (cin, h, w), dtype=np.int8)

@cocotb.test()
async def one_pass(dut):
    """Eight input and eight output channels: each pass is both the first and the last of its group."""
    Clock(dut.clk, 10, unit="ns").start()
    await check(dut, *random_layer(np.random.default_rng(0), 8, 8, 2, PIXELS))

@cocotb.test()
async def back_to_back_passes(dut):
    """The early project layer's channels, 144 -> 24: 18 passes for each of 3 output groups, every
    pass right after the previous one, with no idle cycle. A pass of 56 pixels then takes 64 cycles."""
    Clock(dut.clk, 10, unit="ns").start()
    layer, x = random_layer(np.random.default_rng(1), 144, 24, 1, PIXELS)
    assert len(words(layer, x)) == 3 * 18 * (PIXELS + 8)
    await check(dut, layer, x)

@cocotb.test()
async def short_passes(dut):
    """Rows of 7 pixels (the late block's width) and of 1 pixel: the next tile is written while
    the previous pass is still in the array."""
    Clock(dut.clk, 10, unit="ns").start()
    rng = np.random.default_rng(2)
    await check(dut, *random_layer(rng, 32, 16, 3, 7))
    await check(dut, *random_layer(rng, 32, 16, 4, 1))

@cocotb.test()
async def random_gaps(dut):
    """Idle cycles at random between any two words, weight words included."""
    Clock(dut.clk, 10, unit="ns").start()
    await check(dut, *random_layer(np.random.default_rng(3), 144, 24, 1, PIXELS), gaps=0.3)

@cocotb.test()
async def extreme_values(dut):
    """The largest sums of both signs over 144 input channels: activations -128 and 127, weights
    -127 and 127, so a pass adds up to 8 x 128 x 127 = 130,048 in either direction."""
    Clock(dut.clk, 10, unit="ns").start()
    weight = np.full((16, 144), 127, np.int8)
    weight[1::2] = -127                    # odd output channels: -127
    weight[8:, ::2] *= -1                  # second output group: signs alternate by input channel
    x = np.full((144, 2, PIXELS), -128, np.int8)
    x[:, 1] = 127                          # second row: 127
    x[::3, 0, ::2] = 127                   # a few mixed pixels in the first row
    await check(dut, pointwise(weight), x)

@cocotb.test()
async def real_layer(dut):
    """Two rows of the test model's early project layer, 144 -> 24 channels at 56 x 56."""
    Clock(dut.clk, 10, unit="ns").start()
    data = np.load(os.environ["LAYER"])
    await check(dut, pointwise(data["weight"]), data["x"])

def test_systolic_array(model, tmp_path):
    net, qlayers, tensors = model
    start = find_block(net.layers, *BLOCKS["early"])
    depthwise, project = net.layers[start + 1:start + 3]
    layer = tmp_path / "layer.npz"
    np.savez(layer, weight=qlayers[project.name].weight, x=tensors[depthwise.name][:, :2])
    simulate("systolic_array", ["pe.sv", "delay.sv", "accumulators.sv", "systolic_array.sv"],
             "tb.test_systolic_array", {"LAYER": str(layer)})