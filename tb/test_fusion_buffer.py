"""Tests of the fusion buffer (rtl/fusion_buffer.sv), built with one bank and with two, for tiles of
one row (banks of 1,024 words) and of seven (7,168 words, not a power of two).

A writer and a reader use the buffer the way the depthwise engine and the systolic array do: the
writer fills tiles, and the reader reads each tile one or more times, both at any addresses and in
any order. Each side goes by its own flag only, and may idle on any cycle, inside a tile or
between tiles; idle cycles carry noise on the addresses and the data. In every cycle the test
compares the two flags with its own count of the full banks, and every word read with the word
written at that address of the same tile.
"""
import os
import random
from collections import Counter

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, Timer

from tb.sim import simulate

WORDS = int(os.environ.get("WORDS", 1024))  # words per bank of the build


def banks() -> int:
    """The bank count of the build."""
    return int(os.environ["BANKS"])


def engine_tile(rng, w: int, g: int, g_out: int) -> tuple[dict[int, int], list[int], list[int]]:
    """A depthwise output row of w pixels and g channel groups: its words by address, the addresses
    in the order of the writes, and in the order of the reads. Word p * g + c holds group c of
    pixel p. The row is written in the depthwise engine's order (group by group, pixel by pixel)
    and read in the array's (for each of the g_out output groups, group by group, pixel by pixel)."""
    words = {a: rng.getrandbits(64) for a in range(w * g)}
    writes = [p * g + c for c in range(g) for p in range(w)]
    reads = [p * g + c for _ in range(g_out) for c in range(g) for p in range(w)]
    return words, writes, reads


def random_tile(rng, size: int, passes: int) -> tuple[dict[int, int], list[int], list[int]]:
    """`size` words at random addresses, written in a random order and read `passes` times, each
    time in another random order."""
    addresses = rng.sample(range(WORDS), size)
    words = {a: rng.getrandbits(64) for a in addresses}
    reads = [a for _ in range(passes) for a in rng.sample(addresses, size)]
    return words, rng.sample(addresses, size), reads


def side(tiles: list[list[dict]], done: str, gaps: float, idle, rng):
    """One side of the buffer. `tiles` holds, for each tile, the inputs of the cycles that use it,
    and idle() makes those of a cycle that does not; `done` names the side's hand-off input.
    Sent the side's flag in each cycle, the generator yields the cycle's inputs, and None once
    every tile is handed over. A tile starts only in a cycle in which the flag is high. Before each
    of its cycles, idle cycles follow one another with probability `gaps`, and the hand-off comes
    in its last cycle or, with that probability, after more idle cycles."""
    ready = yield
    for steps in tiles:
        while not ready or rng.random() < gaps:
            ready = yield idle()
        for i, step in enumerate(steps):
            while i and rng.random() < gaps:
                ready = yield idle()
            late = i == len(steps) - 1 and rng.random() < gaps
            ready = yield step | {done: int(i == len(steps) - 1 and not late)}
        if late:
            while rng.random() < gaps:
                ready = yield idle()
            ready = yield idle() | {done: 1}
    while True:
        yield None


async def run(dut, tiles: list[tuple], write_gaps: float, read_gaps: float, rng) -> Counter:
    """After a reset, write and read the tiles, and check every cycle. Return a count of the
    events that the tests look for:
      overlap            a write while the drain side holds a tile
      same_cycle         fill_done and drain_done in the same cycle
      read_after_fill    a tile read in the cycle after its fill_done (the buffer was empty)
      write_after_drain  a write in the cycle after a drain_done (the buffer was full)"""
    def write_idle() -> dict:
        return {"we": 0, "waddr": rng.randrange(WORDS), "wdata": rng.getrandbits(64), "fill_done": 0}

    def read_idle() -> dict:
        return {"raddr": rng.randrange(WORDS), "drain_done": 0, "expect": None}

    fill = side([[{"we": 1, "waddr": a, "wdata": words[a]} for a in writes] for words, writes, _ in tiles],
                "fill_done", write_gaps, write_idle, rng)
    drain = side([[{"raddr": a, "expect": words[a]} for a in reads] for words, _, reads in tiles],
                 "drain_done", read_gaps, read_idle, rng)
    next(fill)
    next(drain)

    def apply(inputs: dict) -> None:
        for name, value in inputs.items():
            if name != "expect":
                getattr(dut, name).value = value

    dut.rst.value = 1
    apply(write_idle() | read_idle())
    await ClockCycles(dut.clk, 3)
    full = 0          # banks holding a complete tile, by the test's count
    expect = None     # the word that rdata must hold, read in the previous cycle
    events, previous = Counter(), {}
    for cycle in range(10**7):
        # Inputs are applied at the falling edge and sampled at the next rising edge.
        await FallingEdge(dut.clk)
        dut.rst.value = 0
        flags = int(dut.fill_ready.value), int(dut.drain_ready.value)
        assert flags == (int(full < banks()), int(full > 0)), \
            f"cycle {cycle}: (fill_ready, drain_ready) = {flags} with {full} full banks"
        w, r = fill.send(flags[0]), drain.send(flags[1])
        done = w is None and r is None
        w, r = w or write_idle(), r or read_idle()
        apply(w | r)
        # The word read in the previous cycle must not depend on this cycle's address.
        await Timer(1, unit="ns")
        if expect is not None:
            got = dut.rdata.value.to_unsigned()
            assert got == expect, f"cycle {cycle}: read {got:016x}, want {expect:016x}"
        if done:
            return events
        events["overlap"] += w["we"] and full > 0
        events["same_cycle"] += w["fill_done"] and r["drain_done"]
        events["read_after_fill"] += r["expect"] is not None and previous.get("filled_empty", False)
        events["write_after_drain"] += w["we"] and previous.get("drained_full", False)
        previous = {"filled_empty": w["fill_done"] and full == 0, "drained_full": r["drain_done"] and full == banks()}
        full += w["fill_done"] - r["drain_done"]
        expect = r["expect"]
    raise AssertionError("the run does not end")


@cocotb.test()
async def engine_orders(dut):
    """Rows of the early and of the late block (56 pixels x 18 groups, read for 3 output groups;
    7 pixels x 120 groups, read for 40), written in the depthwise engine's order and read in the
    array's, with no idle cycle. The reader takes longer, so the writer waits for every bank and
    writes in the cycle after it is freed; the first row is read in the cycle after its fill_done."""
    Clock(dut.clk, 10, unit="ns").start()
    rng = random.Random(0)
    for shape in ((56, 18, 3), (7, 120, 40)):
        events = await run(dut, [engine_tile(rng, *shape) for _ in range(3)], 0, 0, rng)
        assert events["write_after_drain"] and events["read_after_fill"]
        assert bool(events["overlap"]) == (banks() == 2)


@cocotb.test()
async def reader_faster(dut):
    """Short tiles written with idle cycles and read once without: the reader waits for every tile
    and reads it in the cycle after its fill_done."""
    Clock(dut.clk, 10, unit="ns").start()
    rng = random.Random(1)
    events = await run(dut, [random_tile(rng, rng.randint(1, 64), 1) for _ in range(20)], 0.5, 0, rng)
    assert events["read_after_fill"] >= 10
    assert bool(events["overlap"]) == (banks() == 2)


@cocotb.test()
async def same_speed(dut):
    """Tiles of 64 words, written and read once, both without idle cycles. With two banks, the
    writer hands over each tile in the cycle in which the reader frees the previous one."""
    Clock(dut.clk, 10, unit="ns").start()
    rng = random.Random(2)
    events = await run(dut, [random_tile(rng, 64, 1) for _ in range(8)], 0, 0, rng)
    assert events["same_cycle"] == (7 if banks() == 2 else 0)


@cocotb.test()
async def random_gaps(dut):
    """Idle cycles at random on both sides; tiles of 1 word to a full bank at random addresses,
    each read one to three times."""
    Clock(dut.clk, 10, unit="ns").start()
    rng = random.Random(3)
    sizes = [1, WORDS, 1] + [rng.randint(1, WORDS) for _ in range(12)]
    events = await run(dut, [random_tile(rng, n, rng.randint(1, 3)) for n in sizes], 0.3, 0.3, rng)
    assert bool(events["overlap"]) == (banks() == 2)


@pytest.mark.parametrize("words", (1024, 7168))
@pytest.mark.parametrize("bank_count", (1, 2))
def test_fusion_buffer(bank_count, words):
    simulate("fusion_buffer", ["ram.sv", "fusion_buffer.sv"], "tb.test_fusion_buffer",
             {"BANKS": str(bank_count), "WORDS": str(words)}, parameters={"BANKS": bank_count, "WORDS": words})
