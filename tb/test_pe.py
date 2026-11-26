"""Test of one processing element (rtl/pe.sv)."""
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

from tb.sim import simulate

CORNERS = (-128, -127, -1, 0, 1, 127)

def int32(v):
    """v wrapped to a signed 32-bit integer."""
    return (v + 2**31) % 2**32 - 2**31

@cocotb.test()
async def pe_matches_model(dut):
    """Random inputs every cycle over the full int8 and int32 ranges, the weight reloaded at random."""
    Clock(dut.clk, 10, unit="ns").start()
    rng = random.Random(0)

    def int8():
        return rng.choice(CORNERS) if rng.random() < 0.3 else rng.randint(-128, 127)

    weight = expected = None
    for cycle in range(3000):
        # Inputs are applied at the falling edge, sampled at the next rising edge, and the
        # results read at the falling edge after it.
        await FallingEdge(dut.clk)
        if expected is not None:
            assert (dut.a_out.value.to_signed(), dut.psum_out.value.to_signed()) == expected, f"cycle {cycle}"
        load = cycle == 0 or rng.random() < 0.2
        w_in, a_in = int8(), int8()
        psum_in = rng.choice((-2**31, 2**31 - 1)) if rng.random() < 0.1 else rng.randint(-2**31, 2**31 - 1)
        dut.w_load.value, dut.w_in.value, dut.a_in.value, dut.psum_in.value = int(load), w_in, a_in, psum_in
        # This cycle still uses the old weight; a load takes effect from the next one.
        expected = None if weight is None else (a_in, int32(psum_in + a_in * weight))
        if load:
            weight = w_in

def test_pe():
    simulate("pe", ["pe.sv"], "tb.test_pe")
