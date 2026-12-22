"""Build an RTL module with Verilator and run cocotb tests on it, from a pytest test."""
from pathlib import Path

from cocotb_tools.runner import get_runner

REPO = Path(__file__).resolve().parents[1]
# Outside the repository: GNU Make, which builds the Verilator model, cannot work in a directory
# whose path contains spaces.
BUILD = Path.home() / ".cache" / "dwpw" / "sim_build"

def simulate(top: str, sources: list[str], test_module: str, env: dict[str, str] | None = None,
             tb_sources: list[str] = (), plusargs: list[str] = (), parameters: dict[str, int] | None = None) -> None:
    """Build module `top` from the given files of rtl/, and of tb/ for models that are only
    simulated, with these values of its parameters, and run the cocotb tests in `test_module` with
    these plusargs. Each set of parameter values is built in a folder of its own.
    A failing cocotb test makes the calling pytest test fail."""
    runner = get_runner("verilator")
    parameters = parameters or {}
    build_dir = BUILD / "_".join([top] + [f"{name}{value}" for name, value in sorted(parameters.items())])
    runner.build(sources=[REPO / "rtl" / s for s in sources] + [REPO / "tb" / s for s in tb_sources],
                 hdl_toplevel=top, build_dir=build_dir, build_args=["-Wall"], timescale=("1ns", "1ps"),
                 parameters=parameters)
    runner.test(test_module=test_module, hdl_toplevel=top, build_dir=build_dir, extra_env=env or {},
                plusargs=list(plusargs))
