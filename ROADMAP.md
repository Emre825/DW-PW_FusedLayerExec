# Roadmap

Fusing depthwise and pointwise convolutions in hardware: a term project for *Architectures for Deep Learning Acceleration*, Fall 2026.

## Project in brief

The project asks how much off-chip memory traffic hardware fusion of depthwise and pointwise convolutions can remove in depthwise-separable CNNs, and what it costs in on-chip memory and logic. It has two halves:

- **Software.** A fusion pass in Python captures a PyTorch model, folds batch normalization, quantizes to int8, decides which layers to fuse, and emits job descriptors and weight images. An analytical model predicts traffic and buffer sizes and selects fusion groups under a BRAM budget.
- **Hardware.** An accelerator in SystemVerilog with an 8×8 systolic array for pointwise layers, a depthwise engine, and a fusion buffer between them. It runs a depthwise→pointwise pair either fused (the intermediate stays on chip) or unfused (a round trip through DRAM).

The main workload is MobileNetV2 and the target device is a Xilinx Zynq-7020 (XC7Z020). The design is verified in simulation and synthesized; running on a physical board is out of scope. The full proposal is kept outside this repository.

## Status

| Step | Title | Phase | Status |
|---|---|---|---|
| 0 | Environment and repo | Setup | Done |
| 1 | Model capture and BN folding | Software foundation | Done |
| 2 | Quantization and integer reference model | Software foundation | Done |
| 3 | Analytical model, first version | Software foundation | Done |
| 4 | Fusion pass back end | Software foundation | Done |
| 5 | PE, 8×8 systolic array, accumulators | Pointwise path | Done |
| 6 | Post-processing unit | Pointwise path | Done |
| 7 | Unfused pointwise layers end to end | Pointwise path | Done |
| 8 | Depthwise engine | Depthwise and fusion | Done |
| 9 | Fusion buffer | Depthwise and fusion | Done |
| 10 | Fused depthwise→pointwise mode | Depthwise and fusion | Done |
| 10.5 | Tile height as an RTL parameter | Depthwise and fusion | Done |
| 11 | Block runs and experiments | Evaluation and report | Done |
| 12 | Vivado synthesis | Evaluation and report | Done |
| 13 | Model validation and whole-network study | Evaluation and report | Done |
| 14 | Report and presentation | Evaluation and report | Next |

## Decisions made

- **Repository layout.** `sw/` holds the fusion pass, quantization, reference model and analytical model; `rtl/` the SystemVerilog; `tb/` the cocotb tests; `syn/` the Vivado scripts; `results/` the experiment outputs. `build/` holds the fusion pass's output and is not committed. Proposals and the final report live outside the repository.
  - *Added on 20 Dec 2026:* `syn/` also keeps the reports of every synthesis pass, one folder per pass (see Step 12).
  - *Added in Step 11:* `experiments/` holds the scripts that write the CSV files of `results/`.
  - *Added in Step 13:* `results/figures/` holds the figures, each as a PDF for the report and as a PNG.
- **Simulation host.** All Python and simulation work runs in Ubuntu 26.04 under WSL2. Vivado runs on Windows.
- **Tool versions.** Python 3.14, Verilator 5.050 built from source, cocotb 2.1.0, PyTorch 2.9.0 (CPU), Vivado 2026.1. The Python packages are pinned in `requirements.txt`.
- **Test flow.** pytest launches the simulations through cocotb's Python runner, so there are no Makefiles. Each file in `tb/` holds the cocotb tests of one module and a pytest test that builds the module and runs them (`tb/sim.py`). Verilator builds go to `~/.cache/dwpw/sim_build` in WSL, because GNU Make cannot build in a path that contains spaces. The untrained test model and its quantization are shared by the software and RTL tests through the root `conftest.py`. SystemVerilog that is only simulated, the DRAM model and testbench tops, lives in `tb/` next to the tests that use it.
  - *Added in Step 9:* `simulate` in `tb/sim.py` also takes values for the top module's parameters and builds each set of values in a folder of its own, so that the fusion buffer and the accelerator are tested with one bank and with two.
- **Quantization scheme.** Weights are int8, symmetric, per output channel. Activations are int8, asymmetric (with a zero-point), per tensor. The input zero-point is folded into the bias, so every MAC stays int8 × int8, and depthwise padding uses the zero-point value. Asymmetric activations let ReLU6 outputs use the full 8-bit range at almost no hardware cost.
- **Integer arithmetic.** `sw/reference.py` is the contract that the RTL must match bit for bit. For each output value: sum the int8 × int8 products, add the int32 bias (the result fits in 32 bits), multiply by a per-channel multiplier below 2^15, shift right by a per-channel amount with ties rounded up, add the output zero-point, and saturate to int8. ReLU6 needs no logic of its own: a ReLU6 output has zero-point −128 and a range of at most 6, so the saturation performs it. A residual layer rescales the skip tensor with one multiplier and shift and adds it before the saturation. The stem convolution and the classifier stay in float.
- **Calibration data.** 100 training images from Imagenette (320 px version), a public 10-class subset of ImageNet. The dataset lives in a `data/` folder next to the repository, not inside it; `python -m sw.quantize` downloads it there on first use (about 340 MB). Accuracy studies are out of scope; the images only set the activation ranges.
- **Analytical model.** `sw/analytical.py` counts int8 activations and weights at one byte each, and one 8-byte parameter record (bias, requantization multiplier and shift) per output channel, kept on chip or re-fetched together with the weights. A group is a run of consecutive layers executed one full-width row tile at a time. Line buffers keep the overlapping rows, so no input is read twice. A group's weights are either kept on chip and read once, or re-fetched for every tile. Group selection has three settings: single layers only, depthwise→pointwise pairs as the RTL supports, or any run of layers. Memory budgets are counted in BRAM36 blocks of 4,096 bytes, of which the XC7Z020 has 140.
  - *Added in Step 13:* a fourth setting, whole blocks: pairs, and a pair together with the expand layer before it. Why: "any run of layers" also fuses across blocks, so it does not show what fusing the whole inverted residual block brings.
- **RTL sizing.** The tile height is one row (T = 1): with the weights on chip, traffic does not depend on T, and the buffers grow with it. The buffers are sized for the largest of the three blocks run in RTL (56×56, 14×14 and 7×7): a three-row depthwise line buffer of 24,192 bytes, one row of the skip tensor (1,344 bytes), two fusion-buffer banks of 8,192 bytes each, an output buffer of 8,192 bytes, accumulators for 56 pixels × 8 channels in int32 (1,792 bytes), a weight buffer of 307,200 bytes for the 7×7 block's pointwise layer, which alone is 75 BRAM36 blocks, and a separate weight memory of 8,640 bytes in the depthwise engine for the same block's depthwise layer (3 BRAM36 blocks). In a fused job both engines read their weights at the same time, so they do not share one memory. The two layers' parameter records (2,560 and 7,680 bytes) are not in block RAM but in parameter buffers of distributed RAM (see "Parameter buffers"). All depths are RTL parameters, so Step 11 can sweep the tile height.
  - *Added in Step 7:* an input row buffer of 8,192 bytes (2 BRAM36) for pointwise jobs. The array reads each input row once per output group, up to 40 times in the 7×7 block's project layer, so the row must stay on chip. Step 8 decides whether the depthwise line buffer is the same memory, grown to three rows. The skip row is LUTRAM, read in the cycle of its address like the parameter buffers.
  - *Decided in Step 8:* the depthwise line buffer is that input row buffer, grown to three slots of 1,024 words (6 BRAM36, 24,576 bytes). A pointwise job's input row goes to slot 0, and a depthwise job's input row i to slot i mod 3. Why: the engines never need the memory at the same time. An unfused job runs one engine, and in a fused job the array reads the fusion buffer. A separate line buffer would leave a slot idle in every job and cost 2 BRAM36 more.
  - *Corrected on 30 Dec 2026:* deeper buffers alone do not let Step 11 sweep the tile height, because the controller always runs one row per step. Step 10.5 makes the tile height a parameter.
  - *Changed in Step 10.5:* the tile height is the parameter `TILE_ROWS`, 1 by default, so the sizes above are still those of the default design. `PIXELS`, `ROW_WORDS` and `SKIP_WORDS` still describe one row of the widest block, and the accelerator multiplies them by the tile height. At T = 7: three line buffer slots of 3 rows (73,728 bytes, 18 BRAM36), two fusion-buffer banks of 57,344 bytes (27 BRAM36 for both), an output buffer of 57,344 bytes (13.5 BRAM36), and, in LUTRAM, 7 rows of the skip tensor (9,408 bytes) and accumulators for 392 pixels (12,544 bytes).
- **Fusion pass output.** `python -m sw.fusion` writes one folder per block to `build/`: the weight image, the parameter image, the block's input, the expected output of each layer, and the unfused and fused job lists. Everything in DRAM is a 64-bit word and addresses count words; the docstring of `sw/fusion.py` is the reference for the formats. An activation word holds 8 channels of one pixel, ordered by row, pixel and channel group. Pointwise weights are 8×8 tiles in the array's loop order (output group, then input group), one word per array row. Depthwise weights are nine words per group of 8 channels, one per tap. Each output channel has one parameter word: int32 bias, 16-bit multiplier, 8-bit shift. A job descriptor is five words and goes to the controller's job queue, not through DRAM; it has no activation field, because the saturation performs ReLU6. Each image file starts with its DRAM address, so `$readmemh` places it. The tensors come from the first Imagenette validation image.
- **Systolic array.** `rtl/systolic_array.sv` takes one stream of 64-bit words in the formats above: a pass is the eight weight words of a tile (rows 0 to 7) followed by the pixel words that use it, each pixel word carrying its accumulator entry and whether its pass is the first or last of the output group. A pass of n pixels takes n + 8 cycles, the next pass may follow at once, and idle cycles may come anywhere. A weight word waits 7 cycles before it is written, so row k changes just after the previous pass's last pixel has left it; the array never drains between passes, and the weights are not double-buffered. A pixel's sums are added into the accumulators 15 cycles after its word, and the finished sums of a last pass come out 16 cycles after it, all eight output channels in one cycle, without bias (added in Step 6). Partial sums are 32 bits inside the array, the streams carry only a valid signal with no backpressure, and the array size is fixed at 8×8; the accumulator depth is a parameter (56 entries). The accumulator memory is read combinationally, so a pixel is read, added and written back in one cycle.
  - *Changed in Step 10.5:* weight words and pixel words have a port each, `in_tile` and `in_data`; the order of the stream and the cycles are unchanged. Why: the pixels reach the first PE in the cycle they arrive, and the weights' bank multiplexer sat in that path for no reason, as a word is never both.
- **Post-processing unit.** `rtl/postprocess.sv` turns the eight int32 sums of a pixel into one activation word, in 8 lanes, one per output channel of the group. It performs the bias addition, requantization, residual addition and saturation of `sw.reference.postprocess`, in a 4-stage pipeline with a valid signal and no backpressure, like the array.
  - *Parameter records come in with every set of sums.* Each set of eight sums arrives together with the eight parameter words of its output channels, and the unit stores no records of its own. Why: the output group can then change on any cycle. If the unit held one group's records in registers, the next group's sums would enter while the previous group's were still in the pipeline, and with one pass per output group the two groups' outputs are only 9 cycles apart: it would need a second set of records and a switch in exactly the right cycle. A record field travels with its sums only until its stage has used it, which costs about 225 flip-flops in all, fewer than the ~860 of two stored record sets. Supplying each group's records in the right cycle becomes Step 7's job (see "Parameter buffers").
  - *Job constants are held for a whole job.* The output zero-point, the residual flag and the skip tensor's zero-point, multiplier and shift are plain inputs that stay constant during a job. Why: they change only between jobs, when the pipeline is empty.
  - *Widths cover the reference model's full ranges:* a 32-bit bias addition, a 32 × 15-bit product, the rounding constant in 48 bits, and shifts from 1 to 47. Why: any legal parameters give bit-exact results. The real model uses shifts 18 to 31 only, so Step 12 may narrow the shifters if timing or area need it.
  - *One module for both engines.* The depthwise engine (Step 8) uses a second instance with the residual input tied to 0. Why: the arithmetic is the same, and a depthwise layer never has a residual (the fusion pass asserts it), so synthesis removes that instance's skip path.
- **Depthwise engine.** `rtl/depthwise.sv` takes one stream of 64-bit words, like the array. A pass computes one output row of one group of 8 channels: the group's 9 tap words, then the window's columns from left to right. A column is three words, from the top, middle and bottom input rows, which the three line buffer slots supply in one cycle at the same address. Each column enters a 3×3 window of registers. A column that completes an output's window (every column after the first at stride 1, every second one at stride 2) produces the 8 sums of one output pixel, 4 cycles later. A pass over W columns takes 9 + W cycles, plus one for a padding column at the right when the last output needs it. The next pass may follow at once.
  - *Padding is the input zero-point,* as the reference model pads. Each pass starts with a padding column at the left already in the window, which costs no cycle. Flags mark the padding column at the right and the padding rows above and below the image, and the engine puts the zero-point in their place.
  - *Each pass loads its taps, in 9 cycles.* Why: it is the simplest schedule, like the array's tiles. It costs cycles only in unfused depthwise jobs, because in fused mode the array is the slower engine (see "Future work" for preloaded taps).
  - *Changed in Step 10.5:* a pass computes one group's rows of a whole tile, so the taps are loaded once per group and tile. The engine itself is unchanged.
  - *The 72 products are in DSP slices* (`use_dsp` on the product registers), and the additions are in LUTs: two levels of three-input adders per lane. Why: DSP slices for the MACs, as for the PEs. The attribute sits on the products only, because on the whole module it would also put the 64 adders in DSP slices, more than the device has left.
  - *It has its own post-processing unit and parameter buffer:* a second instance of `postprocess.sv`, with the skip path tied off and the output zero-point `z_dw`, and a second instance of `rtl/param_buffer.sv`. Why: in fused mode (Step 10) both engines produce sums in the same cycles. The controller also gives it its own pair of output counters, like the array's.
  - *In an unfused depthwise job, the output row goes through the output buffer of Step 7.* The two post-processing units share that buffer through a multiplexer, and they share the write engine. Whether this path stays after Step 10 is the open question in Step 9.
  - *Changed in Step 9:* the depthwise engine's output rows now always go into the fusion buffer, and in an unfused depthwise job the write engine reads them from there (option A of Step 9's open question). The output buffer is written by the array's post-processing unit alone, and the multiplexer moved from its write port to the write engine's read data.
- **Fusion buffer.** `rtl/fusion_buffer.sv` holds the depthwise engine's output rows on their way to the array (fused jobs, from Step 10) or to the write engine (unfused depthwise jobs). It has `FUSION_BANKS` banks, 1 or 2 (a parameter of the accelerator, 2 by default), of `ROW_WORDS` words, one row per bank. The bank count is fixed when the design is built; the one-versus-two-banks experiment builds it twice.
  - *A bank goes from the fill side to the drain side and back, one tile at a time, like the entries of a FIFO of tiles.* While `fill_ready` is high, the fill side may write its bank at any address; `fill_done` hands the bank over. While `drain_ready` is high, the drain side may read its bank at any address, any number of times; `drain_done` frees it. The flags come from a count of the full banks, so each side waits when the other is behind. With one bank the two sides take turns; with two, the fill side may be one tile ahead. Why: two banks let the depthwise engine compute the next row while the array still reads the current one, which it does once per output group (3, 8 and 40 times in the three blocks), so the whole row must stay in its bank until the last pass.
  - *The hand-off is per tile, with no backpressure on words.* Why: the engines' pipelines cannot stop in the middle of a row, so the controller checks the flag before it starts a row, and the row's words then come without a pause. In simulation, a write or `fill_done` without `fill_ready`, or a `drain_done` without `drain_ready`, stops the run.
  - *The addresses come from the controller's existing counters, and the buffer knows nothing of rows, pixels or groups.* A bank holds a row in the order of the memory images (pixel, then group), like a line buffer slot, so the depthwise engine's output counter (word p × G + g) is the write address, and in fused jobs the array feeder's read address will serve unchanged. Why: a second address generator in the buffer would have to stay in step with the feeder's passes and weight tiles. For taller tiles only the depth of a bank changes.
  - *The banks are one memory, with the bank in the top address bit* (2,048 words for two banks, 4 BRAM36). Its read is registered, like a line buffer slot's, so the array's input timing will not change when it reads the fusion buffer. Why: the write port and the read port each address their own bank, and no multiplexer picks the bank of a read.
  - *Changed in Step 10.5:* each bank is a memory of its own, and a multiplexer picks the bank of a read. Why: the bank in the top address bit only works for banks of 2^n words. At T = 7 a bank has 7,168 words, so bank 1 would start at word 8,192 and run past the end of the memory.
  - *The controller hands the banks over in depthwise jobs:* `fill_done` with the row's last output word, `drain_done` when the write engine has stored the row. The phases of a job never overlap, so a bank is always free when a row starts and full when its store starts: the controller does not wait for the flags, and the cycles of a depthwise job are those of Step 8.
  - *Added in Step 10, fused jobs:* `fill_done` comes with the row's last output word, as in depthwise jobs, and `drain_done` with the array's last read of the row, in its last output group. Why: that is the earliest cycle in which the bank can be written again, so the one-bank design is not held back more than it must be. The depthwise feeder starts a row only while `fill_ready` is high, which makes it wait only in fused jobs with one bank. The array does not check `drain_ready`, because the schedule completes a row before the step that reads it (see "Fused jobs" below); a check in the simulation stops the run if that ever fails.
  - *Changed in Step 10.5:* wherever this section says row, a bank now holds a tile of T rows, handed over with the tile's last word.
  - *Added in Step 12:* `FUSION_BANKS` = 0 builds an accelerator without the fusion buffer and the fused mode, to measure what fusion costs. The depthwise engine's output goes to the output buffer, as in Step 8, through a multiplexer on its write port; the one on the write engine's read data goes away. The default stays two banks.
- **Parameter buffers.** Planned for Step 7. Each engine keeps its layer's parameter records in a buffer of its own, one row of 8 records per output group, and reads a whole row at once. The output group number travels with each pixel word through the array's control delay line, like the accumulator entry, and addresses the buffer, so a group's records come out in the same cycle as its sums. The skip word reaches the post-processing unit the same way, from the skip buffer, addressed by the pixel and the output group. The parameter buffers are distributed RAM (LUTRAM), not block RAM. Why: a row is 8 records wide, but a buffer is shallow (40 rows for the 7×7 block's 320 pointwise channels, 120 for its 960 depthwise channels). Block RAM ports are at most 72 bits wide, so the width alone would take at least 6 nearly empty BRAM36 blocks per buffer, whereas LUTRAM holds both buffers in roughly 1,300 LUTs, about 2.5% of the device. LUTRAM is also read combinationally, so the group number that arrives with the sums can address it in the same cycle. The analytical model still counts the records as block RAM, which is conservative.
  - *Changed in Step 7:* the output group and pixel no longer travel through the array's delay line; counters in the controller supply them (see the note at the start of Step 7).
  - *Corrected in Step 7:* the pointwise parameter buffer needs 120 rows, not 40. The 7×7 block's expand layer (160→960) also runs on the array, as a job of its own in both the fused and the unfused job lists, so it needs 960 / 8 = 120 rows as well. This roughly doubles that buffer's LUTs.
  - *Added in Step 8:* the buffer is a module, `rtl/param_buffer.sv`, with one instance per engine.
- **Controller and memory interface.** `rtl/controller.sv` runs pointwise jobs; Steps 8 and 10 add depthwise and fused jobs. `rtl/accelerator.sv` holds it with the buffers, the array and the post-processing unit, and is the synthesis top.
  - *Job port:* a descriptor is five 64-bit words on a valid/ready port, accepted while the accelerator is idle, so the next job's first word waits at the port: a job queue of depth one. Why: the testbench issues jobs one at a time, and a deeper queue would only save the 5 cycles of a descriptor.
  - *Memory interface:* valid/ready, not AXI, in 64-bit words, with a read channel and a write channel. A read request carries a 2-bit stream tag (weights, parameters, input or skip), and the responses come back in the order of the requests. Why: separate channels let a fused job (Step 10) read input rows while it writes output rows, with no arbitration; the tag lets the DRAM model count bytes by kind, as the analytical model splits them.
  - *Schedule:* the weights and parameters are loaded once per job; then, for every row, the input row (and in residual jobs the skip row) is loaded, the row is computed, and the output row is stored, each phase after the previous one. Why: single-banked buffers, as the analytical model counts them, and the simplest correct schedule; it costs cycles, not bytes (see "Future work"). During compute the array gets a word in every cycle. The controller's header gives the cycles of a job as a formula, which the tests check.
  - *Engines:* one read engine serves the four read streams, since the phases never overlap. The write engine (`rtl/dram_writer.sv`) holds up to two words, the one on the write port and a skid slot. Why: the output buffer is block RAM, so the next word is already on its way when the memory refuses the current one; the slot keeps it, and the writer still sends a word in every cycle in which the memory is ready.
  - *Buffers:* the weights, the input row and the output row are block RAM (`rtl/ram.sv`, read one cycle after the address); the parameter buffer and the skip row are LUTRAM. A read response is written at its index in its transfer, so the parameter records, which come in channel order, land in their row and lane without further addressing.
  - *Depthwise jobs (Step 8)* use the same states and the same read engine, with the depthwise layer's counts. Before each output row, one transfer loads the input rows of the window that are not loaded yet: two before the first row, then one per row and none before the last at stride 1, and two per row at stride 2 (one before a last row with bottom padding). So every input row is read once, as the analytical model counts it. The next row's load is planned in registers during the current row, so no arithmetic sits between the state machine and the read engine. The controller's header gives the cycle formula of a depthwise job, which the tests check.
  - *Fused jobs (Step 10)* use the same state machine, with one step more than output rows: step k computes depthwise row k and, at the same time, pointwise row k − 1, which the array reads from the fusion buffer. A step loads the new input rows of its depthwise row, then the skip row of its pointwise row in residual jobs, computes, and stores its pointwise row. The first step has no pointwise row and the last one no depthwise row. A step's compute phase ends when both engines have finished.
    - *Only the two engines overlap; loads and stores stay phases of their own.* Why: it keeps the schedule of Step 7 with one read engine and no arbiter, the cycles keep a closed formula, and the difference between one bank and two is exactly the depthwise compute time that the array hides. Overlapping transfers with compute stays in "Future work", so the parallel use of the read and write channels named under "Memory interface" is not made yet.
    - *The weights and parameters of the two layers are four transfers, one per buffer,* with two more states (the depthwise ones, which depthwise jobs use too). Why: a response's index in its transfer then stays its place in the buffer. One transfer for both layers would save 64 cycles per job, but the index would need an offset.
    - *Strides 1 and 2 both work.* The array's row is as wide as the depthwise output, not as the job's input. Why: the analytical model's group selection also fuses stride-2 pairs.
  - *Tiles (Step 10.5):* wherever the schedules above say row, a step now covers a tile of T output rows, the last one of an image being shorter if need be. The next tile is planned in registers during the current one, one operation per stage: its rows, the input rows to load, then the word and pixel counts.
    - *The line buffer is a ring:* input row i goes to slot i mod 3, and each slot takes its rows in turn, ⌈(T + 2) / 3⌉ of them. Why: the three rows of any window are then in three different slots, so they can be read in one cycle.
- **DRAM model and accelerator tests.** `tb/dram.sv` is 2 MiB of 64-bit words with a read latency of 32 cycles (a parameter), optional random stalls on both ports, and byte counters for each read stream and for writes. It loads the images of the fusion pass with `$readmemh`, holds a poison value in every other word, so that an output never written cannot match, and dumps its content with `$writememh` for the test to compare. Why a SystemVerilog model rather than a Python one: Python would run in every cycle, and the six pointwise layers of the three blocks take about 1.6 M cycles. Each check has an independent source: outputs come from the reference model, bytes from the analytical model's traffic of each layer, cycles from the controller's formula.

## Steps

### Phase 0: Setup

#### Step 0. Environment and repo (done)

- **What:** a repository where pytest runs the Python side and a cocotb + Verilator simulation passes.
- **How:** the commands below reproduce the environment in Ubuntu 26.04 under WSL2.
- **Done when:** torch.fx traces MobileNetV2, and a cocotb test on a small SystemVerilog module passes under Verilator. Both were checked on 14 Nov 2026. Vivado is installed separately on Windows and is first used for the early synthesis pass after Step 7; its Zynq-7000 device support still has to be added before then. (Added on 20 Dec 2026: Vivado now lists the XC7Z020 parts.)

```bash
# System packages
sudo apt update
sudo apt install -y build-essential python3-venv python3-dev \
    autoconf flex bison help2man libfl-dev

# Verilator 5.050 from source, installed to ~/.local (no sudo)
git clone https://github.com/verilator/verilator.git ~/src/verilator
cd ~/src/verilator && git checkout v5.050
autoconf && ./configure --prefix="$HOME/.local"
make -j12 && make install
# Open a new terminal afterwards so ~/.local/bin is on the PATH.

# Python environment, kept outside the repository
python3 -m venv ~/.venvs/dwpw
source ~/.venvs/dwpw/bin/activate
pip install -r requirements.txt
```

### Phase 1: Software foundation

#### Step 1. Model capture and BN folding

- **What:** a folded MobileNetV2 graph and a layer table (type, shapes, stride, channels, activation, residual).
- **How:** trace the torchvision model with torch.fx, run shape propagation, and fold each batch normalization into the preceding convolution.
- **Done when:** the folded model's float output matches the original on random input, and the layer table lists every convolution.

#### Step 2. Quantization and integer reference model

- **What:** the bit-exact arithmetic contract that the RTL must match.
- **How:** apply the quantization scheme above, with int32 biases and requantization by a per-channel multiplier and shift under one fixed rounding rule. Define ReLU6 and the residual addition in integer arithmetic. Write the reference model in numpy using integer operations only.
- **Done when:** the reference model runs MobileNetV2's depthwise and pointwise layers, and its top-1 agreement with the float model has been checked on a few held-out images. Checked on 16 Nov 2026 with `python -m sw.quantize`: the two models agree on 90 of 100 held-out validation images.

#### Step 3. Analytical model, first version

- **What:** off-chip traffic and on-chip buffer size per layer and per fusion group as a function of tile height, plus group selection under a memory budget.
- **How:** a Python script over the Step 1 layer table, with the group selection as a dynamic program. Run it on MobileNetV2 and ResNet-18.
- **Done when:** unit tests reproduce the proposal's worked example for activation traffic (56×56 block, 24→144→24 channels: 1,956,864 bytes unfused, 1,053,696 with the pair fused, 150,528 with the whole block fused), and the tile height and buffer sizes for the RTL are chosen. Checked on 16 Nov 2026 with `python -m sw.analytical`: the tests reproduce the three numbers, and with every depthwise→pointwise pair fused the model predicts that MobileNetV2's activation traffic falls from 13.66 MB to 9.06 MB.

#### Step 4. Fusion pass back end

- **What:** pattern matching, job descriptors, weight images and expected outputs.
- **How:** match depthwise→pointwise pairs, conv–ReLU6 chains and residual additions. Define the job descriptor as a Python dataclass packed to hex. Lay out the weight images in the array's 8×8 tile order. All MobileNetV2 depthwise and pointwise channel counts are multiples of 8, so the pass asserts this instead of padding.
- **Done when:** descriptors, weight images, input images and expected outputs are emitted for an early, a middle and a late MobileNetV2 block. Checked on 16 Nov 2026 with `python -m sw.fusion`: each block gets three unfused jobs and two fused ones (the expand layer, then the depthwise→pointwise pair), and the image sizes equal the analytical model's traffic.

### Phase 2: Pointwise path

#### Step 5. PE, 8×8 systolic array, accumulators

- **What:** the weight-stationary array with skew and de-skew registers, and the int32 accumulator memory.
- **How:** SystemVerilog, with cocotb tests against the reference model's sums (`sw.reference.accumulate`), the input words built by the Step 4 image functions.
- **Done when:** the tests pass for multi-pass accumulation, back-to-back pixel streams and weight reload. Checked on 26 Nov 2026 with `python -m pytest tb`, which also checks the cycle of every output: the PE on random and extreme values; the array on 144→24 channels (18 passes for each of 3 output groups) with no idle cycle, with random idle cycles, with rows of 7 and of 1 pixel, with the largest sums of both signs, and on two rows of the test model's early project layer.

#### Step 6. Post-processing unit

- **What:** bias, requantization, residual addition, saturation to int8 (which also performs ReLU6).
- **How:** a small pipeline tested against the Step 2 reference functions.
- **Done when:** random and corner-case inputs (saturation, negative rounding) match the reference bit for bit. Checked on 13 Dec 2026 with `python -m pytest tb`, which also checks the cycle of every output: random parameters and sums over the reference model's full ranges with new parameters on every cycle, residual jobs with skip shifts from 1 to 47, random idle cycles, rounding ties of both signs in both paths, the widest values and the edges of the int8 range, and two rows of the test model's early depthwise (ReLU6) and project (residual) layers. Jobs without a residual carry noise on the skip inputs, which the unit must ignore.

#### Step 7. Unfused pointwise layers end to end

- **Change of plan (20 Dec 2026):** the output group and pixel of each set of sums no longer travel through the systolic array's control delay line, as "Parameter buffers" above planned. The array's outputs come out in the order of its last passes (output group by output group, pixel by pixel), so two counters in the controller follow that order: one at the array's output selects the parameter row and the skip word that go with each set of sums, the other at the post-processing unit's output gives each word's place in the output buffer. Why: `systolic_array.sv` and its tests stay as verified, the skip and output addresses (pixel × output groups + group) are stepped by a counter instead of computed by a multiplier, and the counter knows the next address a cycle early. The area saved, about 100 flip-flops of delay line, is negligible.
- **What:** the controller FSM, address generators, input, weight, parameter, skip and output buffers, and a DRAM model with byte counters.
- **How:** a simple valid/ready memory interface, not AXI. The testbench loads the Step 4 images and descriptors.
- **Done when (milestone M1, the minimum deliverable):** real MobileNetV2 pointwise layers are bit-exact against the reference model, and the byte counters match the analytical model. Checked on 20 Dec 2026 with `python -m pytest tb`:
  - The expand and project layers of the early, middle and late blocks, of both the untrained test model and the pretrained model (`build/`), are bit-exact against the reference model.
  - For each job, the bytes the DRAM model counted for weights, parameters, input, skip and output equal the analytical model's traffic of that layer.
  - Without stalls, each job takes exactly the cycles of the controller's formula: from 133,538 (the middle block's expand layer) to 551,009 (the late block's project layer). The array computes in 42–64% of a job's cycles.
  - The same jobs, back to back with both DRAM ports refusing 30% of the requests, are bit-exact with the same byte counts. Two small layers cover a single channel group and rows of one pixel.
  - Of 12 bugs planted one at a time in the new RTL, the tests caught 11. The twelfth cannot change any result: it takes the parameter row 4 cycles late, but two output groups' sums are always at least 9 cycles apart.

### Phase 3: Depthwise and fusion

#### Step 8. Depthwise engine

- **What:** a three-row line buffer, 8 lanes of 9 MACs, its own post-processing unit (a second instance of Step 6's, without the residual path), stride 1 and 2.
- **How:** unit tests first, then an unfused depthwise job run through the controller to DRAM.
- **Done when:** the unfused depthwise job is bit-exact against the reference model. Checked on 20 Dec 2026 with `python -m pytest`:
  - `tb/test_depthwise.py` checks the engine alone against `sw.reference.accumulate`, including the cycle of every output. The cases: stride 1 and 2, odd and even sizes, images of 1×1 to 2×2 pixels, the early block's 144 channels on rows of 56 pixels with every pass right after the previous one, random idle cycles, the largest sums of both signs, and two rows of the test model's early depthwise layer. The words that must become padding carry noise.
  - The depthwise layers of the early, middle and late blocks are bit-exact, for both the test model and the pretrained model (`build/`), and so are two stride-2 layers of the test model (56×56 → 28×28 with 144 channels, 14×14 → 7×7 with 576). Their byte counts equal the analytical model's traffic, and their cycles the controller's formula: 182,170 (early), 36,394 (middle) and 28,413 (late). The engine is fed in 36–50% of a job's cycles; the rest goes to loading and storing rows, one phase after the other.
  - Eight small random layers, of one or two groups, cover both strides with odd and even sizes, single rows and single columns.
  - Each block also runs unfused, its three jobs back to back, with both DRAM ports refusing 30% of the requests. The DRAM holds only the weights, the parameters and the block's input; each layer reads what the previous one wrote. All three outputs are bit-exact, with the traffic of the unfused plan. The pointwise tests of Step 7 are unchanged and pass: 74 tests in all.
  - Of 13 bugs planted one at a time in the new RTL, the tests caught all 13. One of them, a padding column in every pass, leaves the outputs right and only the cycle count checks catch it.
- **Then:** a synthesis pass, reports in `syn/after_step08/` (see Step 12).
- **Stride-2 test data (decided on 20 Dec 2026):** the three blocks run in RTL all have stride-1 depthwise layers. Stride 2 is tested on the untrained test model's real stride-2 depthwise layers that fit the buffers (56×56 → 28×28 with 144 channels, 14×14 → 7×7 with 576), and on small random layers. `sw/` stays unchanged.
  - *Kept in mind:* add the stride-2 blocks (24→144→32, 32→192→64, 96→576→160) to `sw.fusion.BLOCKS`. Then `python -m sw.fusion` would also write them to `build/`, and the pretrained-model tests could cover stride 2 too. It changes what the fusion pass writes, so it is left for later.

#### Step 9. Fusion buffer

- **Change of plan (22 Dec 2026):** the write and read address generators of "What" below are not new logic in the fusion buffer: the controller's existing counters supply the addresses (see "Fusion buffer" in "Decisions made"). Of the mode select, Step 9 builds the path to DRAM, through which every unfused depthwise row now goes (option A of the open question below); the path to the array comes with the fused mode in Step 10.
- **What:** banks of T rows × W pixels × C channels in 64-bit words, write and read address generators, bank swap, mode select.
- **How:** the number of banks is a parameter (1 or 2), which the one-versus-two-banks experiment needs.
- **Done when:** unit tests with random stalls on both sides pass for both bank counts. Checked on 22 Dec 2026 with `python -m pytest`:
  - `tb/test_fusion_buffer.py` builds the buffer with one bank and with two. A writer and a reader, each going by its own flag only, fill tiles and read them, with random idle cycles inside and between tiles and noise on the addresses and data of the idle cycles. In every cycle the flags are compared with the test's count of the full banks, and every word read with the word written at that address of the same tile.
  - The cases: rows of the early and the late block, written in the depthwise engine's order and read in the array's (once per output group) with no idle cycle, so that the writer waits for every bank and writes in the cycle after it is freed; a reader faster than the writer, which reads the tiles in the cycle after their `fill_done`; both at the same speed, so that with two banks each `fill_done` comes in the cycle of the previous tile's `drain_done`; and tiles of 1 word to a full bank at random addresses, read one to three times. With two banks, writes overlap reads in every case; with one, never.
  - Every depthwise output row of the accelerator now goes through the fusion buffer. The 74 tests of Step 8 pass unchanged, with the same byte counts and cycle counts, and the small random depthwise layers also pass with one bank: 77 tests in all.
  - Of 11 bugs planted one at a time in the new RTL, the tests caught all 11. Six of them, in the bank pointers and the flags, change nothing with one bank, so only the two-bank build catches them.
- **Then:** a synthesis pass, reports in `syn/after_step09/` (see Step 12).
- **Open question, to settle before Step 9 starts (noted on 20 Dec 2026): where the unfused depthwise output goes.** Step 8 sends it through the output buffer of Step 7, which the array's post-processing unit also writes, and then through the write engine to DRAM. An unfused job runs only one engine, so one output buffer serves both. There are two ways to go on from there. Both send the same bytes to DRAM, so the traffic results do not depend on the choice, and both need one 64-bit multiplexer: A in front of the write engine, B on the output buffer's write port.
  - *A. As in the proposal (Figure 2, Section 4.3):* the depthwise output always goes into the fusion buffer. A mode select on the fusion buffer's read side sends it to the array (fused) or to DRAM (unfused). The Step 8 path through the output buffer is then removed in Step 10.
    - For: the depthwise output takes one path in both modes, so the modes differ only after the fusion buffer. The design matches the proposal, so the report needs no change. The output buffer is written by the array's post-processing unit alone. With two banks, a later overlap of computation and transfers (see "Future work") could fill one bank while the other drains to DRAM.
    - Against: the fusion buffer needs a second reader, a path to DRAM: either a second write engine, or a multiplexer in front of the existing one, which today reads only the output buffer. The Step 8 path, its cycle formula and its tests are rebuilt in Step 10 and checked again. Step 9's unit tests must cover two read clients.
  - *B. A mode select at the depthwise engine's output (suggested on 20 Dec 2026):* fused jobs send the depthwise output to the fusion buffer, which then only ever feeds the array. Unfused jobs send it to the output buffer and the existing write engine, as in Step 8.
    - For: the Step 8 path, its cycle formula and its tests stay as they are. The fusion buffer has one writer and one reader and no path to DRAM, so Step 9 and its tests are simpler. The write engine with its skid slot is reused instead of a second path to DRAM.
    - Against: it differs from the proposal's Figure 2, so the report must describe the change. The "mode select" in Step 9's "What" above moves out of the fusion buffer, to the depthwise engine's output. In unfused jobs the fusion buffer sits unused, so its banks can never stage the unfused spill.
  - *Decided on 22 Dec 2026: A.* Two more reasons decided it. Under B nothing would read the fusion buffer before Step 10, so synthesis would remove it and the pass after Step 9 would not show its cost. And under A the existing depthwise tests, with their checks of outputs, bytes and cycles, run through the fusion buffer and its bank swap from Step 9 on, before the fused controller of Step 10 uses it.

#### Step 10. Fused depthwise→pointwise mode

- **What:** the controller runs a pair one row tile at a time with both engines active.
- **How:** extend the FSM, and add the array-input multiplexer and the residual input path.
  - *Added in Step 9:* the fusion buffer's read address then needs a multiplexer too (the write engine's in depthwise jobs, the array feeder's in fused jobs), and the controller must wait for the flags: a depthwise row starts only while `fill_ready` is high, an array row only while `drain_ready` is. A second bank only saves cycles if the fused schedule runs the depthwise engine on the next row while the array computes the current one.
  - *Changed on 23 Dec 2026:* only the depthwise engine waits for its flag. The array does not need to wait for `drain_ready`: a step ends when both engines have finished, so the array's row is always complete (see "Controller and memory interface", fused jobs).
- **Done when (milestone M2, the target):** the fused output equals the unfused output and the reference, and the byte counters show the intermediate never reached DRAM.
  Checked on 24 Dec 2026 with `python -m pytest`:
  - The early, middle and late blocks run from the fusion pass's fused job lists, expand and then the fused pair, for the test model and the pretrained model, with one bank and with two. The outputs are bit-exact against the same images as the unfused runs. The byte counts equal the analytical model's traffic of the fused plan, which is the unfused traffic less twice the intermediate: 903,168 bytes less in the early block, 150,528 in the middle and 94,080 in the late. The place of the depthwise output in DRAM still holds the poison value after the run.
  - The cycles equal the controller's formula. The fused pair against its two unfused jobs:

    | Block | Unfused (depthwise + pointwise) | Fused, 1 bank | Fused, 2 banks | 2 banks against 1 |
    |---|---|---|---|---|
    | Early | 456,362 | 340,407 (−25%) | 275,727 (−40%) | −19% |
    | Middle | 171,628 | 152,063 (−11%) | 137,243 (−20%) | −10% |
    | Late | 579,422 | 567,298 (−2%) | 555,130 (−4%) | −2% |

  - The three blocks also run back to back with both DRAM ports refusing 30% of the requests. Two blocks of the test model cover stride-2 pairs (56×56 → 28×28 and 14×14 → 7×7), and 13 small random pairs cover both strides, odd and even sizes, single rows and columns, residuals, and a depthwise engine slower than the array, with a depthwise and a pointwise job between them. The 77 tests of Step 9 pass unchanged, with the same cycles: 101 tests in all.
  - Of 20 bugs planted one at a time in the new RTL, the tests caught all 20. Two of them, a depthwise feeder that does not wait and a bank freed late, only show with one bank.
- **Then:** a synthesis pass, reports in `syn/after_step10/` (see Step 12).

#### Step 10.5. Tile height as an RTL parameter

- **Added on 30 Dec 2026.** The alternative was to sweep the tile height T in the analytical model only and keep the RTL at one row. Decided against: the model gives traffic and buffer sizes but no cycles, and cycles are what T changes. With the weights on chip, the traffic is the same for every T.
- **What:** a parameter `TILE_ROWS` of the accelerator, fixed when the design is built, like `FUSION_BANKS`. Every job then runs T output rows per step instead of one; the last tile of an image may be shorter. T = 1 stays the design of Step 10.
- **Why:** the array loads the 8 words of a weight tile once per T × W pixels instead of once per W, so it spends more of its time computing. The late block gains the most, since its rows are only 7 pixels wide.
- **How:**
  - *Controller:* a step covers a tile. The array's passes and the output counters run over the tile's T × W pixels. The depthwise engine loads a group's taps once per tile and then computes the tile's rows of that group, so its outputs come in the array's order (group, then pixel).
  - *Line buffer:* input row i stays in slot i mod 3, and a slot holds several rows: ⌈(T + 2) / 3⌉. A pointwise tile's rows are spread over the three slots in the same way, so the array's input needs the slot's multiplexer.
  - *Stride 2* needs 2T + 1 input rows per tile, more than the T + 2 of stride 1. The line buffer is sized for stride 1, so stride-2 jobs run shorter tiles: 2 rows at T = 4, and 4 at T = 7. The three blocks of the experiments all have stride 1.
  - *Memories:* the fusion buffer puts the bank in the top address bit, which only works for banks of 2^n words, and a bank has 7,168 words at T = 7. Vivado may also round such a memory up to the next power of two, as it did with the weight buffer in Step 7. Both call for memories built from smaller banks.
  - *Added while building it:* the fusion buffer's banks became separate memories, `rtl/ram.sv` splits a depth that is not a power of two, and the array got separate ports for weights and pixels (see "Decisions made" and the fifth pass in Step 12).
- **How far T can go:** synthesis tries T = 7 first, the largest that should fit; if the whole design does not fit in 140 BRAM36 or misses 100 MHz, T = 4. Estimates, from the controller's formulas extended to T rows and the BRAM36 of the pass after Step 10 (fused pair, two banks, cycles against T = 1):

    | T | BRAM36 | BRAM36 if rounded up to powers of two | Early | Middle | Late |
    |---|---|---|---|---|---|
    | 1 | 91 | 91 | 275,727 | 137,243 | 555,130 |
    | 4 | 115 | 115 | 257,039 (−7%) | 107,845 (−21%) | 365,767 (−34%) |
    | 7 | 139 | 151 | 257,003 (−7%) | 103,687 (−24%) | 330,192 (−41%) |

- **Done when:** the outputs are bit-exact, the byte counts equal the analytical model's traffic and the cycles equal the controller's formula for T = 1, 4 and 7, with one bank and with two; at T = 1 the cycles of Step 10 are unchanged; and synthesis shows the largest T that fits. Checked on 30 Dec 2026 with `python -m pytest`, 207 tests in all:
  - Before the tests were changed, the 101 tests of Step 10 passed on the new RTL built with T = 1, with the same cycles.
  - The tests on MobileNetV2 blocks (pointwise, depthwise, fused, with stalls, stride 2, pretrained) now run for T = 1, 4 and 7, the fused ones with one bank and with two. The outputs are bit-exact, and the byte counts equal the analytical model's traffic, for every T.
  - The small random layers also run for T = 2 and 3, and got taller images: several tiles at every T, with a last tile that is full, shorter, or a single row that loads no input.
  - The fusion buffer is also tested with banks of 7,168 words, the depthwise engine with several rows per tap load, and the array with noise on the port that a word does not use.
  - The cycles equal the controller's formula, and the estimates above. The fused pair against its two unfused jobs at the same T:

    | Block | T | Unfused (depthwise + pointwise) | Fused, 1 bank | Fused, 2 banks |
    |---|---|---|---|---|
    | Early | 1 | 456,362 | 340,407 (−25%) | 275,727 (−40%) |
    | | 4 | 425,986 | 312,341 (−27%) | 257,039 (−40%) |
    | | 7 | 421,642 | 308,327 (−27%) | 257,003 (−39%) |
    | Middle | 1 | 171,628 | 152,063 (−11%) | 137,243 (−20%) |
    | | 4 | 135,320 | 116,305 (−14%) | 107,845 (−20%) |
    | | 7 | 128,052 | 109,147 (−15%) | 103,687 (−19%) |
    | Late | 1 | 579,422 | 567,298 (−2%) | 555,130 (−4%) |
    | | 4 | 381,564 | 369,715 (−3%) | 365,767 (−4%) |
    | | 7 | 341,986 | 330,192 (−3%) | 330,192 (−3%) |

    The late block has 7 rows, so at T = 7 it is a single tile and the second bank is never used.
  - Of 28 bugs planted one at a time in the new RTL, the tests caught 27. The last one, a split memory that does not keep which part a read came from, passed the small layers and the fusion buffer's test, which read the data before the next address arrived. That test now checks the data after it, and catches the bug.
- **Result: T = 7 is the largest tile height that fits the XC7Z020.** The whole design takes 136.5 of the 140 BRAM36 with two fusion-buffer banks, and meets 100 MHz (see the fifth pass in Step 12). By the same count, T = 8 would need 150. The default stays T = 1 (`TILE_ROWS` = 1); a taller tile is a build option, for the experiments of Step 11.
  - *Corrected on 2 Jan 2027:* T = 7 fits, but it met 100 MHz only in the post-synthesis estimate. Placed and routed, it misses it by 0.405 ns, about 96 MHz (see the sixth pass in Step 12).
- **Then:** a synthesis pass, reports in `syn/after_step10_5/` (see Step 12).

### Phase 4: Evaluation and report

#### Step 11. Block runs and experiments

- **What:** early, middle and late MobileNetV2 blocks, fused and unfused, swept over tile height and bank count.
- **How:** one script per experiment, writing CSV files to `results/`: bytes split into activations and weights, cycles, PE utilization.
  - *Changed on 30 Dec 2026:* three scripts for five experiments, in `experiments/`. The first three experiments read the same 36 simulations, so one script runs them once. Two experiments were added: the equal-memory baseline, moved here from Step 13 because the tile height is now an RTL parameter and its cycles can be measured, and a slower DRAM, because a DRAM model that takes a request in every cycle hides part of what fusion saves.
- **Done when:** every planned experiment can be regenerated from its script. Checked on 30 Dec 2026, on the pretrained model's blocks (`build/`), at T = 1, 2, 4 and 7. Every run is checked like the tests: bit-exact outputs, the analytical model's bytes and, without stalls, the cycles of the controller's formula. Run from the repository root in WSL, each in about a minute and a half (the second needs only the first one's CSV file):

    ```bash
    python -m experiments.blocks         # experiments 1 to 3: results/blocks.csv
    python -m experiments.equal_memory   # experiment 4: results/equal_memory.csv
    python -m experiments.bandwidth      # experiment 5: results/bandwidth.csv
    ```

- **Results,** for the depthwise→pointwise pair, with two banks unless noted:
  - *1. Fused against unfused, T = 1.* The expand layer runs the same way in both modes, so the whole block saves less.

    | Block | Pair: bytes | Pair: cycles | Array utilization | Whole block: bytes | Whole block: cycles | Pair, batch of 8: bytes |
    |---|---|---|---|---|---|---|
    | Early | −59.8% | −39.6% | 37% → 61% | −44.2% | −25.1% | −60.0% |
    | Middle | −53.3% | −20.0% | 44% → 55% | −37.8% | −11.3% | −59.1% |
    | Late | −19.5% | −4.2% | 41% → 42% | −13.5% | −2.8% | −47.6% |

    The batch of 8 is calculated from the measured run, not simulated: 8 times the activations, and the weights loaded once. The RTL reloads the weights for every job, so it cannot do this yet. Fusion removes 60% of the activation bytes in all three pairs; the weights dilute it, and a batch dilutes it less.
  - *2. Tile height.* The bytes do not depend on T. From T = 1 to 7 the fused pair takes 6.8%, 24.5% and 40.5% fewer cycles (early, middle, late), for 136.5 BRAM36 instead of 90. T = 4 has most of it: 6.8%, 21.4% and 34.1%, for 112.5.
  - *3. The second bank* saves 19.0%, 9.7% and 2.1% of the fused pair's cycles at T = 1, for 2 BRAM36, and 16.6%, 5.0% and nothing at T = 7, for 13.5.
  - *4. Equal memory.* An unfused design without a fusion buffer can afford taller tiles. Against the fused design at T = 4 (112.5 BRAM36), the unfused one at T = 7 (109.5) needs more cycles in the early and middle blocks (fused: −39.0% and −15.8%) but fewer in the late one (fused: +7.0%; +15.5% for T = 2 against T = 4). The late block's fused pair still moves 19.5% fewer bytes.
  - *5. Slower DRAM, T = 1.* With 75% of the requests refused, fusion saves 50.6%, 32.7% and 7.8% of the cycles, instead of 39.6%, 20.0% and 4.2%.
  - The BRAM36 of T = 2, of one bank and of no fusion buffer are counted from the memories' depths, not synthesized. The same count gives the synthesis results at T = 1, 4 and 7 with two banks.

#### Step 12. Vivado synthesis

- **What:** LUTs, flip-flops, DSP slices, BRAM and clock frequency for the XC7Z020, with and without the fusion hardware.
- **How:** an out-of-context Tcl batch script. A first pass runs right after Step 7 to catch BRAM and DSP inference problems early.
  - *Changed on 20 Dec 2026:* a synthesis pass also follows Steps 8 and 9, so that every step that adds a hardware unit (7, 8 and 9) is followed by one, and each unit's cost shows as the difference between two passes. Each pass keeps its reports in a folder of its own under `syn/`, named after the step it follows: `syn/after_step07/`, `syn/after_step08/`, `syn/after_step09/`. One script, `syn/synth.tcl`, runs every pass. The final table for both configurations still goes to `results/`.
  - *Changed on 23 Dec 2026:* a pass follows Step 10 as well, with its reports in `syn/after_step10/`: the fused mode adds multiplexers and control logic, though no new unit.
  - *Changed on 30 Dec 2026:* a pass follows Step 10.5 too, with its reports in `syn/after_step10_5/`. It shows how tall a tile fits.
- **First pass, after Step 7 (20 Dec 2026):** out of context for the xc7z020clg400-1, with a 100 MHz clock (`syn/clock.xdc`); all figures are post-synthesis estimates. It found four problems, which were fixed in the RTL before the reports in `syn/after_step07/` were written:
  - *The weight buffer took 128 BRAM36, not 75 (132 of the device's 140 in all).* Vivado built the one memory of 38,400 words as if it were 65,536 words deep, from blocks of 32K × 1 bits. Now ten `ram` banks of 4,096 words, the bank of each read registered for the output multiplexer: 75 BRAM36.
  - *The accumulators took 14,593 flip-flops and 4,097 LUTs, not LUTRAM.* Vivado does not put a two-dimensional array (8 sums for each pixel) in distributed RAM. Each pixel's 8 sums are now one 256-bit word: 256 LUTRAM.
  - *The PEs were built from LUTs*, about 80 each, so the design used only 27 DSP slices. The PE now asks for a DSP slice (`use_dsp`): 64 DSP slices for the array, and about 5,000 LUTs fewer.
  - *About 80 MHz (slack −2.49 ns), with all 551 failing paths in the controller.* The word counts of the transfers (W × G_in, W × G_out, G_in × G_out × 8) were multiplied again in every cycle, in the path of the read engine and the state machine. They are now registers, loaded with the descriptor, so they are ready in the job's first cycle and the cycle formula is unchanged.
  - After the fixes, with all 61 tests passing: 7,336 LUTs (14%, of which 1,666 LUTRAM), 2,942 flip-flops (3%), 79 BRAM36 (56%), 91 DSP slices (41%), and a slack of +0.38 ns at 100 MHz, about 104 MHz. The worst path now runs from the weight buffer through the bank multiplexer into the first PE.
- **Second pass, after Step 8 (20 Dec 2026):** the same setup. It found one problem, which was fixed in the RTL before the reports in `syn/after_step08/` were written:
  - *About 78 MHz (slack −2.81 ns), with all 16 failing paths ending in the controller's `plan_count`,* the number of words the next output row loads. Step 8 computed it through a chain of 16-bit additions, subtractions and comparisons on the row numbers: 20 logic levels. Now two registers, set with the descriptor, hold the image's last input row and the middle row of the output row before the one that reaches it. A row loads two input rows (the first row, and every row at stride 2) or one, and one fewer when an equality test against these registers shows that its window ends at the last input row. The rows loaded are the same as before, and so are the cycle counts.
  - After the fix, with all 74 tests passing: 12,618 LUTs (24%, of which 2,818 LUTRAM), 4,805 flip-flops (5%), 87 BRAM36 (62%), 179 DSP slices (81%), and a slack of +0.98 ns at 100 MHz, about 110 MHz. The worst path again runs from the weight buffer into the first PE.
  - Step 8's hardware is the difference from the first pass: +5,282 LUTs, +1,863 flip-flops, +8 BRAM36 and +88 DSP slices. The LUTs are mostly the depthwise post-processing unit (about 2,600), its parameter buffer (about 1,300) and the controller (about +1,000); the engine itself takes about 160. The BRAM36 are 4 for the two new line buffer slots and 4 for the depthwise weights. The DSP slices are 72 for the engine's products and 16 for its post-processing unit.
  - *The depthwise weight memory takes 4 BRAM36, one more than the analytical model counts for its 8,640 bytes.* At 1,080 words it is just over 1,024, so Vivado builds it two blocks deep. Step 13 compares the model with this. Splitting the memory into 1,024 + 56 words, like the pointwise weight banks, could bring it down to 3 if needed.
  - Eight registers of the array's weight delay line are reported as removed: the sign bits of the 8 weight bytes. Each of them drives 88 DSP inputs (8 PEs, 11 sign-extended inputs each), so Vivado copies the register to share the load and removes the original. The netlist shows the copies driving every PE.
- **Third pass, after Step 9 (22 Dec 2026):** the same setup. It found no problem; the reports are in `syn/after_step09/`, and the warnings are those of the second pass.
  - 12,581 LUTs (24%, of which 2,818 LUTRAM), 4,811 flip-flops (5%), 91 BRAM36 (65%), 179 DSP slices (81%), and a slack of +0.98 ns at 100 MHz, about 110 MHz. The worst path is the same as before, from the weight buffer into the first PE.
  - Step 9's hardware is the difference from the second pass: +4 BRAM36, the fusion buffer's two banks of 1,024 words in one memory, as planned. The LUTs and flip-flops are about the same (−37 and +6): the 64-bit multiplexer moved from the output buffer's write port to the write engine's read data, and the bank logic is a few registers.
- **Fourth pass, after Step 10 (24 Dec 2026):** the same setup. It found no problem, and no new warnings; the reports are in `syn/after_step10/`.
  - 12,688 LUTs (24%, of which 2,818 LUTRAM), 4,893 flip-flops (5%), 91 BRAM36 (65%), 179 DSP slices (81%), and a slack of +0.41 ns at 100 MHz, about 104 MHz.
  - Step 10's hardware is the difference from the third pass: +107 LUTs and +82 flip-flops, no memory and no DSP slices. The fused mode adds only multiplexers and control: both engines, their buffers and the fusion buffer were already there.
  - The slack fell by 0.57 ns on the same worst path, from the weight buffer into the first PE. The array's input multiplexer now has three sources (weights, line buffer, fusion buffer) and fills its LUT, so the last stage of the weight bank multiplexer no longer shares it and takes a LUT of its own. If the slack is needed later, a register after the bank multiplexer would split the path, for one more cycle of read latency on the weights.
- **Fifth pass, after Step 10.5 (30 Dec 2026):** the same setup, with T = 7; the reports are in `syn/after_step10_5/`. `syn/synth.tcl` now takes a tile height as a second argument (7 for these reports; without it, T = 1 is built). It found two problems, which were fixed in the RTL before these reports were written:
  - *The design needed 149.5 BRAM36.* Vivado built the memories of 7,168 and 3,072 words as deep as the next power of two, and, over the 140 of the device, moved one weight bank and the depthwise weights to LUTRAM. `rtl/ram.sv` now splits such a depth into powers of two (7,168 = 4,096 + 2,048 + 1,024). This also brings the depthwise weights from 4 BRAM36 to 3, the split that the second pass suggested.
  - *Slack −0.03 ns,* from the line buffer through its multiplexers into the first PE. The array's separate ports for weights and pixels take the weights out of that path, at no cost in cycles.
  - After the fixes, with all 207 tests passing, against the fourth pass, and T = 1 (the default) and T = 4 built from the same RTL:

    | | After Step 10 | T = 1 | T = 4 | T = 7 |
    |---|---|---|---|---|
    | LUTs | 12,688 (24%) | 12,994 (24%) | 14,990 (28%) | 16,874 (32%) |
    | of which LUTRAM | 2,818 | 2,818 | 4,274 | 5,730 |
    | Flip-flops | 4,893 (5%) | 4,998 (5%) | 5,090 (5%) | 5,217 (5%) |
    | BRAM36 | 91 (65%) | 90 (64%) | 112.5 (80%) | 136.5 (98%) |
    | DSP slices | 179 (81%) | 185 (84%) | 185 (84%) | 185 (84%) |
    | Slack at 100 MHz | +0.41 ns | +0.58 ns | +0.51 ns | +0.36 ns |

  - The LUTs added at taller tiles are mostly LUTRAM, for the accumulators and the skip tile. The 6 DSP slices are the controller's products for the tile's word and pixel counts.
  - At T = 7, the worst path is now in the controller, from the state register to the registers of the next tile's counts; the line buffer's path into the first PE follows, 0.01 ns behind.
  - These are post-synthesis estimates. With 3.5 BRAM36 left at T = 7, placement and routing could be tight; T = 4 leaves 27.5.
- **Sixth pass, the configurations of the report (2 Jan 2027):** nine builds of the same RTL, in `syn/step12/`, one folder each, named after the banks, the tile height and what was run. Three are also placed and routed (new in this pass), because every earlier figure is a post-synthesis estimate. `syn/synth.tcl` takes the bank count as a third argument and the word `route` as a fourth; `python -m experiments.synthesis` writes the table below to `results/synthesis.csv`.
  - *Without the fusion hardware* is the build with `FUSION_BANKS` = 0, added for this pass. 242 tests pass, 35 of them on this build: whole blocks unfused and small depthwise layers, bit-exact, with the same bytes and cycles as with a fusion buffer. The tests caught all three bugs planted in its write path.

    | Banks | T | LUTs | of which LUTRAM | Flip-flops | BRAM36 | DSP slices | Slack at 100 MHz |
    |---|---|---|---|---|---|---|---|
    | none | 1 | 12,856 | 2,818 | 4,985 | 86 | 184 | +0.653 ns |
    | none | 4 | 14,851 | 4,274 | 5,072 | 97.5 | 184 | +0.581 ns |
    | none | 7 | 16,690 | 5,730 | 5,197 | 109.5 | 184 | +0.628 ns |
    | 1 | 1 | 12,925 | 2,818 | 4,995 | 88 | 185 | +0.576 ns |
    | 1 | 7 | 16,806 | 5,730 | 5,214 | 123 | 185 | +0.541 ns |
    | 2 | 1 | 12,994 | 2,818 | 4,998 | 90 | 185 | +0.576 ns |
    | 2 | 2 | 13,623 | 3,332 | 5,062 | 102 | 185 | +0.516 ns |
    | 2 | 4 | 14,990 | 4,274 | 5,090 | 112.5 | 185 | +0.508 ns |
    | 2 | 7 | 16,874 | 5,730 | 5,217 | 136.5 | 185 | +0.361 ns |
    | **2, routed** | **1** | 12,551 | 2,818 | 5,001 | 90 | 185 | **+0.232 ns** |
    | **2, routed** | **4** | 14,519 | 4,274 | 5,109 | 112.5 | 185 | **+0.107 ns** |
    | **2, routed** | **7** | 16,424 | 5,730 | 5,233 | 136.5 | 185 | **−0.405 ns** |

  - *The cost of fusion* with two banks is the fusion buffer's memory and little else: +138 LUTs, +13 flip-flops, +4 BRAM36 and +1 DSP slice at T = 1, and +184 LUTs, +20 flip-flops, +27 BRAM36 and +1 DSP slice at T = 7. This is the difference to the same accelerator without the fused mode, which keeps the depthwise engine's own post-processing unit (about 2,300 LUTs and 16 DSP slices), parameter buffer (about 1,550 LUTs) and weight memory (3 BRAM36). An accelerator designed only for unfused jobs could share these between the engines, at the cost of some multiplexers.
  - *Placed and routed, T = 1 and T = 4 meet 100 MHz* (about 102 and 101 MHz) *and T = 7 does not* (about 96 MHz). At T = 7, 28 of 70,098 endpoints fail; the ten worst paths run from a fusion-buffer bank, through the multiplexers of the split memory, the bank and the array's input, into the first PE. All three designs are fully routed and meet the hold times.
  - *So T = 4 is the tallest measured tile that fits and runs at 100 MHz.* Each at its own clock (100 and 96.1 MHz), T = 7 is slower than T = 4 on the early block's fused pair (2.67 against 2.57 ms), the same on the middle one (1.08 ms) and 6% faster on the late one (3.44 against 3.66 ms), for 24 BRAM36 more.
  - The BRAM36 of all nine builds equal the count that Step 11 used (`bram36` in `experiments/runs.py`), so its figures stand.
  - Place and route is out of context: the ports have no pins, and the paths to and from them are not timed.
- **Done when:** the resource and timing table for both configurations is in `results/`. Done on 2 Jan 2027, see the sixth pass.

#### Step 13. Model validation and whole-network study

- **What:** the analytical model's error against the RTL byte counters, fusion groups under several BRAM budgets, pair versus whole-block fusion, and the equal-memory unfused baseline.
  - *Changed on 30 Dec 2026:* the equal-memory baseline of the three blocks moved to Step 11, where it is measured in RTL.
- **How:** calibrate the model's re-fetch factors against the measurements, then generate the plots for MobileNetV2 and ResNet-18. Also check the model's skip-tensor buffer rule (one tile per bypassed layer), which is an estimate, against the RTL.
  - *Changed on 2 Jan 2027, the re-fetch factors:* there is nothing to calibrate. The RTL loads the weights and parameters once per job, so its re-fetch factor is always 1. The results in which the model re-fetches weights (budgets below 20 BRAM36 for MobileNetV2, up to 40 for ResNet-18, and a few whole-block and any-run plans above that, up to 52) are predictions that no measurement backs.
  - *Changed on 2 Jan 2027, the skip-tensor rule:* the RTL can check it for a pair only, where one layer is bypassed. For whole blocks, three layers, it stays an estimate.
  - *Added on 2 Jan 2027:* the cycles of the whole network, by the controller's formula.
- **Done when:** the model error is reported and the whole-network figures are generated. Checked on 2 Jan 2027. Run from the repository root in WSL, all three in a few seconds; nothing is simulated, as the measurements are those of Steps 11 and 12. All 244 tests pass, two of them new, for the whole-block grouping:

    ```bash
    python -m experiments.validation   # results/validation_traffic.csv, validation_buffers.csv
    python -m experiments.network      # results/network_traffic.csv, _groups.csv, _pairs.csv, _cycles.csv
    python -m experiments.figures      # results/figures/, from the CSV files
    ```

- **Results:**
  - *Model error, traffic: 0 bytes,* in every stream of the 72 rows measured in Step 11 (three blocks, pair and whole block, fused and unfused, four tile heights, one and two banks).
  - *Model error, buffers:* the model's block RAM is within 1.2% of what synthesis reports, in eight of the nine configurations of Step 12. The rest is rounding: a row of the widest block has 1,008 words and the RTL gives it 1,024. At T = 2 the model is 5.1% too low, because the line buffer's three slots hold whole rows each, so 6 rows where the tile needs 4. The skip tensor's buffer, the weights, the parameters and the accumulators match exactly.
  - *MobileNetV2, traffic per image,* and the smallest budget of the sweep (steps of 4 BRAM36) that reaches it:

    | Fused | Traffic | Saving | Budget |
    |---|---|---|---|
    | nothing | 15.99 MB | | 20 BRAM36 |
    | pairs (the RTL's mode) | 11.38 MB | −28.8% | 40 |
    | whole blocks | 4.49 MB | −71.9% | 56 |
    | any run of layers | 2.67 MB | −83.3% | 132 |

    The weights and parameters are 2.33 MB of each, so activations fall from 13.66 MB to 9.06, 2.16 and 0.34 MB.
  - *Where pairs pay off:* fusing saves 51–60% of the traffic of a stride-1 pair down to 14×14, 20–32% at stride 2 and 19–29% at 7×7. The first six of the 17 pairs give 68% of the whole saving and need at most 12.4 BRAM36 each, weights on chip. The three at 7×7 give 6% and need 50.6, 50.6 and 88.4. The budget of 40 above holds because the model streams those three pairs' weights through one tile of the whole image (38.7 BRAM36), which the RTL cannot do (see "Future work").
  - *What the RTL can run:* 46 of the 51 depthwise and pointwise layers, and 15 of the 17 pairs; the two at 112×112 are too wide for its buffers. Those 15 pairs give 69% of the saving: 20.0% of the network's traffic instead of 28.8%.
  - *ResNet-18* has no depthwise layers, so pairs and whole blocks save nothing. Fusing any run of layers saves 30.0% at 140 BRAM36 (17.63 to 12.33 MB), because 11.21 MB are weights.
  - *Cycles of MobileNetV2 without its stem,* two banks, calculated with the formula that every simulation has matched. All 51 layers, as if the buffers were large enough for the five that do not fit: 9,149,142 unfused and 8,111,939 with every pair fused at T = 1 (−11.3%), 7,234,419 and 6,357,533 at T = 4 (−12.1%). The 46 layers that fit: −9.9% and −10.2%. The cycles fall less than the traffic, because the expand layers run the same way in both modes and the late pairs spend their time computing.

#### Step 14. Report and presentation

- **What:** the final report and slides.
- **How:** all figures are regenerated from the scripts.
- **Done when:** both are submitted.

## Fallbacks

- **Depthwise engine or fusion buffer runs late.** The systolic array runs the depthwise and pointwise tiles in turn through the fusion buffer. This is slower, but the intermediate still stays on chip, so the off-chip traffic result is unchanged.
- **Hardware falls behind overall.** Steps 1–7 already form the minimum deliverable: the fusion pass, the analytical results for both networks, and unfused pointwise layers bit-exact in simulation.

## Stretch goals

Only if time is left after Step 13:

- Fusion of the whole inverted residual block (expand→depthwise→project) in RTL.
- im2col support, so the array can also run standard convolutions.

## Future work

After the course; not in the scope of the course project.

- **Overlap memory transfers with computation.** A job's load, compute and store phases run one after another for each row (Step 7). Double-buffered input and output rows, and a second read client, would let the next row load and the previous row drain while the array computes. This saves cycles, not bytes: about 35–40% of the cycles of the early block's pointwise layers, about 10% in the middle block and about 2% in the late block.
- **Whole-layer tiles with streamed weights for small, weight-heavy layers.** For the 7×7 block's pointwise layers, the analytical model picks one tile of all 7 rows with the weights streamed once instead of kept on chip: the same traffic with about 64 KB of buffers instead of the RTL's 319 KB (project layer). The RTL runs one-row tiles with the weights on chip, so in Step 13 its buffers must be compared with the model's one-row, weights-on-chip estimate (`Network.buffers(i, i + 1, 1, resident=True)`), not with the selected group.
- **Preloaded depthwise taps (a secondary option).** Each pass of the depthwise engine starts by loading its channel group's 9 tap words, which takes 9 cycles (Step 8). A second set of tap registers, 576 flip-flops, could take the next group's taps during the current pass and remove most of that time: about 14% of a depthwise job's compute cycles at a row width of 56, and about 53% at 7. Only unfused depthwise jobs would gain. In fused mode the array needs 3–35 times more cycles per row than the depthwise engine, so the engine never sets the pace.
