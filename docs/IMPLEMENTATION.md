# Implementation notes

How the networks are mapped onto ggml, for anyone changing a graph. The code is in `cpp/src/<stage>/`; shared
pieces are `backend.hpp` (device and thread setup), `model_file.hpp` (the GGUF), `graph.hpp` (`StaticGraph`, `linear`,
`readTensor`), `common.hpp` (`Failure`, the checks that throw it), `numeric.hpp` (sigmoid, rounding) and `dsp/` (STFT,
resampler).

## Layout

- ggml shapes are fastest-first: a numpy array of shape (a, b, c) written by the GGUF writer is ne [c, b, a].
- Activations run channels-last, ne [C, lane, frame, window], so every Linear / 1x1 conv is one `ggml_mul_mat(w, x)`
  with the torch weight (out, in) stored as it is. Keep that matmul 2D (`ggml_reshape_2d(x, C, n)`); reshaped to 3D or 4D
  it becomes a batched matmul, about 40 % slower on Vulkan. Biases that vary per lane go on a 3D view of the 2D result.
- `linear()` in graph.hpp is mul_mat + `ggml_prec_set_acc(y, GGML_PREC_F32)` + the bias.
- Every network builds its graphs with `StaticGraph` (graph.hpp): the transcriber's and the repairer's once per size,
  the grouper's once per call, the drum model's for the song at hand, one after another on a shared compute buffer.

## Fewer elementwise passes

Every elementwise pass over a large f32 tensor costs about 1 ms per 100 MB on an RTX 5060, and ggml's Vulkan backend
does not fuse them, so constants are folded at conversion (`docs/MODEL.md`): BatchNorm, LayerNorm affines, layer
scales, the depthwise biases. LayerNorm is then a bare `ggml_norm`. GELU is `ggml_gelu_erf` (PyTorch's default is the
exact form, `ggml_gelu` is the tanh approximation).

## Convolutions

- `ggml_conv_2d_direct` (no im2col buffer). Torch data (B, C, T, F) is ggml [F, T, C, B] and a torch kernel
  (OC, IC, KT, KF) stored as it is is [KF, KT, IC, OC], so `s0` / `p0` / `d0` are the F parameters.
- Depthwise: `ggml_conv_2d_dw_direct`. On a channels-last input the kernel must be channels-fastest: stored
  ne [C, 1, KW, KH] and permuted `(3, 2, 0, 1)` (`dwKernel` in transcriber/lanenet.cpp).

## The transcriber's own blocks

- **PitchMix** (a per-channel convolution across the 88 lanes) is a batched matmul with each channel's banded lane
  matrix, built in the graph from its taps and the stored shift tensor `tr.pmix_S`.
- **Bidirectional GRU** over a window's frames: both directions in one batched matmul per step (the reverse direction
  reads a time-reversed copy via `ggml_get_rows`), the outputs written with a `ggml_set_rows` chain so each step depends
  on the last and a GPU cannot reorder them. About 20 graph nodes per step: fine for a 200-frame window. The drum
  model's recurrences run on the host instead (`drums/gru_host.cpp`), with their input projections in ggml: its
  song-length GRUs are thousands of steps, and its band GRU, 20 steps for every frame, would be ~700 nodes that are
  each a thread barrier on the CPU backend.
- **Attention**: q/k/v are views of one qkv matmul, rotary embeddings with `ggml_rope_ext` NEOX mode on a 3D view (some
  backends only rope 3D). On a GPU, `ggml_flash_attn_ext` with the mask cast to f16 in the graph (Vulkan needs an f16
  mask and a head size that is a multiple of 8, hence the padding to 48); otherwise `ggml_soft_max_ext` with an f32
  mask broadcast over the heads. The graph build checks every op against the backend and rebuilds with the explicit path
  if flash attention is missing. The repairer's and the drum model's attention are the fused op on every backend: their
  masks are 0 or -inf, or absent, which float16 holds exactly, and the scores of a long sequence are never stored.
- Rotary embeddings with continuous positions (the evidence repairer's onset times) cannot use `ggml_rope`, which takes
  integer positions: cos / sin are computed on the host and the rotation is views + mul + add.

## Streaming over a song

`Transcriber::run` slides 8 s windows over the whole recording (every 4 s), in batches: 2 windows on a GPU, 1 on the
CPU (every batch size gives the same notes; these are the smallest that lose no speed, and the host buffers grow with
the batch). Three
things overlap: the host computes the next batch's harmonic CQT while the device runs the current batch, and the host
accumulates the previous batch's maps (Hann-weighted overlap-add). Consumers read the network's hidden states
through `TapSink`s as the windows stream past, instead of a whole-song tensor:

- the evidence repairer's sink keeps the hidden states only near frames where a candidate note can start, and prefix
  sums where one can start or end (`evidence/hidden_store.hpp` has the argument from the decode rules): 130 MB on a
  4-min song instead of the 1.55 GB the package holds;
- the grouper's store sink averages, from the same windows, exactly the windows a hop-0.5 pass would run, with their own
  weight sums, so its features are the ones a pass of the grouper's own would give (`dettato_parity_grouper` compares
  them with the reference's). For the few notes the store kept nothing for (notes the repairer inserted far from any
  candidate), it recomputes those windows.

## Host code

What runs on the host: the front ends (the STFTs, the filterbanks, the grouper's PCEN and its readers' inputs, the drum
features), the drum model's recurrences, and the decodes (peak picking, the repairer's candidates, the grouper's
clustering). Everything between them is in a graph, down to the last sigmoid and softmax.

The filterbanks are not matmuls in a graph, though they are matrix products: their input is a power spectrum, which
spans more decades than float16 holds, and ggml-vulkan rounds a matmul's inputs through float16. With an identity
matrix, v1.0.0 on an RTX 5060 returns 0 for 1e-9, 1.2344 for 1.2345678 and 65504 for 1e5. On the host they are sparse
rows in float32, computed for the next batch of windows while the device runs the current one.

The host code is plain C++ on the standard library: `std::exp`, `std::erf`, `std::stable_sort`, sums in double. It
follows the Python package's maths, not its arithmetic: the results agree with the package within a tolerance
(`docs/PARITY.md`), not bit for bit. A few things worth knowing:

- The grouper's decode (`grouper/decode.cpp`) is the package's `decode.py` step by step. Its two clusterings, the
  average linkage of a window's notes and the merging of the tracklets, share one routine (`agglomerate`) that merges
  the two closest clusters until none are close enough. The matching of a window's clusters with the tracks so far is
  a port of SciPy's `linear_sum_assignment` (credited in `NOTICE`).
- Where the package keeps an array as float16, the value is rounded through float16 here too (`roundToHalf` in
  `numeric.hpp`, on ggml's conversions): the networks were trained on those values. Its float16 *accumulations* are not
  followed: the taps the grouper reads are averaged in float32 and stored as float16.
- The grouper's PCEN is computed exactly; the package computes it with an FFT convolution whose round-off is large next
  to silence, the one deliberate difference (`docs/PARITY.md`).
- Nothing is written for one instruction set. The loops that take time (the drum GRUs, the taps) are written so that a
  compiler can vectorise them.

## Lessons

- The library's internals throw `Failure`, which carries the `Error` the caller gets: `DTT_CHECK` for what only a bug
  breaks (`Internal`), `DTT_CHECK_MODEL` for what the checkpoint holds (`InvalidCheckpoint`), `DTT_REQUIRE` for the
  rest. ggml's objects are owned by the smart pointers of `ggml-cpp.h`, so a load that fails half way on a GPU has
  given its memory back when the CPU is tried.
- A failed `GGML_ASSERT` tries to attach a debugger and hides the message: set `GGML_NO_BACKTRACE=1`.
- Graph inputs must be set before every compute: the allocator may reuse their memory once the graph has consumed them.
- Every network's constructor checks that the backend has the ops of its graphs (`Backend::requireSupported`), built at
  the sizes it runs them at, so that `load()` can fall back to the CPU. The drum graphs depend on the song: the drum
  model goes through a short silence with its graphs checked and not computed (`DrumNets::checkOps`).
- Views count as graph nodes: give `StaticGraph` headroom.
- Vulkan's matmul and conv round f32 inputs through f16 internally: expect ~1e-3 relative differences on a GPU even with
  f32 weights.
- A failed `ggml_gallocr_reserve` leaves the allocator half-assigned: start over with a fresh allocator.
- ggml's CPU threads slow down sharply when they share cores with other work; the drums therefore run after the grouper
  on a CPU, and in parallel only on a GPU, and the default thread count is not every logical CPU
  (`defaultThreadCount()` in `backend.cpp`).
- Host code that runs on several threads goes through `parallelFor` (`parallel.hpp`) with `Backend::threads()`: an
  exception on a thread of one's own would end the process.
- A network's compute buffer is host memory on the CPU: the pipeline drops the transcriber and the grouper's graph after
  their last use in a call and builds them again for the next (milliseconds).
- A GPU backend stages each tensor read in a host buffer as large as the read and keeps it: the taps (100 MB per window
  batch) are read back in 16 MB pieces.
- glibc keeps memory that short-lived worker threads freed in per-thread arenas, so a process grew with every call
  (0.8 -> 2.0 GB over 16 calls); `transcribe()` ends with `malloc_trim`.
- On the CPU, `ggml_backend_cpu_set_abort_callback` lets `should_cancel` stop a graph at its next node instead of
  after it (a transcriber window takes seconds there).
- ggml's global device registry crashes the process on Windows and Linux when a build with the Vulkan backend finds no
  Vulkan loader. Devices and backends come from ggml-static, which never touches it.
