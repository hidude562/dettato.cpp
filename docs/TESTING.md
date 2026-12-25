# Testing

## The test suite

```bash
cd cpp && cmake --preset cpu && cmake --build --preset cpu && ctest --preset cpu
```

`dettato_tests` (Catch2) has two kinds of tests:

- `[pure]`: no weights. The resampler against closed-form tones (passband error, stopband rejection, lengths), the STFT
  against a direct DFT, the peak-pick decode on hand-made maps, the grouper's decode on hand-made predictions, the MIDI
  writer (read back with a parser), the WAV reader (16-bit, 24-bit, float, stereo downmix) and the API's error paths.
- `[model]`: a dettato GGUF on the CPU. A synthetic tone sequence (C4, E4, G4, C5 plucked tones) must come out as those
  notes at 44.1 kHz and at 16 kHz; the progress must be monotonic; argument checks and
  cancellation must work; a drums-only call must give the drum track of a full call and nothing else. When there is a
  GPU, the whole pipeline also runs on the first one and must give the CPU's
  notes (95 % of them within 20 ms, the same drum model, the drum-hit count within 5 %). One to three minutes on 4 to
  8 cores. They run when `DETTATO_TEST_MODEL` names the GGUF, by its full path (the tests do not run from the source
  directory), and are skipped otherwise:

```bash
python3 py/fetch.py models/                       # from the repository root: dettato-f16.gguf, sha256 checked
cd cpp && DETTATO_TEST_MODEL=$PWD/../models/dettato-f16.gguf ctest --preset cpu
```

CI runs the `[pure]` tests on Linux (GCC, Clang), macOS (arm64, Metal) and Windows (MSVC, without and with the Vulkan
backend), and the `[model]` tests on Linux, macOS and the Windows Vulkan build. No CI machine has a GPU ggml can use,
so everywhere the GPU test skips and the networks run on the CPU: the macOS runners' GPU (Apple's paravirtual device)
cannot run ggml-metal's matmuls, and there the Auto test checks the fall-back to the CPU; the Windows runners have no
Vulkan device, and no Vulkan loader either once the SDK comes from the cache, which is the case the delay-loaded
`vulkan-1.dll` and the loader check are for. Linux also builds
the Vulkan backend. The GPU test itself runs on the development machine (an RTX
5060).

## Parity with the PyTorch package

The networks were ported stage by stage against the Python package, and the tools that did it are here. Results:
`docs/PARITY.md`.

1. Check out the reference package at the commit the GGUF records (`dettato.reference_commit`):
   `git clone https://github.com/kobimusic/dettato ~/dettato-ref && git -C ~/dettato-ref checkout c4c52e0`.
   `py/dettato_ref.py` puts it on `sys.path` (set `DETTATO_REF` for another location). Python needs `torch numpy scipy
   soxr soundfile safetensors huggingface_hub gguf`.
2. Convert the weights in float32: `python py/convert.py models/dettato-f32.gguf --dtype f32`.
3. Dump the reference tensors on the CPU in float32. The fixtures are cut from recordings you provide (the ones behind
   `docs/PARITY.md` are not redistributable):
   ```bash
   python py/dump_refs.py testdata/refs --audio MIX.wav                         # 30 s mix + a synthetic tone
   python py/dump_refs_evidence.py testdata/refs_evidence --fixtures mix
   python py/dump_refs_grouper.py testdata/refs_grouper --fixtures mix,detuned
   python py/dump_refs_drums.py testdata/refs_drums --audio SONG44K.wav [--pop POP44K.wav]
   ```
   `DUMP_THREADS` sets torch's threads (default 16). The dumps hold more than the tools read (every layer of one
   window, the decode's intermediate labels), for finding where a difference starts.
4. Compare stage by stage:
   ```bash
   build/tools/dettato_parity          models/dettato-f32.gguf testdata/refs/mix --device cpu
   build/tools/dettato_parity_evidence models/dettato-f32.gguf testdata/refs_evidence/mix --device cpu
   build/tools/dettato_parity_grouper  models/dettato-f32.gguf testdata/refs_grouper/mix --device cpu
   build/tools/dettato_parity_drums    models/dettato-f32.gguf testdata/refs_drums/mix30 --device cpu
   ```
   Each runs its stage with the classes the pipeline uses and compares what every step and every network produces
   (features, hidden states, logits, probabilities) with the reference by relative L2 error, and the discrete outputs
   (notes, hits, tracks) one by one. It ends with `all checks passed` or the number of failed checks; a stage whose
   reference files a fixture lacks is skipped, and says so.

The standard the port is held to is agreement within a tolerance, not the same bits: the host code follows the
package's maths on the standard library, not the order of its arithmetic. On the CPU with f32 weights:

- what the networks compute: within 1e-4 relative L2 of PyTorch (measured: ~1e-6; the transcriber's tool allows 1e-3);
- what a stage decides from it (the repairer's candidates and notes, the tracks the grouper's decode makes of the
  reference's predictions): the reference's but for at most 1 in 200, the decisions that sit on a threshold or between
  two clusters; a drum hit's velocity at most one step of its rounding (0.001) away;
- the tracks from the grouper's own features and predictions: an adjusted Rand index of at least 0.95 against the
  reference's (the decode is a clustering: a few notes that move can change which clusters merge);
- what the package quantises: the repairer's int8 evidence at most 1 in 10,000 one step away; the grouper's int8 taps at
  most 1 in 100 one step away and their scales within 1e-3, because the package averages those taps in float16 and
  this library in float32; the transcriber's averaged hidden states, which the package accumulates in float16, within
  5e-3.

Where the inputs differ, a stage is held to agreement as well:

- with our resampler in place of the reference's (soxr): at least 95% of the drum hits in common, and a track
  assignment with an adjusted Rand index of at least 0.95;
- on a GPU with the f16 GGUF (`--device gpu`; Vulkan rounds f32 matmul inputs through f16): the drum tool allows 1e-2 on
  the tensors and asks for 98% of the hits, the grouper tool reports its tensors and asks for a Rand index of 0.90
  (measured: 0.946 to 1.000; on the 4-min song a tracklet of 60 notes goes to other tracks in one stage or the
  other),
  and `dettato_parity_evidence` takes `--report`, which prints the comparisons without failing on them.
  `dettato_parity` keeps its CPU standard, which the GPU misses: 738 of 744 notes on the 30 s mix (the rest sit on a
  decision threshold) and two probability maps at 1.01e-3 and 1.04e-3.

## End to end and the benchmark

- `py/bench/compare_e2e.py CPP.mid PY.mid`: note and drum-hit F1, the track lists and the adjusted Rand index of the track
  assignment between the C++ output and the package's for one recording.
- `py/bench/run_cpp_sets.sh` and `py/bench/score.py`: the benchmark sets (`docs/BENCHMARK.md`).
