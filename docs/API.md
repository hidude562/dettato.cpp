# API

Everything is in `cpp/include/dettato/dettato.hpp`, namespace `dtt`. It includes `dettato/error.hpp`, the error codes, and
ggml-static's `ggml_static/device.hpp` and `ggml_static/log.hpp`, the devices and the log callback, namespace `ggs`.
The shape follows muscriptor.cpp's `msl::Transcriber`: a static `load()` returning `std::expected`, a blocking
`transcribe()`, options structs with `should_cancel` and `on_progress` callbacks, a device list, and a log callback.

```c++
#include "dettato/dettato.hpp"

auto p = dtt::Pipeline::load("dettato-f16.gguf");
if (!p) {
    log(dtt::describe(p.error()));
    return;
}
dtt::TranscribeOptions o;
o.on_progress = [](const dtt::Progress& pr) { setProgress(pr.overall); };
o.should_cancel = [&] { return cancelRequested.load(); };
auto r = p->transcribe(samples, 44100.0, o);
if (!r) {
    log(dtt::describe(r.error()), p->lastErrorMessage());
    return;
}
for (const dtt::Note& n : r->notes) {
    const dtt::Track& t = r->tracks[n.track];
    // t.name, t.program, t.is_drum; n.onset, n.offset (s), n.pitch, n.velocity
}
```

## Devices

`ggs::availableDevices()`, from ggml-static, lists the GPUs ggml finds (Metal, or Vulkan devices in the loader's order), then the CPU, always
last. Each `Device` has a `name`, a `backend` (`"Metal"`, `"Vulkan"` or `"CPU"`), `integrated` and `memory_total`
(bytes, 0 when unknown). The list is built once per process; the first call can take a second (the Vulkan loader). On
Windows and Linux, a build with the Vulkan backend on a machine without a Vulkan loader lists the CPU alone.

`LoadOptions::device` is an index into that list. Left empty, `load()` picks the first discrete GPU, else the first
integrated one, else the CPU; when that GPU cannot run one of the networks, cannot start or has no room for the weights,
it loads on the CPU instead and `error_detail` says why. A device chosen by index is never swapped: it loads there or
fails.

`LoadOptions::n_threads` is the one thread count: the CPU backend's, and the most any stage of the host code starts.
Stages that overlap start theirs side by side: the front end of the next windows, the network and the bookkeeping of the
last ones, and on a GPU the drums. 0 = the performance cores on a Mac, half the logical CPUs elsewhere, and not all of
them: ggml's threads wait for each other at every graph node, so a slow or shared core holds all of them back, and a
plugin's host needs cores of its own.

## Loading

`Pipeline::load(path, options)` reads the GGUF (all four networks) and uploads the weights: 74 MB in f16, about a second.
Errors:

| `Error` | when |
|---|---|
| `FileNotFound` | no file at `path` |
| `InvalidCheckpoint` | not a GGUF, or not a dettato one, or a tensor is missing or cut short |
| `UnsupportedCheckpointVersion` | a dettato GGUF of another format version (this library reads version 1) |
| `DeviceUnavailable` | the device index is out of range, the backend cannot start, or it cannot run one of the networks' operations |
| `OutOfMemory` | no room for the weights or a network's compute buffer, on the device or the host |
| `UnsupportedCpu` | the CPU has the instruction set of none of the CPU variants of the build (`GGS_CPU_VARIANTS`), or not of the one `GGS_CPU_VARIANT` names |
| `Cancelled` | `should_cancel` returned true |
| `Internal` | anything else. Auto does not retry it on the CPU |

`load()` and `transcribe()` do not throw: whatever is thrown inside them comes back as one of these, also by a worker
thread or by a callback (`should_cancel` aside, which must not throw: ggml calls it from inside a graph on the CPU).

`load()` builds the graphs of all four networks and asks the device about every operation in them, so a device that
cannot run one is found here and not in the middle of a `transcribe()`.

`LoadOptions::error_detail`, when set, receives the reason for a failure (for instance the ggml operation a device cannot
run), for logs.

On a GPU, the pipeline creates two backend instances on the device: the drum model runs on the second one while the
evidence repairer and the grouper use the first. Their weights are shared.

## Transcribing

`transcribe(mono, sample_rate, options)` takes the whole recording as mono float32 at its own rate (any rate from 16 kHz;
downmix stereo first). Samples that are not finite (a damaged file) are read as silence, and an empty or very short
signal gives an empty transcription, not an error. It returns a `Transcription`:

- `tracks`: the pitched instrument tracks, largest first, then the drum track if there are drums. Each has a `name`
  ("piano", "alto sax", ...), a General MIDI `program` and `is_drum`.
- `notes`: every note, sorted by onset, with `onset` / `offset` in seconds from the start of the signal, `pitch` (MIDI;
  the GM percussion key for drums), `velocity` (1-127) and `track`. dettato does not predict the loudness of pitched
  notes: their velocity is the note's confidence mapped to 20-127, as in the package. The drum model predicts its hits'
  velocities.
- `tuning_cents`: the recording's offset from A440 in cents, positive when it is sharp. When it is clearly off, the networks read the audio
  retuned to A440 and the times are mapped back, so the notes are in the recording's time but at the nearest
  equal-tempered pitch.
- `drum_model`: `"drum-kit"` or `"orchestral"` (the drum model routes the recording to one of the two), empty when the
  drums did not run.
- `notes_transcribed`, `notes_dropped`, `notes_inserted`: what the evidence repairer did.

`TranscribeOptions`:

- `pitched`: run the transcriber, the evidence repairer and the grouper, which give the pitched notes and their
  instrument tracks. With `pitched = false` a call transcribes the drums only: it skips those three models, reports
  the one stage `Drums`, and takes the drum model's time alone (2 s of the 12 s of a 4-min song on an RTX 5060).
  `tuning_cents` and the repairer's counts are then 0. All four models are loaded either way.
- `drums`: run the drum model. It reads the 7.8-20 kHz band, so it only runs when `sample_rate` is at least 40 kHz.
  Below that, there is no drum track.
- `should_cancel`: returning true ends the call with `Error::Cancelled`. Polled between the stages, before every
  network call, after each batch of windows, in the drum model's host steps, and on the CPU also inside the networks at
  every graph node, so keep it cheap (reading a flag). The drums run on a second thread on a GPU and poll it too, but it
  is never called from two threads at once. A cancel returns once the network call in flight on each thread has
  finished: measured 0.0-0.1 s on the CPU and on an RTX 5060, in every stage. On a slower or busy GPU one call can take
  seconds.
- `on_progress`: `Progress{stage, stage_fraction, overall}`, reported per batch of windows in the transcriber and the
  grouper. The stages are `Transcribing` (the tuning check and the
  transcriber), `Repairing`, `Grouping` and `Drums`; `overall` weights them by their typical share of the time on a GPU
  and never goes backwards.

Errors: `InvalidArgument` for a sample rate below 16 kHz (or not finite), `Cancelled`, `OutOfMemory`, `Internal` for
anything else; `lastErrorMessage()` has the reason. The pipeline can be used again after any of them. After an
`OutOfMemory` on a GPU, a pipeline loaded on the CPU may still have the room.

## Threads and memory

One `transcribe()` at a time per `Pipeline`; separate `Pipeline`s are independent. `transcribe()` is blocking (about 12 s
for a 4-min song on an RTX 5060, a few minutes on a CPU), so a plugin calls it from a worker thread.

Peak memory of one transcription with `dettato_cli` (measured, f16 weights), by the length of the recording:

| | 1 min | 4 min | 15 min | 30 min | 60 min |
|---|---|---|---|---|---|
| RTX 5060 (Vulkan): the process | 1.0 GB | 1.4 GB | 2.9 GB | 5.2 GB | 8.7 GB |
| RTX 5060 (Vulkan): on the GPU | 1.1 GB | 1.3 GB | 1.3 GB | 1.3 GB | 1.8 GB |
| CPU: the process | 1.1 GB | 1.4 GB | 2.5 GB | 4.1 GB | 7.4 GB |

That is about 1 GB plus 0.11 to 0.13 GB for every minute. `transcribe()` takes a whole recording and nothing in the
library bounds its length, so a host that has to bound the memory bounds the length: 20 minutes need under 4 GB, an
hour 7 to 9. Two runs of one long recording can differ by half a gigabyte on a GPU, where the drum model runs alongside
the grouper and the peak is where the two overlap; on the CPU they run one after the other, which is why it peaks lower.
(The 60 minutes take 205 s on the RTX 5060 and 43 minutes on the CPU.)

What grows with the length of the recording: the grouper's store of the transcriber's taps around note onsets (about
60 MB a minute, the largest part), the evidence repairer's store of hidden states around candidate notes (about 15 MB a
minute), the transcriber's output maps (13 MB a minute), the audio at 16 kHz, and the drum model, whose features and
trunk and adapter graphs span the whole song (the audio it reads is dropped once its features are made). The two stores
are filled by the one transcriber pass and are needed until the repairer and the grouper have read them.

On the CPU the networks' compute buffers are host memory (about 0.5 GB each for the transcriber and the grouper, more
for the drums on a long song), so the pipeline frees each one after its stage.

## Logging

The library writes nothing to stdout or stderr. `ggs::setLogCallback(callback, max_level)`, from ggml-static, installs a sink for its messages,
each one line prefixed `dettato: `:

| `LogLevel` | what |
|---|---|
| `Error` | why a `load()` or a `transcribe()` failed |
| `Warn` | why Auto passed over the GPU and loaded on the CPU; a note repaired without its hidden states (a bug) |
| `Debug` | the wall time of every stage of a `transcribe()`, and what the grouper's store kept |

It is process-global, the last call wins, `max_level` (default `Warn`) drops anything
less severe, and an empty callback restores silence. Call it before loading a model. The callback must be safe to call
from several threads at once: on a GPU the drum stage runs on a thread of its own, alongside the other stages.

ggml's own messages come through the same sink, without the prefix, and so do those of any other library built on
ggml-static. Without a callback ggml is silent too. (ggml's Vulkan backend writes some errors and warnings straight to
`std::cerr`, bypassing the hook.)

`dettato_cli --verbose` prints the log at `Debug`.

The library reads no environment variables. ggml-static reads `GGS_CPU_VARIANT`, for testing. ggml reads its own: `GGML_NO_BACKTRACE=1` makes a failed ggml assertion
print its message instead of trying to attach a debugger.
