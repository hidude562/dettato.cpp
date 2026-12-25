# Building

## Requirements

- CMake 3.24 or later, and Python 3 for `py/fetch.py` (standard library only).
- A C++23 compiler and standard library with `std::expected`: GCC 13+, Clang 19+ (with GCC's libstdc++, older Clang
  versions do not get `std::expected`; with libc++, Clang 17+), Apple Clang 15+ (Xcode 15), or MSVC 19.38+ (Visual
  Studio 2022 17.8).
- For the GPU: the Vulkan SDK (headers, loader, SPIR-V headers and `glslc`; on Ubuntu
  `apt install libvulkan-dev spirv-headers glslc`). Without it, the CPU backend is built.
- On an Apple Silicon Mac: Xcode with its Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`), which configuring checks for.
  Without the toolchain, `-DGGS_METAL_PRECOMPILED=OFF` compiles the shaders at run time and `-DGGS_METAL=OFF` builds for
  the CPU only.

[ggml-static](https://github.com/DamRsn/ggml-static) is fetched at configure time (pinned by commit) and fetches ggml, and Catch2 v3.11.0 when the tests are built.

## Presets

Run from `cpp/`:

```bash
cmake --preset release && cmake --build --preset release
ctest --preset release
```

| Preset | What |
|---|---|
| `release` | Release, the default GPU backend: Metal on Apple Silicon, Vulkan when the SDK is found, else CPU only |
| `cpu` | Release, CPU only |
| `debug` | Debug |
| `macos-arm64`, `macos-x86_64` | One architecture per build tree (a universal build is two trees and `lipo`) |
| `windows-x64` | MSVC or clang-cl |

Build trees go next to `cpp/` (`build`, `build-cpu`, ...). Without presets: `cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release`.

## Options

| Option | Default | |
|---|---|---|
| `DETTATO_BUILD_TOOLS` | ON at top level | `dettato_cli`, `dettato_bench` and the parity tools |
| `DETTATO_BUILD_TESTS` | ON at top level | `dettato_tests` (Catch2) |
| `FETCHCONTENT_SOURCE_DIR_GGML_STATIC` | | a local ggml-static checkout instead of fetching it |

ggml-static's own options choose the backends and the CPU instruction sets: `GGS_VULKAN`, `GGS_METAL`,
`GGS_CPU_VARIANTS`, `GGS_NATIVE` and others
([list](https://github.com/DamRsn/ggml-static/blob/main/docs/BUILDING.md#options)). A parent project that adds
ggml-static first chooses for all its libraries.

## Using it from another CMake project

The library is the static target `dettato_ggml`. A host includes one header, `dettato/dettato.hpp`.

```cmake
add_subdirectory(third_party/dettato.cpp/cpp)
target_link_libraries(my_app PRIVATE dettato_ggml)
ggs_add_metal_library(my_app)
```

`ggs_add_metal_library` ships the precompiled Metal shaders with the executable or the bundle, and does nothing elsewhere.

A binary can only hold one copy of ggml. To use dettato.cpp with another library built on ggml-static, such as
muscriptor.cpp, add ggml-static before both and they share it.

`DETTATO_BUILD_TOOLS` and `DETTATO_BUILD_TESTS` default to OFF under `add_subdirectory`.

## Notes per platform

- **Linux**: tested with Vulkan on an NVIDIA RTX 5060 and on Intel Arc integrated graphics (Mesa), and with the CPU
  backend. On x86-64 the CPU backend takes the instruction set of the compiler flags, which is slow
  by default: see [ggml-static](https://github.com/DamRsn/ggml-static/blob/main/docs/BUILDING.md#x86-instruction-sets)
  for `GGS_CPU_VARIANTS` and `GGS_NATIVE`.
- **macOS**: CI builds the Metal backend on Apple Silicon, but GitHub's runners expose Apple's paravirtual GPU, which has
  no simdgroup operations, so ggml-metal runs no matmul there: the model tests run on the CPU (and check that Auto falls
  back to it). The first run on an Apple Silicon Mac (by Oli Larkin) found that the drum model's attention uses
  16-channel heads, below the smallest head size ggml-metal's flash attention supports (32), so with drums (audio at
  40 kHz or more) a transcription failed on Metal. His fix (pull request #1) pads those heads to 32 on every backend; the
  output on the CPU and on Vulkan is unchanged. The transcriber uses ggml's flash attention where the backend supports it
  and the explicit softmax otherwise; the repairer's heads are 32 wide and use it on every backend, like the drum
  model's.
- **Windows**: CI builds with MSVC, CPU only and with the Vulkan backend (Vulkan SDK 1.4.363, Ninja, from a Visual
  Studio developer prompt so that ggml's shader generator finds `cl`), and with clang-cl and lld-link, which is how
  NeuralNote builds it. It runs the tests on the CPU; Vulkan has not
  run on a Windows GPU yet. ggml-static delay-loads `vulkan-1.dll` and checks for it before the first Vulkan
  call, so a Vulkan build still starts, on the CPU, on a machine without Vulkan.
