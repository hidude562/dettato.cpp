cmake_minimum_required(VERSION 3.24)
project(dettato_ggml VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(DETTATO_BUILD_TOOLS "Build the CLI, parity and benchmark tools" ${PROJECT_IS_TOP_LEVEL})
option(DETTATO_BUILD_TESTS "Build the test suite (fetches Catch2)" ${PROJECT_IS_TOP_LEVEL})

# --- ggml -----------------------------------------------------------------
#
# ggml-static brings ggml, its build settings and the device selection. A parent project that adds its own first shares
# it with every library that uses it, as a binary can hold only one ggml. To use a local checkout, configure with
#   -DFETCHCONTENT_SOURCE_DIR_GGML_STATIC=/path/to/ggml-static
set(DETTATO_GGML_STATIC_COMMIT 68c7ff33994d9fd751bc05b105823fef14d65811)

if(NOT TARGET ggml_static)
    include(FetchContent)
    FetchContent_Declare(ggml_static
        GIT_REPOSITORY https://github.com/DamRsn/ggml-static.git
        GIT_TAG        ${DETTATO_GGML_STATIC_COMMIT})
    FetchContent_MakeAvailable(ggml_static)
endif()

ggs_require_api(1)

# --- the library ----------------------------------------------------------
# What a transcription needs at run time and nothing else, in the order the stages run. The tools and the tests have
# their own lists (tools/, tests/).
add_library(dettato_ggml STATIC
    src/pipeline.cpp
    src/error.cpp
    src/backend.cpp
    src/graph.cpp
    src/model_file.cpp
    src/dsp/resample.cpp
    src/dsp/stft.cpp
    src/transcriber/hcqt.cpp
    src/transcriber/lanenet.cpp
    src/transcriber/transcriber.cpp
    src/transcriber/decode.cpp
    src/evidence/hidden_store.cpp
    src/evidence/features.cpp
    src/evidence/net.cpp
    src/evidence/repair.cpp
    src/evidence/evidence.cpp
    src/grouper/retune.cpp
    src/grouper/front.cpp
    src/grouper/notenet.cpp
    src/grouper/decode.cpp
    src/grouper/grouper.cpp
    src/drums/features.cpp
    src/drums/gru_host.cpp
    src/drums/nets.cpp
    src/drums/decode.cpp
    src/drums/drums.cpp
)
target_include_directories(dettato_ggml
    PUBLIC  include
    PRIVATE src third_party/pocketfft)
target_link_libraries(dettato_ggml PUBLIC ggml_static)
target_compile_features(dettato_ggml PUBLIC cxx_std_23)

if(MSVC)
    target_compile_options(dettato_ggml PRIVATE /W4 /utf-8 /bigobj)
    target_compile_definitions(dettato_ggml PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
    target_compile_options(dettato_ggml PRIVATE -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)
endif()

ggs_check_cpu_baseline(dettato_ggml)

if(DETTATO_BUILD_TOOLS)
    add_subdirectory(tools)
endif()

if(DETTATO_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
