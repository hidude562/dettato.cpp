include(FetchContent)

# Catch2 is built here and must match ggml-static's iterator debug level, which reaches only the targets that link it.
if(GGS_VULKAN AND MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    add_compile_definitions(_ITERATOR_DEBUG_LEVEL=0)
endif()

# Pinned by commit, like ggml: a tag can move.
FetchContent_Declare(Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG        b3fb4b9feafcd8d91c5cb510a4775143fdbef02f   # v3.11.0
)
FetchContent_MakeAvailable(Catch2)

add_executable(dettato_tests
    test_api.cpp
    test_decode.cpp
    test_dsp.cpp
    test_io.cpp
    test_parallel.cpp
    # what test_io.cpp tests: the command line tool's WAV reader and MIDI writer
    ../tools/io/midi.cpp
    ../tools/io/wav.cpp
)
target_link_libraries(dettato_tests PRIVATE dettato_ggml Catch2::Catch2WithMain)
# ../src: what test_decode.cpp, test_dsp.cpp and test_parallel.cpp test is not in the public API.
# ../tools: the tool's io/.
target_include_directories(dettato_tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src ${CMAKE_CURRENT_SOURCE_DIR}/../tools
)

ggs_add_metal_library(dettato_tests)

# The [model] tests run when DETTATO_TEST_MODEL names a dettato GGUF (environment variable), and skip otherwise.
add_test(NAME dettato_tests COMMAND dettato_tests --skip-benchmarks)
set_tests_properties(dettato_tests PROPERTIES SKIP_RETURN_CODE 4)
