# The command line tool uses the public API only. Its WAV reader and MIDI writer (io/) are its own, not the library's.
add_executable(dettato_cli
    cli.cpp
    io/midi.cpp
    io/wav.cpp
)
target_link_libraries(dettato_cli PRIVATE dettato_ggml)
target_include_directories(dettato_cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
ggs_add_metal_library(dettato_cli)

# The benchmark and the parity tools run the stages one by one, which the public API does not expose, so they include
# the library's internal headers (../src).
set(DETTATO_STAGE_TOOLS
    bench
    parity
    parity_evidence
    parity_grouper
    parity_drums
    resample_test
)
foreach(name ${DETTATO_STAGE_TOOLS})
    add_executable(dettato_${name} ${name}.cpp)
    target_link_libraries(dettato_${name} PRIVATE dettato_ggml)
    target_include_directories(dettato_${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../src)
    ggs_add_metal_library(dettato_${name})
endforeach()
