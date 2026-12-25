#pragma once

namespace dtt
{

/** What can go wrong between loading a checkpoint and returning notes. */
enum class Error {
    FileNotFound,
    InvalidCheckpoint, // not a GGUF, not a dettato one, or one that lacks something the networks need
    UnsupportedCheckpointVersion, // a dettato GGUF of a format version this build does not read
    DeviceUnavailable, // the device does not exist, cannot be started, or cannot run one of the networks
    OutOfMemory, // the device's memory or the host's
    Cancelled, // should_cancel returned true
    InvalidArgument,
    Internal, // a bug in the library, not a problem with the input
    UnsupportedCpu, // the CPU lacks the instruction set of every CPU variant of the build (ggs::cpuVariant)
};

/** @return A short description, for logs. */
const char* describe(Error e);

} // namespace dtt
