#include "dettato/error.hpp"

namespace dtt
{

const char* describe(Error e)
{
    switch (e) {
        case Error::FileNotFound:
            return "model file not found";
        case Error::InvalidCheckpoint:
            return "not a dettato checkpoint";
        case Error::UnsupportedCheckpointVersion:
            return "checkpoint is for another version of dettato.cpp";
        case Error::DeviceUnavailable:
            return "the compute device cannot be used";
        case Error::OutOfMemory:
            return "out of memory";
        case Error::Cancelled:
            return "cancelled";
        case Error::InvalidArgument:
            return "invalid argument";
        case Error::Internal:
            return "internal error";
        case Error::UnsupportedCpu:
            return "the CPU lacks an instruction set this build needs";
    }

    return "unknown error";
}

} // namespace dtt
