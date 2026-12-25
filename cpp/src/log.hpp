#pragma once

#include <string_view>

#include <ggml_static/log.hpp>

namespace dtt
{

using ggs::logEnabled;
using ggs::LogLevel;

/** One message of the library's own, without the prefix and the newline, which are added here. */
inline void logMessage(LogLevel level, std::string_view text)
{
    ggs::logMessage(level, "dettato", text);
}

} // namespace dtt
