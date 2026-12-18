#pragma once

#include "picar/control.hpp"

#include <string>

namespace picar {
Config load_config(const std::string& path);
Observation parse_observation(const std::string& line);
std::string encode_command(const Command& command);
} // namespace picar
