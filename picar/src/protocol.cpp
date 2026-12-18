#include "picar/protocol.hpp"
#include "picar/framing.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>

namespace picar {
namespace {
using Json = nlohmann::json;

Json strict_json(const std::string& input) {
    std::map<int, std::set<std::string>> keys;
    auto callback = [&keys](int depth, Json::parse_event_t event, Json& parsed) {
        if (depth > 16) throw std::runtime_error("JSON nesting exceeds limit");
        if (event == Json::parse_event_t::object_start) keys[depth + 1].clear();
        if (event == Json::parse_event_t::key &&
            !keys[depth].insert(parsed.get<std::string>()).second)
            throw std::runtime_error("duplicate JSON key");
        if (event == Json::parse_event_t::object_end) keys.erase(depth + 1);
        return true;
    };
    Json result = Json::parse(input, callback);
    if (!result.is_object()) throw std::runtime_error("JSON object required");
    return result;
}

double number(const Json& object, const char* key) {
    const auto& value = object.at(key);
    if (!value.is_number()) throw std::runtime_error(std::string(key) + " must be numeric");
    const double result = value.get<double>();
    if (!std::isfinite(result)) throw std::runtime_error(std::string(key) + " must be finite");
    return result;
}

std::uint64_t integer(const Json& object, const char* key, std::uint64_t maximum) {
    const auto& value = object.at(key);
    if (!value.is_number_integer() ||
        (value.is_number_integer() && !value.is_number_unsigned() && value.get<std::int64_t>() < 0))
        throw std::runtime_error(std::string(key) + " must be a nonnegative integer");
    const auto result = value.get<std::uint64_t>();
    if (result > maximum) throw std::runtime_error(std::string(key) + " is out of range");
    return result;
}

bool boolean(const Json& object, const char* key) {
    const auto& value = object.at(key);
    if (!value.is_boolean()) throw std::runtime_error(std::string(key) + " must be boolean");
    return value.get<bool>();
}

std::string string(const Json& object, const char* key, std::size_t maximum) {
    const auto& value = object.at(key);
    if (!value.is_string()) throw std::runtime_error(std::string(key) + " must be a string");
    const auto result = value.get<std::string>();
    if (result.empty() || result.size() > maximum ||
        result.find_first_of("\r\n\0", 0, 3) != std::string::npos)
        throw std::runtime_error(std::string(key) + " has invalid string length/content");
    return result;
}
} // namespace

Config load_config(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open configuration: " + path);
    std::string bytes;
    char chunk[4096];
    while (file.read(chunk, sizeof(chunk)) || file.gcount() > 0) {
        bytes.append(chunk, static_cast<std::size_t>(file.gcount()));
        if (bytes.size() > 65536) throw std::runtime_error("configuration exceeds 64 KiB");
    }
    if (file.bad()) throw std::runtime_error("configuration read failed");
    const auto j = strict_json(bytes);
    Config c;
    c.socket_path = string(j, "socket_path", 107);
    c.mode = string(j, "mode", 16);
    c.log_dir = string(j, "log_dir", 1024);
    c.stop_distance_cm = number(j, "stop_distance_cm");
    c.slow_distance_cm = number(j, "slow_distance_cm");
    c.distance_min_cm = number(j, "distance_min_cm");
    c.distance_max_cm = number(j, "distance_max_cm");
    c.motor_forward = number(j, "motor_forward");
    c.motor_limit = number(j, "motor_limit");
    c.steering_kp = number(j, "steering_kp");
    c.steering_sign = number(j, "steering_sign");
    c.steering_limit_deg = number(j, "steering_limit_deg");
    c.steering_smoothing = number(j, "steering_smoothing");
    c.max_target_error = number(j, "max_target_error");
    c.required_detections = static_cast<unsigned>(integer(j, "required_detections", 1000));
    c.command_timeout_ms = number(j, "command_timeout_ms");
    c.vision_timeout_ms = number(j, "vision_timeout_ms");
    c.distance_timeout_ms = number(j, "distance_timeout_ms");
    c.observation_timeout_ms = number(j, "observation_timeout_ms");
    c.observation_hz = number(j, "observation_hz");
    c.min_area_px = number(j, "min_area_px");
    c.validate();
    return c;
}

Observation parse_observation(const std::string& line) {
    if (line.size() >= LineFramer::max_frame_bytes)
        throw std::runtime_error("observation exceeds frame limit");
    const auto j = strict_json(line);
    static const std::set<std::string> expected = {
        "type", "version", "session", "seq", "ts_ms", "vision_seq", "vision_ts_ms",
        "width", "height", "target_valid", "target_x", "area", "distance_seq",
        "distance_ts_ms", "distance_valid", "distance_cm", "armed", "latched", "fault",
        "reason", "mode"};
    if (j.size() != expected.size()) throw std::runtime_error("wrong observation fields");
    for (const auto& item : j.items())
        if (!expected.count(item.key())) throw std::runtime_error("unknown observation field");
    if (string(j, "type", 32) != "observation" || integer(j, "version", 1) != 1)
        throw std::runtime_error("unknown protocol type/version");
    Observation o;
    o.session = string(j, "session", 128);
    o.seq = integer(j, "seq", std::numeric_limits<std::uint64_t>::max() - 1);
    if (o.seq == 0) throw std::runtime_error("zero observation sequence");
    o.ts_ms = number(j, "ts_ms");
    o.vision_seq = integer(j, "vision_seq", std::numeric_limits<std::uint64_t>::max() - 1);
    o.vision_ts_ms = number(j, "vision_ts_ms");
    o.width = static_cast<int>(integer(j, "width", 8192));
    o.height = static_cast<int>(integer(j, "height", 8192));
    o.target_valid = boolean(j, "target_valid");
    o.target_x = number(j, "target_x");
    o.area = number(j, "area");
    o.distance_seq = integer(j, "distance_seq", std::numeric_limits<std::uint64_t>::max() - 1);
    o.distance_ts_ms = number(j, "distance_ts_ms");
    o.distance_valid = boolean(j, "distance_valid");
    o.distance_cm = number(j, "distance_cm");
    o.armed = boolean(j, "armed");
    o.latched = boolean(j, "latched");
    o.fault = boolean(j, "fault");
    o.reason = string(j, "reason", 256);
    o.mode = string(j, "mode", 16);
    return o;
}

std::string encode_command(const Command& command) {
    if (!std::isfinite(command.ts_ms) || !std::isfinite(command.steering_deg) ||
        !std::isfinite(command.motor)) throw std::runtime_error("nonfinite output");
    const Json j = {{"type", "command"}, {"version", 1}, {"session", command.session},
        {"seq", command.seq}, {"ts_ms", command.ts_ms}, {"obs_seq", command.obs_seq},
        {"action", command.action}, {"steering_deg", command.steering_deg},
        {"motor", command.motor}, {"state", state_name(command.state)}, {"reason", command.reason}};
    const auto line = j.dump() + '\n';
    if (line.size() > LineFramer::max_frame_bytes) throw std::runtime_error("oversize output");
    return line;
}
} // namespace picar
