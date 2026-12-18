#include "picar/protocol.hpp"

#include <nlohmann/json.hpp>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using Json = nlohmann::json;
void require(bool truth, const char* message) { if (!truth) throw std::runtime_error(message); }
Json sample() {
    return {{"type", "observation"}, {"version", 1}, {"session", "sample"}, {"seq", 1},
        {"ts_ms", 1000.0}, {"vision_seq", 1}, {"vision_ts_ms", 990.0}, {"width", 640},
        {"height", 480}, {"target_valid", true}, {"target_x", 350.0}, {"area", 3000.0},
        {"distance_seq", 1}, {"distance_ts_ms", 985.0}, {"distance_valid", true},
        {"distance_cm", 100.0}, {"armed", false}, {"latched", false}, {"fault", false},
        {"reason", "disarmed"}, {"mode", "drive"}};
}
void reject(const std::string& text) {
    bool rejected = false;
    try { picar::parse_observation(text); } catch (const std::exception&) { rejected = true; }
    require(rejected, "invalid wire frame accepted");
}
} // namespace
int main() {
    try {
        const auto observation = picar::parse_observation(sample().dump());
        require(observation.seq == 1 && observation.target_valid && observation.distance_cm == 100,
                "valid observation did not parse");
        const std::vector<std::function<void(Json&)>> mutations = {
            [](Json& j) { j["seq"] = true; }, [](Json& j) { j["seq"] = -1; },
            [](Json& j) { j["seq"] = 1.0; }, [](Json& j) { j["seq"] = 0; },
            [](Json& j) { j["seq"] = "1"; }, [](Json& j) { j["seq"] = 1e30; },
            [](Json& j) { j["version"] = 1.0; }, [](Json& j) { j["version"] = true; },
            [](Json& j) { j["version"] = 2; }, [](Json& j) { j["type"] = "command"; },
            [](Json& j) { j["target_valid"] = 1; }, [](Json& j) { j["armed"] = 0; },
            [](Json& j) { j["distance_cm"] = "100"; }, [](Json& j) { j["distance_cm"] = true; },
            [](Json& j) { j["distance_cm"] = nullptr; }, [](Json& j) { j["width"] = 640.0; },
            [](Json& j) { j["width"] = -1; }, [](Json& j) { j["width"] = 100000; },
            [](Json& j) { j["session"] = ""; }, [](Json& j) { j["session"] = "line\nbreak"; },
            [](Json& j) { j["session"] = std::string(129, 'x'); },
            [](Json& j) { j.erase("area"); }, [](Json& j) { j["extra"] = 1; },
            [](Json& j) { j["area"] = Json::array(); }
        };
        for (const auto& mutation : mutations) { auto j = sample(); mutation(j); reject(j.dump()); }
        auto duplicate = sample().dump();
        duplicate.insert(1, "\"seq\":1,"); reject(duplicate);
        reject("{\"a\":1,\"a\":1}"); reject("{\"x\":{\"a\":1,\"a\":1}}");
        reject("{}"); reject("[]"); reject(sample().dump() + "{}");
        reject("{\"distance_cm\":NaN}"); reject("{\"distance_cm\":Infinity}");
        reject(std::string(4096, ' '));
        auto overflow = sample().dump();
        const auto position = overflow.find("\"distance_cm\":100.0");
        require(position != std::string::npos, "test fixture invalid");
        overflow.replace(position, std::string("\"distance_cm\":100.0").size(), "\"distance_cm\":1e999");
        reject(overflow);
        picar::Command command; command.session = "sample"; command.seq = 1; command.obs_seq = 1;
        const auto encoded = picar::encode_command(command);
        require(encoded.back() == '\n' && Json::parse(encoded).at("state") == "DISARMED",
                "command encoding invalid");
        std::cout << "PASS strict observation schema, duplicate keys, nonfinite values, command encoding\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << "FAIL " << error.what() << '\n'; return 1; }
}
