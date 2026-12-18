#include "picar/avoidance.hpp"
#include "picar/framing.hpp"
#include "picar/protocol.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <map>
#include <set>
#include <nlohmann/json.hpp>

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace {
// Kept separate from the target controller: this experiment has no visual gate.
picar::AvoidanceConfig load_avoidance_config(const std::string& path) {
    using Json = nlohmann::json;
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open avoidance config: " + path);
    std::string text;
    char chunk[4096];
    while (file.read(chunk, sizeof(chunk)) || file.gcount() > 0) {
        text.append(chunk, static_cast<std::size_t>(file.gcount()));
        if (text.size() > 65536) throw std::runtime_error("oversize avoidance config");
    }
    if (file.bad()) throw std::runtime_error("avoidance config read failed");
    std::map<int, std::set<std::string>> keys;
    auto callback = [&keys](int depth, Json::parse_event_t event, Json& parsed) {
        if (depth > 16) throw std::runtime_error("excessive config nesting");
        if (event == Json::parse_event_t::object_start) keys[depth + 1].clear();
        if (event == Json::parse_event_t::key && !keys[depth].insert(parsed.get<std::string>()).second)
            throw std::runtime_error("duplicate config key");
        if (event == Json::parse_event_t::object_end) keys.erase(depth + 1);
        return true;
    };
    const auto data = Json::parse(text, callback);
    if (!data.is_object()) throw std::runtime_error("avoidance config must be an object");
    const auto number = [&data](const char* key) {
        const auto& value = data.at(key);
        if (!value.is_number() || !std::isfinite(value.get<double>()))
            throw std::runtime_error(std::string("finite numeric config required: ") + key);
        return value.get<double>();
    };
    const auto string = [&data](const char* key) {
        const auto& value = data.at(key);
        if (!value.is_string()) throw std::runtime_error(std::string("string config required: ") + key);
        const auto value_text = value.get<std::string>();
        if (value_text.empty() || value_text.size() > 1024 ||
            value_text.find_first_of("\r\n\0", 0, 3) != std::string::npos)
            throw std::runtime_error("invalid config string");
        return value_text;
    };
    if (string("mode") != "drive") throw std::runtime_error("avoidance config mode must be drive");
    picar::AvoidanceConfig config;
    config.socket_path = string("socket_path");
    config.log_dir = string("log_dir");
    config.steering_sign = number("steering_sign");
    config.distance_min_cm = number("distance_min_cm");
    config.distance_max_cm = number("distance_max_cm");
    config.command_timeout_ms = number("command_timeout_ms");
    config.distance_timeout_ms = number("distance_timeout_ms");
    config.observation_timeout_ms = number("observation_timeout_ms");
    config.avoid_start_cm = number("avoid_start_cm");
    config.avoid_trigger_cm = number("avoid_trigger_cm");
    config.avoid_stop_cm = number("avoid_stop_cm");
    config.avoid_clear_cm = number("avoid_clear_cm");
    const auto& count = data.at("avoid_required_samples");
    if (!count.is_number_integer() || number("avoid_required_samples") < 3 ||
        number("avoid_required_samples") > 100)
        throw std::runtime_error("avoid_required_samples must be an integer in 3..100");
    config.avoid_required_samples = count.get<unsigned>();
    config.avoid_cruise_motor = number("avoid_cruise_motor");
    config.avoid_turn_motor = number("avoid_turn_motor");
    config.avoid_motor_limit = number("avoid_motor_limit");
    config.avoid_steering_deg = number("avoid_steering_deg");
    config.avoid_brake_ms = number("avoid_brake_ms");
    config.avoid_turn_timeout_ms = number("avoid_turn_timeout_ms");
    config.avoid_continue_ms = number("avoid_continue_ms");
    config.avoid_trial_timeout_ms = number("avoid_trial_timeout_ms");
    if (data.contains("avoid_restore_heading")) {
        if (!data.at("avoid_restore_heading").is_boolean())
            throw std::runtime_error("avoid_restore_heading must be boolean");
        config.avoid_restore_heading = data.at("avoid_restore_heading").get<bool>();
    }
    if (data.contains("avoid_counter_probe")) {
        if (!data.at("avoid_counter_probe").is_boolean())
            throw std::runtime_error("avoid_counter_probe must be boolean");
        config.avoid_counter_probe = data.at("avoid_counter_probe").get<bool>();
    }
    if (config.avoid_counter_probe) config.avoid_probe_arc_ms = number("avoid_probe_arc_ms");
    if (config.avoid_restore_heading && !config.avoid_counter_probe) {
        config.avoid_depart_min_ms = number("avoid_depart_min_ms");
        config.avoid_bypass_ms = number("avoid_bypass_ms");
    }
    config.validate();
    return config;
}

volatile std::sig_atomic_t quitting = 0;
void signal_handler(int) { quitting = 1; }

double monotonic_ms() {
    timespec stamp{};
    if (clock_gettime(CLOCK_MONOTONIC, &stamp) != 0)
        throw std::runtime_error("CLOCK_MONOTONIC unavailable");
    return static_cast<double>(stamp.tv_sec) * 1000.0 + static_cast<double>(stamp.tv_nsec) / 1e6;
}

class Socket {
public:
    ~Socket() { close(); }
    int fd = -1;
    void close() { if (fd >= 0) ::close(fd); fd = -1; }
};

bool connect_socket(Socket& socket, const std::string& path) {
    socket.close();
    socket.fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (socket.fd < 0) throw std::runtime_error("cannot create socket");
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
    if (::connect(socket.fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0) return true;
    // No data is queued before connect succeeds. Retrying creates a fresh socket.
    if (errno == EINPROGRESS) {
        pollfd descriptor{socket.fd, POLLOUT, 0};
        if (::poll(&descriptor, 1, 100) > 0) {
            int error = 0;
            socklen_t length = sizeof(error);
            if (getsockopt(socket.fd, SOL_SOCKET, SO_ERROR, &error, &length) == 0 && error == 0)
                return true;
        }
    }
    socket.close();
    return false;
}

void send_frame(int fd, const std::string& frame) {
    std::size_t offset = 0;
    const double deadline = monotonic_ms() + 40.0;
    while (offset < frame.size()) {
        const auto sent = ::send(fd, frame.data() + offset, frame.size() - offset, MSG_NOSIGNAL);
        if (sent > 0) offset += static_cast<std::size_t>(sent);
        else if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
            if (monotonic_ms() >= deadline) throw std::runtime_error("send deadline exceeded");
            pollfd descriptor{fd, POLLOUT, 0};
            if (::poll(&descriptor, 1, 5) < 0 && errno != EINTR)
                throw std::runtime_error("send poll failed");
        } else throw std::runtime_error("send failed");
    }
}

std::string quote_csv(const std::string& value) {
    std::string quoted = "\"";
    for (char c : value) { if (c == '"') quoted += '"'; quoted += c; }
    return quoted + '"';
}

void log_row(std::ofstream& log, const picar::Observation& o, const picar::Command& c) {
    log << std::fixed << std::setprecision(3) << c.ts_ms << ',' << quote_csv(c.session)
        << ',' << o.seq << ',' << o.vision_seq << ',' << o.vision_ts_ms << ',' << o.target_valid
        << ',' << o.target_x << ',' << o.area << ',' << o.distance_seq << ',' << o.distance_ts_ms
        << ',' << o.distance_valid << ',' << o.distance_cm << ',' << o.armed << ',' << o.latched
        << ',' << picar::state_name(c.state) << ',' << c.action << ',' << c.steering_deg
        << ',' << c.motor << ',' << quote_csv(c.reason) << '\n';
    log.flush();
    if (!log) throw std::runtime_error("CSV write failed");
}

bool arm_input_safe(const std::optional<picar::Observation>& last, const picar::AvoidanceConfig& config,
                    double now) {
    if (!last) return false;
    const auto& o = *last;
    return !o.fault && o.distance_valid &&
        now - o.ts_ms <= config.observation_timeout_ms &&
        now - o.distance_ts_ms <= config.distance_timeout_ms &&
        o.ts_ms <= now + 5 && o.distance_ts_ms <= now + 5 &&
        o.distance_cm >= config.avoid_start_cm && o.distance_cm <= config.distance_max_cm;
}

void best_effort_disarm(Socket& socket, const std::optional<picar::Observation>& last,
                        std::uint64_t last_command_sequence) noexcept {
    if (socket.fd >= 0 && last) {
        try {
            picar::Command command;
            command.session = last->session;
            command.seq = last_command_sequence + 1;
            command.obs_seq = last->seq;
            command.ts_ms = monotonic_ms();
            command.action = "disarm";
            command.reason = "controller_exit";
            send_frame(socket.fd, picar::encode_command(command));
        } catch (...) { /* Disconnect itself is also an independent daemon stop. */ }
    }
    socket.close();
}

int run(int argc, char** argv) {
    std::string config_path = "avoidance.json", csv_path, side_text, socket_override;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            std::cout << "Usage: picar_avoid_controller --side left|right [--config FILE] "
                         "[--socket PATH] [--csv FILE]\n"
                         "Type arm then Enter for one bounded trial. Type disarm or quit to stop.\n"
                         "Clear the selected side first. Front sonar cannot detect side obstacles.\n"
                         "Arming is never automatic. Every reconnect requires a new arm input.\n";
            return 0;
        }
        if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
        if (arg == "--config") config_path = argv[++i];
        else if (arg == "--csv") csv_path = argv[++i];
        else if (arg == "--side") side_text = argv[++i];
        else if (arg == "--socket") socket_override = argv[++i];
        else throw std::runtime_error("unknown option " + arg);
    }
    if (side_text != "left" && side_text != "right")
        throw std::runtime_error("explicit --side left|right is required");
    auto config = load_avoidance_config(config_path);
    if (!socket_override.empty()) config.socket_path = socket_override;
    config.validate();
    if (csv_path.empty())
        csv_path = (std::filesystem::path(config.log_dir) /
            ("avoid-controller-" + std::to_string(static_cast<long long>(std::time(nullptr))) +
             "-" + std::to_string(::getpid()) + ".csv")).string();
    const auto directory = std::filesystem::path(csv_path).parent_path();
    if (!directory.empty()) std::filesystem::create_directories(directory);
    std::ofstream log(csv_path, std::ios::out | std::ios::app);
    if (!log) throw std::runtime_error("cannot open CSV: " + csv_path);
    if (log.tellp() == std::streampos(0))
        log << "ts_ms,session,obs_seq,vision_seq,vision_ts_ms,target_valid,target_x,area,"
               "distance_seq,distance_ts_ms,distance_valid,distance_cm,daemon_armed,daemon_latched,"
               "state,action,steering_deg,motor,reason\n";
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);
    std::signal(SIGHUP, signal_handler);

    Socket socket;
    picar::AvoidanceController controller(config, side_text == "left" ? picar::AvoidSide::Left : picar::AvoidSide::Right);
    picar::LineFramer framer;
    std::optional<picar::Observation> last;
    std::uint64_t last_command_sequence = 0;
    picar::OperatorEvent pending = picar::OperatorEvent::None;
    double pending_until = 0, reconnect_after = 0, received_at = 0;
    std::string input, previous_status;
    bool discard_input = false;
    std::cout << "Bounded avoidance; side=" << side_text << " CSV=" << csv_path
              << "\nControls: arm | disarm | quit. Waiting for daemon (disarmed).\n" << std::flush;

    auto disconnect = [&]() {
        best_effort_disarm(socket, last, last_command_sequence);
        controller.disconnect();
        framer = picar::LineFramer{};
        last.reset();
        last_command_sequence = 0;
        pending = picar::OperatorEvent::None;
        input.clear();
        discard_input = false;
        reconnect_after = monotonic_ms() + 500;
    };
    try {
        while (!quitting) {
            double now = monotonic_ms();
            if (socket.fd < 0 && now >= reconnect_after) {
                if (connect_socket(socket, config.socket_path)) {
                    received_at = now;
                    std::cout << "Connected; disarmed.\n" << std::flush;
                } else reconnect_after = now + 500;
            }
            pollfd descriptors[2] = {{STDIN_FILENO, POLLIN, 0}, {socket.fd, POLLIN, 0}};
            const int ready = ::poll(descriptors, 2, 25);
            if (ready < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("poll failed");
            }
            // Input first: quit/disarm wins over an observation arriving simultaneously.
            if (descriptors[0].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) {
                char bytes[256];
                const auto count = ::read(STDIN_FILENO, bytes, sizeof(bytes));
                if (count <= 0) { quitting = 1; break; }
                for (ssize_t i = 0; i < count; ++i) {
                    const char byte = bytes[i];
                    if (byte == '\r') continue;
                    if (byte == '\n') {
                        if (discard_input) { discard_input = false; input.clear(); continue; }
                        const std::string line = std::move(input);
                        input.clear();
                        if (line == "quit") { quitting = 1; break; }
                        if (line == "disarm") {
                            disconnect();
                            std::cout << "Operator disarm.\n" << std::flush;
                        } else if (line == "arm") {
                            now = monotonic_ms();
                            if (socket.fd >= 0 && arm_input_safe(last, config, now)) {
                                pending = picar::OperatorEvent::Arm;
                                pending_until = now + std::min(100.0, config.observation_timeout_ms);
                                std::cout << "Arm requested for next fresh safe observation.\n" << std::flush;
                            } else {
                                pending = picar::OperatorEvent::None;
                                std::cout << "Arm rejected: no fresh safe drive observation.\n" << std::flush;
                            }
                        } else if (!line.empty()) std::cout << "Controls: arm | disarm | quit\n" << std::flush;
                    } else if (discard_input) continue;
                    else if (input.size() < 64) input.push_back(byte);
                    else { input.clear(); discard_input = true; pending = picar::OperatorEvent::None; }
                }
            }
            if (quitting) break;
            if (socket.fd < 0) continue;
            try {
                if (descriptors[1].revents & POLLIN) {
                    char bytes[4096];
                    const auto count = ::recv(socket.fd, bytes, sizeof(bytes), 0);
                    if (count <= 0) throw std::runtime_error("daemon disconnected");
                    for (const auto& line : framer.feed(std::string_view(bytes, static_cast<std::size_t>(count)))) {
                        const auto observation = picar::parse_observation(line);
                        now = monotonic_ms();
                        auto event = now <= pending_until ? pending : picar::OperatorEvent::None;
                        pending = picar::OperatorEvent::None; // Never retain rejected or consumed input.
                        const auto command = controller.update(observation, now, event);
                        last = observation;
                        last_command_sequence = command.seq;
                        send_frame(socket.fd, picar::encode_command(command));
                        received_at = now;
                        log_row(log, observation, command);
                        const std::string status = std::string(picar::state_name(command.state)) + ": " + command.reason;
                        if (status != previous_status) {
                            std::cout << status << '\n' << std::flush;
                            previous_status = status;
                        }
                        // These violate the connection protocol, rather than a recoverable sensor flag.
                        if (command.reason == "avoid_invalid_observation" || command.reason == "avoid_reordered_sensor")
                            throw std::runtime_error(command.reason);
                    }
                }
                if (descriptors[1].revents & (POLLHUP | POLLERR | POLLNVAL))
                    throw std::runtime_error("socket closed/error");
                if (monotonic_ms() - received_at > config.observation_timeout_ms)
                    throw std::runtime_error("observation timeout");
            } catch (const std::exception& error) {
                std::cerr << "Stopped/disconnected: " << error.what() << '\n';
                disconnect();
            }
        }
    } catch (...) {
        best_effort_disarm(socket, last, last_command_sequence);
        throw;
    }
    best_effort_disarm(socket, last, last_command_sequence);
    std::cout << "Stopped and disconnected.\n";
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try { return run(argc, argv); }
    catch (const std::exception& error) {
        std::cerr << "picar_avoid_controller: " << error.what() << '\n';
        return 1;
    }
}
