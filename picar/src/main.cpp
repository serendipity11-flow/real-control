#include "picar/control.hpp"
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

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace {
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

bool arm_input_safe(const std::optional<picar::Observation>& last, const picar::Config& config,
                    picar::State state, double now) {
    if (!last || config.mode != "drive" || state == picar::State::Fault) return false;
    const auto& o = *last;
    return !o.fault && o.target_valid && o.distance_valid &&
        now - o.ts_ms <= config.observation_timeout_ms &&
        now - o.vision_ts_ms <= config.vision_timeout_ms &&
        now - o.distance_ts_ms <= config.distance_timeout_ms &&
        o.distance_cm > config.stop_distance_cm && o.distance_cm <= config.distance_max_cm &&
        o.area >= config.min_area_px && o.width >= 2 &&
        std::abs((o.target_x - o.width / 2.0) / (o.width / 2.0)) <= config.max_target_error;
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
    std::string config_path = "config.json", csv_path, mode_override, socket_override;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            std::cout << "Usage: picar_controller [--config FILE] [--mode observe|steering|drive] "
                         "[--socket PATH] [--csv FILE]\n"
                         "Type arm then Enter to arm a safe drive session. Type disarm or quit to stop.\n"
                         "Arming is never automatic. Every reconnect requires a new arm input.\n";
            return 0;
        }
        if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
        if (arg == "--config") config_path = argv[++i];
        else if (arg == "--csv") csv_path = argv[++i];
        else if (arg == "--mode") mode_override = argv[++i];
        else if (arg == "--socket") socket_override = argv[++i];
        else throw std::runtime_error("unknown option " + arg);
    }
    auto config = picar::load_config(config_path);
    if (!mode_override.empty()) config.mode = mode_override;
    if (!socket_override.empty()) config.socket_path = socket_override;
    config.validate();
    if (csv_path.empty())
        csv_path = (std::filesystem::path(config.log_dir) /
            ("controller-" + std::to_string(static_cast<long long>(std::time(nullptr))) +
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
    picar::Controller controller(config);
    picar::LineFramer framer;
    std::optional<picar::Observation> last;
    std::uint64_t last_command_sequence = 0;
    picar::OperatorEvent pending = picar::OperatorEvent::None;
    double pending_until = 0, reconnect_after = 0, received_at = 0;
    std::string input, previous_status;
    bool discard_input = false;
    std::cout << "Mode=" << config.mode << " CSV=" << csv_path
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
                            if (socket.fd >= 0 && arm_input_safe(last, config, controller.state(), now)) {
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
                        if (command.reason == "invalid_observation" || command.reason == "reordered_sensor")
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
        std::cerr << "picar_controller: " << error.what() << '\n';
        return 1;
    }
}
