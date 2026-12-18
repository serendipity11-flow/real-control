#pragma once

#include <cstdint>
#include <string>

namespace picar {

enum class State { Disarmed, Ready, Approaching, Stopped, Fault };
enum class OperatorEvent { None, Arm, Disarm };

const char* state_name(State state);

struct Config {
    std::string socket_path = "/tmp/picar-target-yi/control.sock";
    std::string mode = "observe";
    double stop_distance_cm = 30.0;
    double slow_distance_cm = 60.0;
    double distance_min_cm = 2.0;
    double distance_max_cm = 300.0;
    double motor_forward = 12.0;
    double motor_limit = 20.0;
    double steering_kp = 22.0;
    double steering_sign = 1.0;
    double steering_limit_deg = 25.0;
    double steering_smoothing = 0.5;
    double max_target_error = 0.65;
    unsigned required_detections = 4;
    double command_timeout_ms = 300.0;
    double vision_timeout_ms = 350.0;
    double distance_timeout_ms = 300.0;
    double observation_timeout_ms = 200.0;
    double observation_hz = 20.0;
    double min_area_px = 700.0;
    std::string log_dir = "logs";
    void validate() const;
};

struct Observation {
    std::string session;
    std::uint64_t seq = 0;
    double ts_ms = 0.0;
    std::uint64_t vision_seq = 0;
    double vision_ts_ms = 0.0;
    int width = 0;
    int height = 0;
    bool target_valid = false;
    double target_x = 0.0;
    double area = 0.0;
    std::uint64_t distance_seq = 0;
    double distance_ts_ms = 0.0;
    bool distance_valid = false;
    double distance_cm = 0.0;
    bool armed = false;
    bool latched = false;
    bool fault = false;
    std::string reason;
    std::string mode;
};

struct Command {
    std::string session;
    std::uint64_t seq = 0;
    double ts_ms = 0.0;
    std::uint64_t obs_seq = 0;
    std::string action = "hold";
    double steering_deg = 0.0;
    double motor = 0.0;
    State state = State::Disarmed;
    std::string reason = "disarmed";
};

// Pure control logic: callers must supply each operator event only once, and must
// call disconnect() whenever transport is lost. No hardware or wall clock access.
class Controller {
public:
    explicit Controller(Config config);
    Command update(const Observation& observation, double now_ms,
                   OperatorEvent event = OperatorEvent::None);
    void disconnect();
    State state() const { return state_; }
    unsigned detections() const { return detections_; }

private:
    Config config_;
    State state_ = State::Disarmed;
    std::string session_;
    std::uint64_t observation_seq_ = 0;
    std::uint64_t command_seq_ = 0;
    std::uint64_t vision_seq_ = 0;
    std::uint64_t distance_seq_ = 0;
    double observation_ts_ = 0.0;
    double vision_ts_ = 0.0;
    double distance_ts_ = 0.0;
    unsigned detections_ = 0;
    double steering_ = 0.0;
    bool locally_armed_ = false;
    bool latched_ = false;
    bool has_sensor_snapshot_ = false;
    Observation sensor_snapshot_;
    Command stop(Command command, State state, const char* reason,
                 bool reset_detections = true);
};

} // namespace picar
