#include "picar/control.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace picar {
namespace {
bool finite(double value) { return std::isfinite(value); }
bool fresh(double timestamp, double now, double limit) {
    return finite(timestamp) && timestamp >= 0.0 && timestamp <= now + 5.0 &&
           now - timestamp <= limit;
}
bool mode_valid(const std::string& mode) {
    return mode == "observe" || mode == "steering" || mode == "drive";
}
} // namespace

const char* state_name(State state) {
    switch (state) {
    case State::Disarmed: return "DISARMED";
    case State::Ready: return "READY";
    case State::Approaching: return "APPROACHING";
    case State::Stopped: return "STOPPED";
    case State::Fault: return "FAULT";
    }
    return "FAULT";
}

void Config::validate() const {
    for (double value : {stop_distance_cm, slow_distance_cm, distance_min_cm,
         distance_max_cm, motor_forward, motor_limit, steering_kp, steering_sign,
         steering_limit_deg, steering_smoothing, max_target_error, command_timeout_ms,
         vision_timeout_ms, distance_timeout_ms, observation_timeout_ms, observation_hz,
         min_area_px}) {
        if (!finite(value)) throw std::invalid_argument("nonfinite configuration");
    }
    if (!mode_valid(mode) || socket_path.empty() || socket_path.front() != '/' ||
        socket_path.size() >= 108 || distance_min_cm <= 0 ||
        distance_min_cm >= stop_distance_cm || stop_distance_cm >= slow_distance_cm ||
        slow_distance_cm > distance_max_cm || motor_forward < 0 ||
        motor_forward > motor_limit || motor_limit <= 0 || motor_limit > 100 ||
        steering_kp < 0 || steering_kp > 180 || std::abs(steering_sign) != 1.0 ||
        steering_limit_deg <= 0 || steering_limit_deg > 30 ||
        steering_smoothing <= 0 || steering_smoothing > 1 ||
        max_target_error <= 0 || max_target_error > 1 ||
        required_detections < 1 || required_detections > 1000 ||
        command_timeout_ms < 50 || command_timeout_ms > 1000 ||
        vision_timeout_ms < 50 || vision_timeout_ms > 1000 ||
        distance_timeout_ms < 50 || distance_timeout_ms > 1000 ||
        observation_timeout_ms < 25 || observation_timeout_ms > 1000 ||
        observation_hz < 1 || observation_hz > 100 || min_area_px <= 0 || log_dir.empty()) {
        throw std::invalid_argument("unsafe or invalid controller configuration");
    }
}

Controller::Controller(Config config) : config_(std::move(config)) { config_.validate(); }

void Controller::disconnect() {
    session_.clear();
    observation_seq_ = command_seq_ = vision_seq_ = distance_seq_ = 0;
    observation_ts_ = vision_ts_ = distance_ts_ = 0;
    detections_ = 0;
    steering_ = 0;
    locally_armed_ = false;
    has_sensor_snapshot_ = false;
    state_ = latched_ ? State::Stopped : State::Disarmed;
}

Command Controller::stop(Command command, State state, const char* reason,
                         bool reset_detections) {
    locally_armed_ = false;
    steering_ = 0;
    if (reset_detections) detections_ = 0;
    state_ = state;
    command.state = state;
    command.reason = reason;
    return command;
}

Command Controller::update(const Observation& o, double now, OperatorEvent event) {
    Command command;
    command.session = o.session;
    command.seq = ++command_seq_;
    command.ts_ms = finite(now) && now >= 0 ? now : 0;
    command.obs_seq = o.seq;

    // Every error returns a newly zero-initialized command. Never reuse last output.
    if (!finite(now) || now < 0 || o.session.empty() || o.session.size() > 128 ||
        o.seq == 0 || o.seq <= observation_seq_ || o.mode != config_.mode ||
        (!session_.empty() && session_ != o.session) ||
        !fresh(o.ts_ms, now, config_.observation_timeout_ms) ||
        o.ts_ms < observation_ts_ || !finite(o.target_x) || !finite(o.area) ||
        !finite(o.distance_cm)) {
        return stop(command, State::Fault, "invalid_observation");
    }
    session_ = o.session;
    observation_seq_ = o.seq;
    observation_ts_ = o.ts_ms;

    const bool raw_distance_valid = o.distance_valid &&
        o.distance_cm >= config_.distance_min_cm && o.distance_cm <= config_.distance_max_cm;
    if (o.latched || (raw_distance_valid && o.distance_cm <= config_.stop_distance_cm)) {
        latched_ = true;
    }
    if (o.vision_seq < vision_seq_ || o.distance_seq < distance_seq_ ||
        (o.vision_seq == vision_seq_ && o.vision_ts_ms != vision_ts_) ||
        (o.distance_seq == distance_seq_ && o.distance_ts_ms != distance_ts_) ||
        o.vision_ts_ms < vision_ts_ || o.distance_ts_ms < distance_ts_) {
        return stop(command, State::Fault, "reordered_sensor");
    }
    if (has_sensor_snapshot_ &&
        ((o.vision_seq == vision_seq_ &&
          (o.target_valid != sensor_snapshot_.target_valid || o.target_x != sensor_snapshot_.target_x ||
           o.area != sensor_snapshot_.area || o.width != sensor_snapshot_.width ||
           o.height != sensor_snapshot_.height)) ||
         (o.distance_seq == distance_seq_ &&
          (o.distance_valid != sensor_snapshot_.distance_valid ||
           o.distance_cm != sensor_snapshot_.distance_cm)))) {
        return stop(command, State::Fault, "reordered_sensor");
    }
    const bool new_vision = o.vision_seq > vision_seq_;
    vision_seq_ = o.vision_seq;
    distance_seq_ = o.distance_seq;
    vision_ts_ = o.vision_ts_ms;
    distance_ts_ = o.distance_ts_ms;
    sensor_snapshot_ = o;
    has_sensor_snapshot_ = true;

    if (raw_distance_valid && o.distance_cm <= config_.stop_distance_cm) {
        return stop(command, State::Stopped, "obstacle_stop");
    }
    if (event == OperatorEvent::Disarm) {
        command.action = "disarm";
        return stop(command, latched_ ? State::Stopped : State::Disarmed, "operator_disarm");
    }

    if (!o.target_valid || o.vision_seq == 0 || o.width < 2 || o.height < 2 ||
        o.width > 8192 || o.height > 8192 || o.target_x < 0 || o.target_x >= o.width ||
        o.area < config_.min_area_px || o.area > static_cast<double>(o.width) * o.height ||
        !fresh(o.vision_ts_ms, now, config_.vision_timeout_ms)) {
        return stop(command, latched_ ? State::Stopped : State::Fault, "invalid_target");
    }
    const double error = (o.target_x - o.width / 2.0) / (o.width / 2.0);
    if (std::abs(error) > config_.max_target_error) {
        return stop(command, latched_ ? State::Stopped : State::Fault, "target_unaligned");
    }
    if (config_.mode == "drive" &&
        (!raw_distance_valid || o.distance_seq == 0 ||
         !fresh(o.distance_ts_ms, now, config_.distance_timeout_ms))) {
        return stop(command, latched_ ? State::Stopped : State::Fault, "invalid_distance");
    }
    if (new_vision && detections_ < config_.required_detections) ++detections_;

    if (o.fault) return stop(command, latched_ ? State::Stopped : State::Fault,
                             "daemon_fault", false);
    if (event == OperatorEvent::Arm) {
        if (config_.mode != "drive" || detections_ < config_.required_detections) {
            return stop(command, latched_ ? State::Stopped : State::Ready, "arm_rejected", false);
        }
        latched_ = false;
        locally_armed_ = true;
        steering_ = 0;
        state_ = State::Ready;
        command.action = "arm";
        command.state = state_;
        command.reason = "operator_arm";
        return command;
    }
    if (latched_) return stop(command, State::Stopped, "stop_latched", false);
    if (detections_ < config_.required_detections) {
        return stop(command, State::Ready, "debouncing", false);
    }
    if (config_.mode == "observe") return stop(command, State::Disarmed, "observe", false);
    if (config_.mode == "drive" && (!locally_armed_ || !o.armed)) {
        return stop(command, State::Disarmed, "disarmed", false);
    }

    const double requested = std::clamp(config_.steering_sign * config_.steering_kp * error,
                                         -config_.steering_limit_deg, config_.steering_limit_deg);
    steering_ += config_.steering_smoothing * (requested - steering_);
    command.steering_deg = steering_;
    if (config_.mode == "drive") {
        // Linear slowdown outside the raw stop boundary; raw readings always stop.
        const double factor = std::clamp((o.distance_cm - config_.stop_distance_cm) /
            (config_.slow_distance_cm - config_.stop_distance_cm), 0.0, 1.0);
        command.motor = std::min(config_.motor_forward * factor, config_.motor_limit);
        state_ = State::Approaching;
        command.reason = "approach";
    } else {
        state_ = State::Ready;
        command.reason = "steering_only";
    }
    command.state = state_;
    return command;
}

} // namespace picar
