#pragma once

#include "picar/control.hpp"

namespace picar {

enum class AvoidSide { Left = -1, Right = 1 };
enum class AvoidPhase { Disarmed, Cruise, Brake, Turn, Bypass, CounterTurn, Continue, Stopped, Fault };

struct AvoidanceConfig {
    std::string socket_path = "/tmp/picar-avoid-yi/control.sock";
    std::string log_dir = "logs/avoidance";
    double steering_sign = 1.0;
    double distance_min_cm = 2.0;
    double distance_max_cm = 300.0;
    double command_timeout_ms = 300.0;
    double distance_timeout_ms = 300.0;
    double observation_timeout_ms = 200.0;
    double avoid_start_cm = 70.0;
    double avoid_trigger_cm = 55.0;
    double avoid_stop_cm = 35.0;
    double avoid_clear_cm = 90.0;
    unsigned avoid_required_samples = 3;
    double avoid_cruise_motor = 10.0;
    double avoid_turn_motor = 8.0;
    double avoid_motor_limit = 12.0;
    double avoid_steering_deg = 25.0;
    double avoid_brake_ms = 150.0;
    double avoid_turn_timeout_ms = 3000.0;
    double avoid_continue_ms = 2000.0;
    double avoid_trial_timeout_ms = 10000.0;
    bool avoid_restore_heading = false;
    bool avoid_counter_probe = false;
    double avoid_probe_arc_ms = 200.0;
    double avoid_depart_min_ms = 1000.0;
    double avoid_bypass_ms = 2000.0;
    void validate() const;
};

// One bounded forward-only obstacle trial. Camera fields are monitoring data;
// the front ultrasonic sensor cannot establish side clearance.
class AvoidanceController {
public:
    AvoidanceController(AvoidanceConfig config, AvoidSide side);
    Command update(const Observation& observation, double now_ms,
                   OperatorEvent event = OperatorEvent::None);
    void disconnect();
    State state() const { return state_; }
    AvoidPhase phase() const { return phase_; }
    unsigned ready_samples() const { return ready_samples_; }
    unsigned clear_samples() const { return clear_samples_; }

private:
    AvoidanceConfig config_;
    AvoidSide side_;
    State state_ = State::Disarmed;
    AvoidPhase phase_ = AvoidPhase::Disarmed;
    std::string terminal_reason_ = "avoid_disarmed";
    std::string session_;
    std::uint64_t observation_seq_ = 0, command_seq_ = 0, distance_seq_ = 0;
    double observation_ts_ = 0, distance_ts_ = 0, distance_cm_ = 0;
    double last_now_ = 0, trial_start_ = 0, phase_start_ = 0;
    double turn_motion_start_ = -1, first_arc_ms_ = 0;
    bool phase_acknowledged_ = false;
    bool have_distance_ = false, distance_valid_ = false, active_ = false;
    unsigned ready_samples_ = 0, clear_samples_ = 0;

    Command stop(Command command, State state, const char* reason);
};

} // namespace picar
