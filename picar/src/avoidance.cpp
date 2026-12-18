#include "picar/avoidance.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace picar {
namespace {
bool fresh(double stamp, double now, double timeout) {
    return std::isfinite(stamp) && stamp >= 0 && stamp <= now + 5 && now - stamp <= timeout;
}
}

void AvoidanceConfig::validate() const {
    for (const double value : {steering_sign, distance_min_cm, distance_max_cm,
         command_timeout_ms, distance_timeout_ms, observation_timeout_ms,
         avoid_start_cm, avoid_trigger_cm, avoid_stop_cm, avoid_clear_cm,
         avoid_cruise_motor, avoid_turn_motor, avoid_motor_limit, avoid_steering_deg,
         avoid_brake_ms, avoid_turn_timeout_ms, avoid_continue_ms, avoid_trial_timeout_ms,
         avoid_depart_min_ms, avoid_bypass_ms, avoid_probe_arc_ms}) {
        if (!std::isfinite(value)) throw std::invalid_argument("nonfinite avoidance configuration");
    }
    if (socket_path.empty() || socket_path.front() != '/' || socket_path.size() >= 108 ||
        log_dir.empty() || std::abs(steering_sign) != 1 ||
        distance_min_cm <= 0 || distance_min_cm >= avoid_stop_cm ||
        avoid_stop_cm < 35 || avoid_stop_cm >= avoid_trigger_cm ||
        avoid_trigger_cm >= avoid_start_cm || avoid_start_cm >= avoid_clear_cm ||
        avoid_clear_cm > distance_max_cm ||
        avoid_required_samples < 3 || avoid_required_samples > 100 ||
        avoid_motor_limit <= 0 || avoid_motor_limit > 12 || avoid_cruise_motor <= 0 ||
        avoid_cruise_motor > avoid_motor_limit || avoid_turn_motor <= 0 ||
        avoid_turn_motor > avoid_motor_limit || avoid_steering_deg <= 0 || avoid_steering_deg > 25 ||
        avoid_brake_ms < 150 || avoid_brake_ms > 1000 ||
        avoid_turn_timeout_ms < 100 || avoid_turn_timeout_ms > 3000 ||
        avoid_continue_ms < 100 || avoid_continue_ms > 2000 ||
        avoid_trial_timeout_ms < 1000 || avoid_trial_timeout_ms > 10000 ||
        (avoid_restore_heading && !avoid_counter_probe && (avoid_depart_min_ms < 500 || avoid_depart_min_ms > 1500 ||
         avoid_depart_min_ms >= avoid_turn_timeout_ms || avoid_bypass_ms < 500 || avoid_bypass_ms > 2000)) ||
        (avoid_counter_probe && (!avoid_restore_heading || avoid_probe_arc_ms < 100 ||
         avoid_probe_arc_ms > 400 || avoid_trial_timeout_ms > 3000 ||
         avoid_cruise_motor > 8 || avoid_turn_motor > 8 || avoid_start_cm < 70 || avoid_trigger_cm < 55)) ||
        command_timeout_ms < 50 || command_timeout_ms > 300 ||
        distance_timeout_ms < 50 || distance_timeout_ms > 300 ||
        observation_timeout_ms < 25 || observation_timeout_ms > 200)
        throw std::invalid_argument("unsafe avoidance configuration");
}

AvoidanceController::AvoidanceController(AvoidanceConfig config, AvoidSide side)
    : config_(std::move(config)), side_(side) {
    config_.validate();
    if (side != AvoidSide::Left && side != AvoidSide::Right)
        throw std::invalid_argument("avoidance side must be left or right");
}

void AvoidanceController::disconnect() {
    active_ = false;
    session_.clear();
    observation_seq_ = command_seq_ = distance_seq_ = 0;
    observation_ts_ = distance_ts_ = distance_cm_ = last_now_ = 0;
    have_distance_ = false;
    ready_samples_ = clear_samples_ = 0;
    turn_motion_start_ = -1; first_arc_ms_ = 0; phase_acknowledged_ = false;
    if (phase_ != AvoidPhase::Stopped && phase_ != AvoidPhase::Fault) {
        phase_ = AvoidPhase::Disarmed;
        state_ = State::Disarmed;
        terminal_reason_ = "avoid_disarmed";
    }
}

Command AvoidanceController::stop(Command command, State state, const char* reason) {
    active_ = false;
    ready_samples_ = clear_samples_ = 0;
    state_ = state;
    phase_ = state == State::Fault ? AvoidPhase::Fault :
             state == State::Stopped ? AvoidPhase::Stopped : AvoidPhase::Disarmed;
    terminal_reason_ = reason;
    command.state = state;
    command.reason = reason;
    return command;
}

Command AvoidanceController::update(const Observation& o, double now, OperatorEvent event) {
    Command command;
    command.session = o.session;
    command.seq = ++command_seq_;
    command.obs_seq = o.seq;
    command.ts_ms = std::isfinite(now) && now >= 0 ? now : 0;
    if (event == OperatorEvent::Disarm) command.action = "disarm";

    if (!std::isfinite(now) || now < last_now_ || now < 0 || o.mode != "drive" ||
        o.session.empty() || o.session.size() > 128 ||
        (!session_.empty() && o.session != session_) || o.seq <= observation_seq_ ||
        o.seq == 0 || o.ts_ms < observation_ts_ ||
        !fresh(o.ts_ms, now, config_.observation_timeout_ms) || !std::isfinite(o.distance_cm))
        return stop(command, State::Fault, "avoid_invalid_observation");
    session_ = o.session;
    observation_seq_ = o.seq;
    observation_ts_ = o.ts_ms;
    last_now_ = now;

    const bool in_range = o.distance_cm >= config_.distance_min_cm &&
                          o.distance_cm <= config_.distance_max_cm;
    const bool reordered_distance = o.distance_seq < distance_seq_ || o.distance_ts_ms < distance_ts_ ||
        (have_distance_ && o.distance_seq == distance_seq_ &&
         (o.distance_ts_ms != distance_ts_ || o.distance_cm != distance_cm_ ||
          o.distance_valid != distance_valid_));
    // A plausible raw close reading always wins, even if its validity bit is false.
    if (in_range && (o.distance_cm <= config_.avoid_stop_cm ||
        (active_ && config_.avoid_counter_probe && o.distance_cm <= config_.avoid_trigger_cm))) {
        // Preserve its identity so the same sample cannot later be rewritten far.
        if (!reordered_distance) {
            distance_seq_ = o.distance_seq;
            distance_ts_ = o.distance_ts_ms;
            distance_cm_ = o.distance_cm;
            distance_valid_ = o.distance_valid;
            have_distance_ = true;
        }
        return stop(command, State::Stopped, o.distance_cm <= config_.avoid_stop_cm ?
                    "avoid_obstacle_stop" : "avoid_second_obstacle");
    }
    if (event == OperatorEvent::Disarm)
        return stop(command, state_ == State::Stopped ? State::Stopped : State::Disarmed,
                    "avoid_operator_disarm");
    if (active_ && now - trial_start_ >= config_.avoid_trial_timeout_ms)
        return stop(command, State::Fault, "avoid_trial_timeout");
    if (active_ && !config_.avoid_counter_probe && phase_ == AvoidPhase::Turn &&
        now - phase_start_ >= config_.avoid_turn_timeout_ms)
        return stop(command, State::Fault, "avoid_turn_timeout");
    if (reordered_distance)
        return stop(command, State::Fault, "avoid_reordered_sensor");
    const bool new_distance = !have_distance_ || o.distance_seq > distance_seq_;
    distance_seq_ = o.distance_seq;
    distance_ts_ = o.distance_ts_ms;
    distance_cm_ = o.distance_cm;
    distance_valid_ = o.distance_valid;
    have_distance_ = true;
    if (!o.distance_valid || !in_range || o.distance_seq == 0 ||
        !fresh(o.distance_ts_ms, now, config_.distance_timeout_ms))
        return stop(command, State::Fault, "avoid_invalid_distance");
    if (o.fault) return stop(command, State::Fault, "avoid_daemon_fault");
    if (active_ && config_.avoid_counter_probe && phase_ == AvoidPhase::CounterTurn &&
        (o.reason == "avoid_probe_done" || o.reason == "avoid_counter_complete"))
        return stop(command, State::Stopped, "avoid_probe_done");
    if (active_ && o.latched) return stop(command, State::Stopped, "avoid_daemon_latched");
    if (active_ && !o.armed) return stop(command, State::Disarmed, "avoid_arm_not_acknowledged");

    if (!active_) {
        if (o.distance_cm < config_.avoid_start_cm) ready_samples_ = 0;
        else if (new_distance && ready_samples_ < config_.avoid_required_samples) ++ready_samples_;
        if (event == OperatorEvent::Arm && ready_samples_ >= config_.avoid_required_samples) {
            active_ = true;
            trial_start_ = phase_start_ = now;
            phase_ = config_.avoid_counter_probe ? AvoidPhase::Brake : AvoidPhase::Cruise;
            state_ = State::Ready;
            clear_samples_ = 0;
            turn_motion_start_ = -1; first_arc_ms_ = 0; phase_acknowledged_ = false;
            command.action = "arm";
            command.state = state_;
            command.reason = "avoid_arm";
            return command;
        }
        if (o.latched && phase_ != AvoidPhase::Fault &&
            !(config_.avoid_counter_probe && terminal_reason_ == "avoid_probe_done")) {
            phase_ = AvoidPhase::Stopped;
            state_ = State::Stopped;
            terminal_reason_ = "avoid_daemon_latched";
        }
        if (phase_ == AvoidPhase::Stopped || phase_ == AvoidPhase::Fault) {
            command.state = state_;
            command.reason = terminal_reason_;
        } else {
            state_ = State::Ready;
            command.state = state_;
            command.reason = ready_samples_ >= config_.avoid_required_samples ?
                             "avoid_ready" : "avoid_debouncing";
        }
        if (event == OperatorEvent::Arm) command.reason = "avoid_arm_rejected";
        return command;
    }

    // A second Arm event while active is ignored; it cannot extend either timer.
    if (phase_ == AvoidPhase::Cruise && o.distance_cm <= config_.avoid_trigger_cm) {
        phase_ = AvoidPhase::Brake;
        phase_start_ = now;
    }
    if (phase_ == AvoidPhase::Brake) {
        state_ = State::Ready;
        command.state = state_;
        command.reason = "avoid_brake";
        if (now - phase_start_ < config_.avoid_brake_ms) return command;
        phase_ = AvoidPhase::Turn;
        phase_start_ = now;
        clear_samples_ = 0;
        // This zero command marks TURN entry. No clear samples captured during
        // the brake interval count towards the three-sample turn completion.
        return command;
    }
    if (config_.avoid_counter_probe &&
        (phase_ == AvoidPhase::Turn || phase_ == AvoidPhase::CounterTurn)) {
        const bool departing = phase_ == AvoidPhase::Turn;
        const char* reason = departing ? "avoid_turn" : "avoid_counter_turn";
        // The gate first presteers at zero motor. Count only its acknowledged
        // moving interval, and accept its independent arc cap if it fires first.
        if (!phase_acknowledged_ && o.reason == reason) {
            phase_acknowledged_ = true;
            phase_start_ = now;
        }
        const bool gate_finished = departing && o.reason == "avoid_probe_depart_complete";
        if (!gate_finished && !phase_acknowledged_ &&
            now - phase_start_ >= config_.avoid_turn_timeout_ms)
            return stop(command, State::Fault, "avoid_phase_not_acknowledged");
        if (gate_finished || (phase_acknowledged_ && now - phase_start_ >= config_.avoid_probe_arc_ms)) {
            if (!departing) return stop(command, State::Stopped, "avoid_probe_done");
            phase_ = AvoidPhase::CounterTurn;
            phase_start_ = now;
            phase_acknowledged_ = false;
            command.state = state_ = State::Ready;
            command.reason = "avoid_counter_ready";
            return command;
        }
        command.state = state_ = State::Approaching;
        command.reason = reason;
        command.motor = config_.avoid_turn_motor;
        command.steering_deg = (departing ? 1 : -1) * static_cast<int>(side_) *
                               config_.steering_sign * config_.avoid_steering_deg;
        return command;
    }
    if (phase_ == AvoidPhase::Turn) {
        if (turn_motion_start_ < 0) turn_motion_start_ = now;
        if (o.distance_cm < config_.avoid_clear_cm) clear_samples_ = 0;
        else if (new_distance && clear_samples_ < config_.avoid_required_samples) ++clear_samples_;
        if (clear_samples_ >= config_.avoid_required_samples &&
            (!config_.avoid_restore_heading || now - turn_motion_start_ >= config_.avoid_depart_min_ms)) {
            first_arc_ms_ = now - turn_motion_start_;
            phase_ = config_.avoid_restore_heading ? AvoidPhase::Bypass : AvoidPhase::Continue;
            phase_start_ = now;
            phase_acknowledged_ = false;
        } else {
            state_ = State::Approaching;
            command.state = state_;
            command.reason = "avoid_turn";
            command.motor = config_.avoid_turn_motor;
            command.steering_deg = static_cast<int>(side_) * config_.steering_sign * config_.avoid_steering_deg;
            return command;
        }
    }
    if (phase_ == AvoidPhase::Bypass || phase_ == AvoidPhase::CounterTurn) {
        if (o.distance_cm <= config_.avoid_trigger_cm)
            return stop(command, State::Stopped, "avoid_second_obstacle");
        const bool bypass = phase_ == AvoidPhase::Bypass;
        const char* reason = bypass ? "avoid_bypass" : "avoid_counter_turn";
        // Start the phase clock after the hardware gate reports application.
        // A delayed gate cannot silently shorten the diagonal bypass.
        if (!phase_acknowledged_ && o.reason == reason) {
            phase_acknowledged_ = true;
            phase_start_ = now;
        }
        if (!phase_acknowledged_ && now - phase_start_ >= config_.avoid_turn_timeout_ms)
            return stop(command, State::Fault, "avoid_phase_not_acknowledged");
        const double duration = bypass ? config_.avoid_bypass_ms : first_arc_ms_;
        const bool finished = phase_acknowledged_ &&
            (now - phase_start_ >= duration || (!bypass && o.reason == "avoid_counter_complete"));
        if (!finished) {
            state_ = State::Approaching;
            command.state = state_;
            command.reason = reason;
            command.motor = config_.avoid_turn_motor;
            command.steering_deg = bypass ? 0 : -static_cast<int>(side_) * config_.steering_sign * config_.avoid_steering_deg;
            return command;
        }
        phase_ = bypass ? AvoidPhase::CounterTurn : AvoidPhase::Continue;
        phase_start_ = now;
        phase_acknowledged_ = false;
        // One zero-output frame separates phase changes.
        command.state = State::Ready;
        command.reason = bypass ? "avoid_counter_ready" : "avoid_continue_ready";
        return command;
    }
    if (phase_ == AvoidPhase::Continue) {
        if (o.distance_cm <= config_.avoid_trigger_cm)
            return stop(command, State::Stopped, "avoid_second_obstacle");
        if (now - phase_start_ >= config_.avoid_continue_ms)
            return stop(command, State::Stopped, "avoid_done");
    }
    state_ = State::Approaching;
    command.state = state_;
    command.motor = config_.avoid_cruise_motor;
    command.reason = phase_ == AvoidPhase::Continue ? "avoid_continue" : "avoid_cruise";
    return command;
}

} // namespace picar
