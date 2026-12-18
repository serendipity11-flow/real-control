#include "picar/avoidance.hpp"

#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
void zero(const picar::Command& command) {
    require(command.motor == 0 && command.steering_deg == 0, "expected stopped actuators");
}
struct Rig {
    picar::AvoidanceConfig config;
    picar::AvoidanceController controller;
    picar::Observation observation;
    double now = 1000, armed_at = 0;
    explicit Rig(picar::AvoidSide side = picar::AvoidSide::Left, double sign = 1,
                 bool restore = false, bool probe = false)
        : config(make_config(sign, restore, probe)), controller(config, side) {
        observation.session = "avoid_test"; observation.mode = "drive";
        observation.distance_valid = true; observation.distance_cm = 100;
        // No camera frame is needed for this independent sonar policy.
    }
    static picar::AvoidanceConfig make_config(double sign, bool restore, bool probe) {
        picar::AvoidanceConfig c; c.steering_sign = sign; c.avoid_restore_heading = restore;
        c.avoid_counter_probe = probe;
        if (probe) {
            c.avoid_cruise_motor = 8;
            c.avoid_trial_timeout_ms = 3000;
            c.avoid_turn_timeout_ms = 1500;
        }
        return c;
    }
    void advance(double elapsed = 50, bool new_distance = true) {
        now += elapsed; ++observation.seq; observation.ts_ms = now;
        if (new_distance) { ++observation.distance_seq; observation.distance_ts_ms = now; }
    }
    picar::Command step(double elapsed = 50, picar::OperatorEvent event = picar::OperatorEvent::None,
                        bool new_distance = true) {
        advance(elapsed, new_distance); return controller.update(observation, now, event);
    }
    void ready() { for (int i = 0; i < 3; ++i) zero(step()); }
    void arm() {
        ready(); const auto c = step(50, picar::OperatorEvent::Arm);
        zero(c); require(c.action == "arm", "safe explicit arm not accepted");
        armed_at = now; observation.armed = true;
        require(step().motor == 10, "no cruise after acknowledgement");
    }
    void turn() {
        arm(); observation.distance_cm = 55;
        auto c = step(); zero(c); require(c.reason == "avoid_brake", "missing obstacle brake");
        c = step(150); zero(c);
        require(controller.phase() == picar::AvoidPhase::Turn, "turn did not begin after brake");
    }
    void continuing() {
        turn(); observation.distance_cm = 90;
        require(step().reason == "avoid_turn", "first clear sample finished turn");
        require(step().reason == "avoid_turn", "second clear sample finished turn");
        require(step().reason == "avoid_continue", "third clear sample did not finish turn");
    }
    void probe_arm() {
        ready(); const auto c = step(50, picar::OperatorEvent::Arm); zero(c);
        require(c.action == "arm" && controller.phase() == picar::AvoidPhase::Brake,
                "probe must arm directly into zero-output brake");
        armed_at = now; observation.armed = true;
    }
    void probe_turn() {
        probe_arm(); zero(step(150));
        require(controller.phase() == picar::AvoidPhase::Turn, "probe did not leave brake into turn");
        require(step(1).reason == "avoid_turn", "probe outbound request missing");
    }
    void probe_counter() {
        probe_turn(); observation.reason = "avoid_probe_depart_complete";
        const auto c = step(config.avoid_probe_arc_ms); zero(c);
        require(c.reason == "avoid_counter_ready" && controller.phase() == picar::AvoidPhase::CounterTurn,
                "probe did not go straight to counter-turn");
        observation.reason = "avoid_probe_counter_prepare";
        require(step(1).reason == "avoid_counter_turn", "probe counter request missing");
    }
};

void explicit_arm_and_distinct_start() {
    Rig r;
    zero(r.step());
    zero(r.step(50, picar::OperatorEvent::Arm, false));
    zero(r.step(50, picar::OperatorEvent::None, false));
    require(r.controller.ready_samples() == 1, "repeated sonar counted for start");
    for (int i = 0; i < 6; ++i) zero(r.step());
    require(r.step().action == "hold", "rejected arm survived until safe");
    r.observation.distance_cm = 69.9;
    require(r.step(50, picar::OperatorEvent::Arm).action != "arm", "armed below start distance");
    r.observation.distance_cm = 70;
    zero(r.step()); zero(r.step());
    require(r.step(50, picar::OperatorEvent::Arm).action == "arm", "three >=70 samples cannot arm");
}

void full_bounded_trial() {
    Rig r; r.continuing();
    auto c = r.step(1999);
    require(c.motor == 10 && c.steering_deg == 0, "continue changed direction");
    c = r.step(1); zero(c);
    require(c.state == picar::State::Stopped && c.reason == "avoid_done", "final 2s bound missing");
    for (int i = 0; i < 5; ++i) zero(r.step());
}

void brake_and_steering_boundaries() {
    for (const auto side : {picar::AvoidSide::Left, picar::AvoidSide::Right}) {
        for (const double sign : {-1.0, 1.0}) {
            Rig r(side, sign); r.arm(); r.observation.distance_cm = 55;
            zero(r.step()); zero(r.step(149));
            require(r.controller.phase() == picar::AvoidPhase::Brake, "brake shorter than 150ms");
            zero(r.step(1));
            const auto c = r.step();
            require(c.motor == 8 && c.steering_deg == static_cast<int>(side) * sign * 25,
                    "turn speed, selected side or calibrated sign incorrect");
        }
    }
}

void turn_clear_debounce() {
    Rig r; r.turn(); r.observation.distance_cm = 90;
    require(r.step().reason == "avoid_turn", "turn left on first clear");
    for (int i = 0; i < 3; ++i)
        require(r.step(50, picar::OperatorEvent::None, false).reason == "avoid_turn",
                "repeated snapshot completed turn");
    require(r.controller.clear_samples() == 1, "repeated sample counted clear");
    r.observation.distance_cm = 89; require(r.step().reason == "avoid_turn", "89 counted clear");
    r.observation.distance_cm = 90;
    require(r.step().reason == "avoid_turn", "clear counter did not reset");
    require(r.step().reason == "avoid_turn", "need three consecutive clear samples");
    require(r.step().reason == "avoid_continue", "three clear samples never completed turn");
}

void brake_samples_do_not_finish_turn() {
    Rig r; r.arm(); r.observation.distance_cm = 55; zero(r.step());
    r.observation.distance_cm = 100;
    zero(r.step()); zero(r.step()); zero(r.step());
    require(r.controller.clear_samples() == 0, "brake samples counted toward turn exit");
    require(r.step().reason == "avoid_turn", "turn skipped after brake clear samples");
}

void close_stop_all_phases() {
    for (int phase = 0; phase < 5; ++phase) {
        Rig r;
        if (phase == 1) r.arm();
        if (phase == 2) { r.arm(); r.observation.distance_cm = 55; zero(r.step()); }
        if (phase == 3) r.turn();
        if (phase == 4) r.continuing();
        r.observation.distance_cm = 35;
        r.observation.distance_valid = false;
        const auto c = r.step(50, picar::OperatorEvent::Arm); zero(c);
        require(c.state == picar::State::Stopped && c.action != "arm", "close stop lost precedence");
        r.observation.distance_cm = 100; r.observation.distance_valid = true; r.observation.armed = false;
        for (int i = 0; i < 5; ++i) zero(r.step());
        require(r.step(50, picar::OperatorEvent::Arm).action == "arm", "explicit clear rearm failed");
    }
}

void fault_stops_and_drops_arm() {
    const std::vector<std::function<void(Rig&)>> corrupt = {
        [](Rig& r) { r.observation.distance_valid = false; },
        [](Rig& r) { r.observation.distance_cm = 0; },
        [](Rig& r) { r.observation.distance_cm = 301; },
        [](Rig& r) { r.observation.distance_cm = std::numeric_limits<double>::quiet_NaN(); },
        [](Rig& r) { r.observation.distance_ts_ms = r.now - 301; },
        [](Rig& r) { r.observation.distance_ts_ms = r.now + 6; },
        [](Rig& r) { r.observation.ts_ms = r.now - 201; },
        [](Rig& r) { r.observation.ts_ms = r.now + 6; },
        [](Rig& r) { --r.observation.seq; },
        [](Rig& r) { r.observation.distance_seq -= 2; },
        [](Rig& r) { r.observation.session = "other"; },
        [](Rig& r) { r.observation.mode = "observe"; },
        [](Rig& r) { r.observation.fault = true; },
        [](Rig& r) { r.now -= 100; }
    };
    for (const auto& change : corrupt) {
        Rig r; r.arm(); r.advance(); change(r);
        const auto c = r.controller.update(r.observation, r.now, picar::OperatorEvent::Arm);
        zero(c); require(c.state == picar::State::Fault && c.action != "arm", "unsafe sample did not fault");
    }
}

void identical_sequence_payload_guard() {
    Rig r; r.arm(); r.advance(50, false); r.observation.distance_cm = 95;
    auto c = r.controller.update(r.observation, r.now); zero(c);
    require(c.reason == "avoid_reordered_sensor", "changed sample payload accepted");
    r.observation.distance_cm = 100; r.observation.armed = false;
    for (int i = 0; i < 4; ++i) zero(r.step());
    Rig close; close.arm(); close.observation.distance_cm = 35;
    zero(close.step()); close.advance(50, false); close.observation.distance_cm = 100;
    c = close.controller.update(close.observation, close.now); zero(c);
    require(c.reason == "avoid_reordered_sensor", "close sample was rewritten far");
}

void turn_and_trial_deadlines() {
    Rig turn; turn.turn(); turn.observation.distance_cm = 100;
    auto c = turn.step(3000, picar::OperatorEvent::Arm); zero(c);
    require(c.reason == "avoid_turn_timeout", "turn deadline could be extended by arm");
    Rig trial; trial.arm();
    const auto halfway = trial.step(4500, picar::OperatorEvent::Arm);
    require(halfway.action == "hold" && halfway.motor > 0, "active arm was retransmitted");
    c = trial.step(trial.armed_at + 10000 - trial.now, picar::OperatorEvent::Arm); zero(c);
    require(c.reason == "avoid_trial_timeout", "trial deadline could be extended by arm");
}

void continue_stops_for_second_obstacle() {
    Rig r; r.continuing(); r.observation.distance_cm = 55;
    auto c = r.step(); zero(c);
    require(c.reason == "avoid_second_obstacle", "continued toward a second obstacle");
}

void disconnect_and_acknowledgement() {
    Rig r; r.ready(); zero(r.step(50, picar::OperatorEvent::Arm));
    auto c = r.step(); zero(c);
    require(c.reason == "avoid_arm_not_acknowledged", "missing arm ack was ignored");
    r.observation.armed = true;
    for (int i = 0; i < 4; ++i) zero(r.step());
    r.controller.disconnect(); r.observation.session = "new_session";
    r.observation.seq = r.observation.distance_seq = 0;
    for (int i = 0; i < 5; ++i) zero(r.step());
}

void safe_config_limits() {
    const std::vector<std::function<void(picar::AvoidanceConfig&)>> unsafe = {
        [](auto& c) { c.avoid_motor_limit = 13; }, [](auto& c) { c.avoid_stop_cm = 34; },
        [](auto& c) { c.avoid_trial_timeout_ms = 10001; }, [](auto& c) { c.avoid_turn_timeout_ms = 3001; },
        [](auto& c) { c.avoid_continue_ms = 2001; }, [](auto& c) { c.avoid_required_samples = 2; },
        [](auto& c) { c.avoid_steering_deg = 26; }, [](auto& c) { c.avoid_brake_ms = 149; }
    };
    for (const auto& change : unsafe) {
        picar::AvoidanceConfig c; change(c); bool rejected = false;
        try { picar::AvoidanceController test(c, picar::AvoidSide::Left); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "unsafe configuration accepted");
    }
}

void dogleg_sequence_and_return_direction() {
    for (auto side : {picar::AvoidSide::Left, picar::AvoidSide::Right}) {
        Rig r(side, 1, true); r.turn(); r.observation.distance_cm = 100;
        std::vector<std::string> phases;
        double outbound = 0, counter = 0, bypass = 0;
        std::string previous;
        for (int i = 0; i < 160; ++i) {
            const auto c = r.step();
            r.observation.reason = c.reason; // successful gate acknowledgement
            if (c.motor > 0) {
                if (c.reason != previous) phases.push_back(c.reason);
                previous = c.reason;
                if (c.reason == "avoid_turn") {
                    outbound += 50;
                    require(c.steering_deg == static_cast<int>(side) * 25, "wrong outbound sign");
                } else if (c.reason == "avoid_counter_turn") {
                    counter += 50;
                    require(c.steering_deg == -static_cast<int>(side) * 25 && c.motor == 8,
                            "counter arc did not oppose outbound arc");
                } else {
                    require(c.steering_deg == 0, "bypass/continuation must straighten wheels");
                    if (c.reason == "avoid_bypass") bypass += 50;
                }
            }
            if (c.reason == "avoid_done") { zero(c); break; }
        }
        require(phases == std::vector<std::string>{"avoid_turn", "avoid_bypass", "avoid_counter_turn", "avoid_continue"},
                "missing or reordered dogleg phase");
        require(outbound >= 1000 && std::abs(counter - outbound) <= 100, "arc durations not approximately matched");
        require(bypass >= 2000 && bypass <= 2100, "bypass duration incorrect");
        require(r.controller.phase() == picar::AvoidPhase::Stopped, "dogleg did not stop");
    }
}

void dogleg_faults_during_extra_phases() {
    for (const auto wanted : {picar::AvoidPhase::Bypass, picar::AvoidPhase::CounterTurn}) {
        for (bool invalid : {false, true}) {
            Rig r(picar::AvoidSide::Right, 1, true); r.turn(); r.observation.distance_cm = 100;
            for (int i = 0; i < 100 && r.controller.phase() != wanted; ++i) {
                const auto c = r.step(); r.observation.reason = c.reason;
            }
            require(r.controller.phase() == wanted, "test did not reach extra phase");
            r.observation.distance_valid = !invalid;
            r.observation.distance_cm = invalid ? 0 : 55;
            const auto c = r.step(); zero(c);
            require(c.reason == (invalid ? "avoid_invalid_distance" : "avoid_second_obstacle"),
                    "extra phase ignored safety data");
        }
    }
}

void dogleg_requires_phase_acknowledgement() {
    Rig r(picar::AvoidSide::Right, 1, true); r.turn(); r.observation.distance_cm = 100;
    while (r.controller.phase() == picar::AvoidPhase::Turn) r.step();
    require(r.controller.phase() == picar::AvoidPhase::Bypass, "expected bypass");
    const auto c = r.step(3000); zero(c);
    require(c.reason == "avoid_phase_not_acknowledged", "unacknowledged bypass progressed");
}

void probe_opposing_arcs_start_after_gate_ack() {
    for (const auto side : {picar::AvoidSide::Left, picar::AvoidSide::Right}) {
        for (const double sign : {-1.0, 1.0}) {
            Rig r(side, sign, true, true); r.probe_arm();
            zero(r.step(149));
            require(r.controller.phase() == picar::AvoidPhase::Brake, "probe brake ended early");
            zero(r.step(1));
            auto c = r.step(1);
            require(c.motor == 8 && c.steering_deg == static_cast<int>(side) * sign * 25 &&
                    c.reason == "avoid_turn", "probe departure direction or motor incorrect");
            r.observation.reason = "avoid_probe_depart_prepare";
            require(r.step(250).reason == "avoid_turn", "presteering shortened departure");
            require(r.step(250).reason == "avoid_turn", "departure clock started without moving ack");
            r.observation.reason = "avoid_turn";
            require(r.step(1).reason == "avoid_turn", "departure ack completed arc");
            require(r.step(199).reason == "avoid_turn", "departure shorter than configured arc");
            c = r.step(1); zero(c);
            require(c.reason == "avoid_counter_ready" && r.controller.phase() == picar::AvoidPhase::CounterTurn,
                    "probe inserted a bypass after departure");
            c = r.step(1);
            require(c.motor == 8 && c.steering_deg == -static_cast<int>(side) * sign * 25 &&
                    c.reason == "avoid_counter_turn", "probe did not oppose outbound steering");
            r.observation.reason = "avoid_probe_counter_prepare";
            require(r.step(250).reason == "avoid_counter_turn", "presteering shortened counter arc");
            r.observation.reason = "avoid_turn";
            require(r.step(50).reason == "avoid_counter_turn", "old departure ack advanced or regressed phase");
            r.observation.reason = "avoid_counter_turn";
            require(r.step(1).reason == "avoid_counter_turn", "counter ack completed arc");
            require(r.step(199).reason == "avoid_counter_turn", "counter arc ended too soon");
            c = r.step(1); zero(c);
            require(c.reason == "avoid_probe_done" && r.controller.phase() == picar::AvoidPhase::Stopped,
                    "probe continued after counter arc");
            r.observation.latched = true; r.observation.armed = false;
            for (int i = 0; i < 3; ++i) {
                c = r.step(); zero(c);
                require(c.reason == "avoid_probe_done", "probe terminal reason was lost");
            }
        }
    }
}

void probe_gate_caps_and_terminal_ack() {
    for (const auto* final_reason : {"avoid_probe_done", "avoid_counter_complete"}) {
        Rig r(picar::AvoidSide::Right, 1, true, true); r.probe_counter();
        // The moving acknowledgement may be missed between observations. The
        // gate's completion is still authoritative and must never restart an arc.
        r.observation.reason = "avoid_probe_depart_complete";
        auto c = r.step(50);
        require(c.reason == "avoid_counter_turn" && c.steering_deg == -25,
                "old departure completion regressed counter phase");
        r.observation.reason = final_reason;
        r.observation.armed = false; r.observation.latched = true;
        c = r.step(200); zero(c);
        require(c.reason == "avoid_probe_done" && c.state == picar::State::Stopped,
                "gate completion did not produce probe terminal stop");
    }
}

void probe_trigger_guard_covers_every_active_phase() {
    for (int phase = 0; phase < 3; ++phase) {
        for (const double distance : {55.0, 35.0}) {
            for (const bool valid : {false, true}) {
                Rig r(picar::AvoidSide::Right, 1, true, true);
                if (phase == 0) r.probe_arm();
                else if (phase == 1) r.probe_turn();
                else r.probe_counter();
                r.observation.distance_cm = distance;
                r.observation.distance_valid = valid;
                const auto c = r.step(1, picar::OperatorEvent::Arm); zero(c);
                require(c.action != "arm" && c.state == picar::State::Stopped &&
                        c.reason == (distance <= 35 ? "avoid_obstacle_stop" : "avoid_second_obstacle"),
                        "probe did not independently stop at its clearance boundary");
            }
        }
    }
}

void probe_invalid_stale_and_ack_timeouts() {
    for (int phase = 0; phase < 3; ++phase) {
        for (int failure = 0; failure < 3; ++failure) {
            Rig r(picar::AvoidSide::Right, 1, true, true);
            if (phase == 0) r.probe_arm();
            else if (phase == 1) r.probe_turn();
            else r.probe_counter();
            r.advance();
            if (failure == 0) r.observation.distance_valid = false;
            if (failure == 1) r.observation.distance_ts_ms = r.now - 301;
            if (failure == 2) r.observation.ts_ms = r.now - 201;
            const auto c = r.controller.update(r.observation, r.now); zero(c);
            require(c.state == picar::State::Fault, "probe bypassed invalid or stale sensor stop");
        }
    }
    for (const bool counter : {false, true}) {
        Rig r(picar::AvoidSide::Right, 1, true, true);
        if (counter) r.probe_counter(); else r.probe_turn();
        const auto c = r.step(1500, picar::OperatorEvent::Arm); zero(c);
        require(c.reason == "avoid_phase_not_acknowledged", "probe ignored missing gate motion ack");
    }
    Rig r(picar::AvoidSide::Right, 1, true, true); r.probe_arm();
    const auto c = r.step(3000, picar::OperatorEvent::Arm); zero(c);
    require(c.reason == "avoid_trial_timeout", "probe exceeded global three-second bound");
}

void probe_config_requires_short_low_speed_trial() {
    const std::vector<std::function<void(picar::AvoidanceConfig&)>> unsafe = {
        [](auto& c) { c.avoid_restore_heading = false; },
        [](auto& c) { c.avoid_probe_arc_ms = 99; },
        [](auto& c) { c.avoid_probe_arc_ms = 401; },
        [](auto& c) { c.avoid_probe_arc_ms = std::numeric_limits<double>::quiet_NaN(); },
        [](auto& c) { c.avoid_trial_timeout_ms = 3001; },
        [](auto& c) { c.avoid_cruise_motor = 8.01; },
        [](auto& c) { c.avoid_turn_motor = 8.01; },
        [](auto& c) { c.avoid_start_cm = 69.99; },
        [](auto& c) { c.avoid_trigger_cm = 54.99; }
    };
    for (const auto& change : unsafe) {
        auto c = Rig::make_config(1, true, true); change(c); bool rejected = false;
        try { c.validate(); } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "unsafe probe config accepted");
    }
    for (const double duration : {100.0, 400.0}) {
        auto c = Rig::make_config(1, true, true); c.avoid_probe_arc_ms = duration; c.validate();
    }
}
}

int main() {
    const std::vector<std::pair<const char*, std::function<void()>>> tests = {
        {"explicit_arm_and_distinct_start", explicit_arm_and_distinct_start},
        {"full_bounded_trial", full_bounded_trial},
        {"brake_and_steering_boundaries", brake_and_steering_boundaries},
        {"turn_clear_debounce", turn_clear_debounce},
        {"brake_samples_do_not_finish_turn", brake_samples_do_not_finish_turn},
        {"close_stop_all_phases", close_stop_all_phases},
        {"fault_stops_and_drops_arm", fault_stops_and_drops_arm},
        {"identical_sequence_payload_guard", identical_sequence_payload_guard},
        {"turn_and_trial_deadlines", turn_and_trial_deadlines},
        {"continue_stops_for_second_obstacle", continue_stops_for_second_obstacle},
        {"disconnect_and_acknowledgement", disconnect_and_acknowledgement},
        {"safe_config_limits", safe_config_limits},
        {"dogleg_sequence_and_return_direction", dogleg_sequence_and_return_direction},
        {"dogleg_faults_during_extra_phases", dogleg_faults_during_extra_phases},
        {"dogleg_requires_phase_acknowledgement", dogleg_requires_phase_acknowledgement},
        {"probe_opposing_arcs_start_after_gate_ack", probe_opposing_arcs_start_after_gate_ack},
        {"probe_gate_caps_and_terminal_ack", probe_gate_caps_and_terminal_ack},
        {"probe_trigger_guard_covers_every_active_phase", probe_trigger_guard_covers_every_active_phase},
        {"probe_invalid_stale_and_ack_timeouts", probe_invalid_stale_and_ack_timeouts},
        {"probe_config_requires_short_low_speed_trial", probe_config_requires_short_low_speed_trial}
    };
    for (const auto& test : tests) {
        try { test.second(); std::cout << "PASS " << test.first << '\n'; }
        catch (const std::exception& error) {
            std::cerr << "FAIL " << test.first << ": " << error.what() << '\n'; return 1;
        }
    }
}
