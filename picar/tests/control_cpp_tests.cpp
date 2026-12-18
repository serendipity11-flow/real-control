#include "picar/control.hpp"
#include "picar/framing.hpp"

#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool truth, const std::string& message) {
    if (!truth) throw std::runtime_error(message);
}
void zero(const picar::Command& command) {
    require(command.motor == 0 && command.steering_deg == 0, "unsafe nonzero output");
}
picar::Config drive_config() { picar::Config c; c.mode = "drive"; return c; }

struct Rig {
    picar::Config config = drive_config();
    picar::Controller controller{config};
    picar::Observation observation;
    double now = 1000;
    Rig() {
        observation.session = "test_session";
        observation.mode = "drive";
        observation.width = 640; observation.height = 480;
        observation.target_valid = true; observation.target_x = 400; observation.area = 3000;
        observation.distance_valid = true; observation.distance_cm = 100;
    }
    void advance(bool vision = true, bool distance = true) {
        now += 50;
        ++observation.seq; observation.ts_ms = now;
        if (vision) { ++observation.vision_seq; observation.vision_ts_ms = now; }
        if (distance) { ++observation.distance_seq; observation.distance_ts_ms = now; }
    }
    picar::Command step(picar::OperatorEvent event = picar::OperatorEvent::None) {
        advance(); return controller.update(observation, now, event);
    }
    void warm() { for (unsigned i = 0; i < config.required_detections; ++i) zero(step()); }
    void arm() {
        warm();
        auto c = step(picar::OperatorEvent::Arm);
        zero(c); require(c.action == "arm", "arm rejected");
        observation.armed = true;
        require(step().motor > 0, "did not approach after arm acknowledgement");
    }
};

void startup_and_arm() {
    Rig rig;
    rig.warm();
    for (int i = 0; i < 5; ++i) zero(rig.step());
    auto command = rig.step(picar::OperatorEvent::Arm);
    zero(command); require(command.action == "arm", "explicit arm missing");
    rig.observation.armed = true;
    command = rig.step();
    require(command.state == picar::State::Approaching && command.motor == 12, "approach output");
    require(std::abs(command.steering_deg - 2.75) < 1e-9, "normalized P steering/smoothing");
    require(rig.step().steering_deg > command.steering_deg, "smoothing did not converge");
}

void no_ack_no_motion() {
    Rig rig; rig.warm();
    zero(rig.step(picar::OperatorEvent::Arm));
    zero(rig.step());
    rig.observation.armed = true;
    zero(rig.step()); // An acknowledgement after arming was lost never revives it.
}

void distinct_debounce() {
    Rig rig;
    zero(rig.step());
    for (int i = 0; i < 4; ++i) {
        rig.advance(false, true);
        zero(rig.controller.update(rig.observation, rig.now));
    }
    require(rig.controller.detections() == 1, "snapshots counted as new detections");
    auto command = rig.step(picar::OperatorEvent::Arm);
    require(command.action != "arm", "insufficient distinct detections armed");
    for (int i = 0; i < 8; ++i) zero(rig.step());
    require(rig.step().action != "arm", "rejected arm persisted");
}

void stop_latch_and_rearm() {
    Rig rig; rig.arm();
    rig.observation.distance_cm = 29;
    auto command = rig.step(); zero(command);
    require(command.state == picar::State::Stopped, "raw obstacle did not latch");
    rig.observation.armed = false;
    rig.observation.latched = true;
    rig.observation.distance_cm = 100;
    for (int i = 0; i < 8; ++i) {
        command = rig.step(); zero(command);
        require(command.state == picar::State::Stopped, "clear distance released latch");
    }
    command = rig.step(picar::OperatorEvent::Arm);
    require(command.action == "arm", "explicit clear rearm failed"); zero(command);
    rig.observation.latched = false; rig.observation.armed = true;
    require(rig.step().motor > 0, "rearm never approached");
}

void disarmed_obstacle_and_reconnect_latch() {
    Rig rig; rig.observation.distance_cm = 30;
    require(rig.step().state == picar::State::Stopped, "disarmed obstacle was not latched");
    rig.controller.disconnect();
    rig.observation = Rig{}.observation;
    rig.observation.session = "next";
    for (int i = 0; i < 5; ++i)
        require(rig.step().state == picar::State::Stopped, "reconnect released stop latch");
}

void invalid_safety_data() {
    const std::vector<std::function<void(Rig&)>> corruptions = {
        [](Rig& r) { r.observation.target_valid = false; },
        [](Rig& r) { r.observation.distance_valid = false; },
        [](Rig& r) { r.observation.distance_cm = -1; },
        [](Rig& r) { r.observation.distance_cm = 301; },
        [](Rig& r) { r.observation.distance_cm = std::numeric_limits<double>::quiet_NaN(); },
        [](Rig& r) { r.observation.area = 1; },
        [](Rig& r) { r.observation.area = 1e12; },
        [](Rig& r) { r.observation.target_x = 639; },
        [](Rig& r) { r.observation.target_x = std::numeric_limits<double>::infinity(); },
        [](Rig& r) { r.observation.width = 0; },
        [](Rig& r) { r.observation.vision_ts_ms = r.now - 351; },
        [](Rig& r) { r.observation.distance_ts_ms = r.now - 301; },
        [](Rig& r) { r.observation.ts_ms = r.now - 201; },
        [](Rig& r) { r.observation.ts_ms = r.now + 6; },
        [](Rig& r) { r.observation.vision_ts_ms = r.now + 6; },
        [](Rig& r) { r.observation.distance_ts_ms = r.now + 6; },
        [](Rig& r) { --r.observation.seq; },
        [](Rig& r) { r.observation.vision_seq -= 2; },
        [](Rig& r) { r.observation.distance_seq -= 2; },
        [](Rig& r) { r.observation.mode = "steering"; },
        [](Rig& r) { r.observation.session = "different_session"; },
        [](Rig& r) { r.observation.fault = true; }
    };
    for (std::size_t i = 0; i < corruptions.size(); ++i) {
        Rig rig; rig.arm(); rig.advance(); corruptions[i](rig);
        const auto command = rig.controller.update(rig.observation, rig.now, picar::OperatorEvent::Arm);
        zero(command);
        require(command.action != "arm", "unsafe arm accepted, case " + std::to_string(i));
        require(command.state == picar::State::Fault, "invalid data did not fault, case " + std::to_string(i));
    }
}

void faults_require_new_arm() {
    Rig rig; rig.arm();
    rig.observation.target_valid = false;
    zero(rig.step(picar::OperatorEvent::Arm));
    rig.observation.target_valid = true;
    for (int i = 0; i < 8; ++i) zero(rig.step());
    require(rig.step(picar::OperatorEvent::Arm).action == "arm", "cannot explicitly rearm");
}

void repeated_sample_timestamp_tampering() {
    Rig rig; rig.arm(); rig.advance(false, true);
    rig.observation.vision_ts_ms = rig.now;
    const auto command = rig.controller.update(rig.observation, rig.now);
    zero(command); require(command.state == picar::State::Fault, "rewritten sample timestamp accepted");
}

void repeated_sample_payload_tampering() {
    const std::vector<std::function<void(Rig&)>> changes = {
        [](Rig& r) { r.observation.target_x = 320; },
        [](Rig& r) { r.observation.target_valid = false; },
        [](Rig& r) { r.observation.area += 100; },
        [](Rig& r) { r.observation.width = 800; },
        [](Rig& r) { r.observation.distance_cm = 90; },
        [](Rig& r) { r.observation.distance_valid = false; }
    };
    for (const auto& change : changes) {
        Rig rig; rig.arm(); rig.advance(false, false); change(rig);
        const auto command = rig.controller.update(rig.observation, rig.now);
        zero(command); require(command.reason == "reordered_sensor", "changed sample payload accepted");
    }
}

void reconnect_forgets_arm() {
    Rig rig; rig.arm(); rig.controller.disconnect();
    rig.observation = Rig{}.observation;
    rig.observation.session = "second"; rig.observation.armed = true;
    for (int i = 0; i < 8; ++i) zero(rig.step());
    zero(rig.step(picar::OperatorEvent::Disarm));
}

void slowing_and_steering_sign() {
    Rig rig; rig.arm(); rig.observation.distance_cm = 45;
    require(std::abs(rig.step().motor - 6) < 1e-9, "distance slowdown incorrect");
    auto config = drive_config(); config.mode = "steering"; config.steering_sign = -1;
    config.steering_kp = 180; config.steering_smoothing = 1;
    picar::Controller controller(config);
    rig.observation.mode = "steering"; rig.observation.distance_valid = false;
    picar::Command command;
    for (int i = 0; i < 4; ++i) { rig.advance(); command = controller.update(rig.observation, rig.now); }
    require(command.motor == 0 && command.steering_deg == -25, "steering sign/limit/mode failed");
}

void mode_isolation() {
    for (const std::string mode : {"observe", "steering"}) {
        auto config = drive_config(); config.mode = mode;
        picar::Controller controller(config);
        Rig rig; rig.observation.mode = mode;
        for (int i = 0; i < 10; ++i) {
            rig.advance(); const auto command = controller.update(rig.observation, rig.now);
            require(command.motor == 0, "non-drive mode moved motors");
            if (mode == "observe") zero(command);
        }
        rig.advance();
        const auto command = controller.update(rig.observation, rig.now, picar::OperatorEvent::Arm);
        zero(command); require(command.action != "arm", "non-drive mode armed");
    }
}

void framing_limits() {
    picar::LineFramer framer;
    require(framer.feed("{\"x\"").empty(), "partial frame emitted");
    const auto frames = framer.feed(":1}\n{\"x\":2}\n");
    require(frames.size() == 2 && frames[0] == "{\"x\":1}", "fragment/coalesce failed");
    require(framer.feed(std::string(4095, 'x') + '\n').size() == 1, "boundary frame rejected");
    bool rejected = false;
    try { framer.feed(std::string(4096, 'x')); } catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "oversize frame accepted");
    picar::LineFramer empty;
    rejected = false;
    try { empty.feed("\n"); } catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "empty frame accepted");
}

void config_validation() {
    auto config = drive_config(); config.motor_limit = 101;
    bool rejected = false;
    try { picar::Controller controller(config); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "invalid config accepted");
    config = drive_config(); config.steering_smoothing = std::numeric_limits<double>::quiet_NaN();
    rejected = false;
    try { picar::Controller controller(config); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "nonfinite config accepted");
}
} // namespace

int main() {
    const std::vector<std::pair<const char*, std::function<void()>>> tests = {
        {"startup_and_arm", startup_and_arm}, {"no_ack_no_motion", no_ack_no_motion},
        {"distinct_debounce", distinct_debounce}, {"stop_latch_and_rearm", stop_latch_and_rearm},
        {"disarmed_obstacle_and_reconnect_latch", disarmed_obstacle_and_reconnect_latch},
        {"invalid_safety_data", invalid_safety_data}, {"faults_require_new_arm", faults_require_new_arm},
        {"repeated_sample_timestamp_tampering", repeated_sample_timestamp_tampering},
        {"repeated_sample_payload_tampering", repeated_sample_payload_tampering},
        {"reconnect_forgets_arm", reconnect_forgets_arm},
        {"slowing_and_steering_sign", slowing_and_steering_sign}, {"mode_isolation", mode_isolation},
        {"framing_limits", framing_limits}, {"config_validation", config_validation}
    };
    for (const auto& test : tests) {
        try { test.second(); std::cout << "PASS " << test.first << '\n'; }
        catch (const std::exception& error) {
            std::cerr << "FAIL " << test.first << ": " << error.what() << '\n'; return 1;
        }
    }
    return 0;
}
