// Test-only stdio bridge for the pure policy. No sockets, GPIO or hardware.
#include "picar/avoidance.hpp"
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if ((argc != 2 && argc != 3) ||
        (std::string(argv[1]) != "left" && std::string(argv[1]) != "right") ||
        (argc == 3 && std::string(argv[2]) != "probe")) return 2;
    picar::AvoidanceConfig config;
    config.avoid_restore_heading = true;
    if (argc == 3) {
        config.avoid_counter_probe = true;
        config.avoid_probe_arc_ms = 400;
        config.avoid_trial_timeout_ms = 3000;
        config.avoid_turn_timeout_ms = 1500;
        config.avoid_cruise_motor = config.avoid_turn_motor = 8;
    }
    picar::AvoidanceController core(config, std::string(argv[1]) == "left" ? picar::AvoidSide::Left : picar::AvoidSide::Right);
    picar::Observation o;
    o.session = "bridge"; o.mode = "drive";
    int arm;
    while (std::cin >> o.ts_ms >> o.seq >> o.distance_seq >> o.distance_ts_ms >> o.distance_cm
           >> o.distance_valid >> o.armed >> o.latched >> o.fault >> o.reason >> arm) {
        const auto c = core.update(o, o.ts_ms, arm ? picar::OperatorEvent::Arm : picar::OperatorEvent::None);
        std::cout << c.seq << ' ' << c.action << ' ' << c.motor << ' ' << c.steering_deg << ' '
                  << picar::state_name(c.state) << ' ' << c.reason << std::endl;
    }
}
