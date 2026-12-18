"""PC-side overhead control: tracker on a real frame, and the whole
collect -> train -> drive loop against the simulator.  Needs OpenCV and PyTorch."""
import argparse
import math
from pathlib import Path
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "overhead"))
try:
    import cv2
    import numpy as np
    import torch
except ImportError as exc:                          # the Pi has no PyTorch; that is fine
    raise unittest.SkipTest(f"PC-side dependencies missing: {exc}")

from collect import excitation_policy
from control import BODY_RADIUS, MPPI, Estimator, Route, inside, obstacle_gap, pursuit_steer, run_session
from drive import route_policy
from model import DT, CarModel, RunLog, load_model, load_run
from obstacles import detect
from plan import plan_route
from rig import SimRig
from tracker import Calibration, Tracker
from train import train

AREA = [0.0, 0.0, 2.4, 1.6]
FRAME = ROOT / "tests" / "data" / "overhead_frame.jpg"      # car pointing down the image


def close_up_calibration():
    cal = Calibration()
    scale = 0.00037
    cal.homography = [[scale, 0, 0], [0, -scale, 1080 * scale], [0, 0, 1]]
    return cal


class TrackerTests(unittest.TestCase):
    def test_real_frame_heading_from_strip_axis(self):
        pose = Tracker(close_up_calibration()).update(cv2.imread(str(FRAME)))
        self.assertIsNotNone(pose)
        self.assertAlmostEqual(math.degrees(pose.theta), -90, delta=4)
        self.assertAlmostEqual(pose.cap_px[0], 710, delta=8)
        self.assertAlmostEqual(pose.cap_px[1], 324, delta=8)

    def test_bearing_offset_keeps_heading_when_camera_is_high(self):
        frame = cv2.imread(str(FRAME))
        cal = close_up_calibration()
        near = Tracker(cal).update(frame)
        cal.bearing_offset_deg = near.bearing_offset_deg
        small = cv2.resize(frame, None, fx=1 / 4.5, fy=1 / 4.5, interpolation=cv2.INTER_AREA)
        canvas = np.full((1080, 1920, 3), (150, 190, 205), np.uint8)
        canvas[400:400 + small.shape[0], 700:700 + small.shape[1]] = small
        cal.homography = (np.array(cal.homography) @ np.diag([4.5, 4.5, 1.0])).tolist()
        far = Tracker(cal).update(canvas)
        self.assertIsNotNone(far)
        self.assertIsNone(far.axis_theta)           # strip too short to give an axis by itself
        self.assertLess(far.cap_r_px, 15)
        self.assertAlmostEqual(math.degrees(far.theta), math.degrees(near.theta), delta=4)

    def test_no_car_gives_none(self):
        self.assertIsNone(Tracker(close_up_calibration()).update(np.full((1080, 1920, 3), (150, 190, 205), np.uint8)))

    def test_world_frame_is_right_handed(self):
        cal = close_up_calibration()
        low, high = cal.to_world([[100, 900], [100, 100]])
        self.assertGreater(high[1], low[1])


class ControlTests(unittest.TestCase):
    def test_pursuit_turns_toward_target(self):
        self.assertLess(pursuit_steer((0, 0, 0), (1, 0.3)), 0)       # target on the left: negative = left
        self.assertGreater(pursuit_steer((0, 0, 0), (1, -0.3)), 0)

    def test_pursuit_full_lock_when_target_is_behind(self):
        self.assertEqual(abs(pursuit_steer((0, 0, 0), (-1, 0.001))), 25.0)
        self.assertEqual(abs(pursuit_steer((0, 0, 0), (-1, -0.001))), 25.0)

    def test_route_projection_is_monotonic(self):
        route = Route.figure8((1.2, 0.8), 0.35)
        s = 0.0
        for target in np.linspace(0, route.length, 300):
            s_new = route.project(route.at(target), s)
            self.assertGreaterEqual(s_new, s)
            s = s_new
        self.assertAlmostEqual(s, route.length, delta=0.02)

    def test_run_log_resampling_holds_commands_and_marks_gaps(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.csv"
            log = RunLog(path)
            for i in range(120):
                t = i / 30
                lost = 1.0 <= t < 1.6
                log.row(t, None if lost else (0.1 * t, 0.0, 0.0), 5.0 if t >= 2 else 0.0, 8.0, t >= 0.5)
            log.close()
            run = load_run(path)
        t = np.arange(len(run["pose"])) * DT
        self.assertTrue(np.isnan(run["pose"][(t > 1.15) & (t < 1.45)]).all())
        self.assertFalse(np.isnan(run["pose"][t < 0.9]).any())
        self.assertTrue((run["cmd"][t < 0.45, 0] == 0).all())           # not armed: no motor
        self.assertTrue((run["cmd"][(t > 0.55) & (t < 1.9), 0] == 8).all())
        self.assertTrue((run["cmd"][t > 2.05, 1] == 5).all())


class PlanTests(unittest.TestCase):
    def check(self, points, obstacles, inflate, radius):
        route = Route(points)
        dense = route.at(np.arange(0, route.length, 0.005))
        clear = min(np.hypot(dense[:, 0] - x, dense[:, 1] - y).min() - r for x, y, r in obstacles)
        self.assertGreaterEqual(clear, inflate - 0.01)
        self.assertTrue(all(inside(AREA, p) for p in points))
        # no turn tighter than the radius: heading change per metre along the way points
        d = np.diff(np.asarray(points), axis=0)
        th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        length = np.linalg.norm(d, axis=1)
        curvature = np.abs(np.diff(th))[:-1] / ((length[:-1] + length[1:]) / 2)[:-1]    # last leg joins the goal
        self.assertLess(curvature.max(), 1.15 / radius)

    def test_path_goes_round_obstacles_and_ends_at_the_goal(self):
        obstacles = [[0.8, 0.8, 0.08], [1.4, 0.75, 0.08]]
        points, ok = plan_route((0.3, 0.8, 0.0), (2.0, 0.8), obstacles, AREA, 0.15, radius=0.35)
        self.assertTrue(ok)
        self.assertTrue(np.allclose(points[0], (0.3, 0.8)) and np.allclose(points[-1], (2.0, 0.8)))
        self.check(points, obstacles, 0.15, 0.35)
        self.assertLess(Route(points).length, 1.7 * 1.25)          # a detour, not a tour of the room

    def test_path_starts_along_the_cars_heading(self):
        points, ok = plan_route((1.2, 0.8, math.pi / 2), (1.2, 0.3), [[2.2, 1.4, 0.05]], AREA, 0.15, radius=0.35)
        self.assertTrue(ok)                             # the goal is straight behind the car
        self.assertGreater(points[1][1], points[0][1])  # it has to set off forwards
        self.assertGreater(Route(points).length, 0.5 + 0.35)
        self.check(points, [[2.2, 1.4, 0.05]], 0.15, 0.35)

    def test_walled_off_goal_is_reported(self):
        wall = [[x, 0.8, 0.12] for x in np.arange(0.0, 2.5, 0.1)]   # a row of obstacles right across
        points, ok = plan_route((1.0, 0.3, 0.0), (1.0, 1.3), wall, AREA, 0.1)
        self.assertFalse(ok)
        self.assertEqual(len(points), 2)


class ObstacleDetectionTests(unittest.TestCase):
    def test_coloured_patches_on_a_wooden_floor_are_found_and_the_car_is_not(self):
        cal = Calibration(homography=[[0.002, 0, 0], [0, -0.002, 1.44], [0, 0, 1]], image_size=[1280, 720],
                          area=[0.2, 0.2, 2.3, 1.2])
        rng = np.random.default_rng(0)
        frame = np.full((720, 1280, 3), (150, 190, 215), np.uint8)          # light wood, BGR
        frame = np.clip(frame + rng.normal(0, 6, frame.shape), 0, 255).astype(np.uint8)

        def pixel(x, y):
            return int(x / 0.002), int((1.44 - y) / 0.002)

        cv2.circle(frame, pixel(1.0, 0.7), 25, (90, 160, 60), -1)           # green disc, 5 cm radius
        cv2.rectangle(frame, pixel(1.56, 0.94), pixel(1.64, 0.86), (200, 80, 60), -1)   # blue 8 cm square
        cv2.circle(frame, pixel(0.5, 0.5), 40, (40, 90, 230), -1)           # the car's own colours
        found = detect(frame, cal, car=(0.5, 0.5))
        self.assertEqual(len(found), 2)
        (x1, y1, r1), (x2, y2, r2) = found
        self.assertLess(math.hypot(x1 - 1.0, y1 - 0.7), 0.01)
        self.assertAlmostEqual(r1, 0.05, delta=0.012)
        self.assertLess(math.hypot(x2 - 1.6, y2 - 0.9), 0.01)
        self.assertAlmostEqual(r2, 0.057, delta=0.012)                      # half the square's diagonal


FLOWCAR = Path(__file__).resolve().parents[1] / "overhead" / "flowcar.npz"


@unittest.skipUnless(FLOWCAR.exists(), "no exported NormFlowSDE model (overhead/flowcar.npz)")
class FlowCarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blob = np.load(FLOWCAR)
        cls.model = load_model(FLOWCAR)

    def tensor(self, name):
        return torch.tensor(self.blob[name], dtype=torch.float32)

    def test_pytorch_port_reproduces_the_jax_model(self):
        x = self.tensor("ref_inputs")
        with torch.no_grad():
            residual = self.model.residual(x[:, 0], x[:, 1], x[:, 2], x[:, 3], self.tensor("ref_eps"))
            path, _, _ = self.model.rollout(torch.zeros(1, 3), torch.tensor([0.1]), torch.tensor([3.0]),
                                            self.tensor("ref_cmds")[None], self.tensor("ref_noise")[None])
        self.assertLess((residual - self.tensor("ref_residual")).abs().max().item(), 1e-5)
        self.assertLess((path[0] - self.tensor("ref_path")).abs().max().item(), 1e-5)

    def test_sampled_rollouts_scatter_round_the_mean_prediction(self):
        cmds = torch.tensor([[[10.0, -8.0]] * 15]).expand(400, -1, -1)
        with torch.no_grad():
            mean, _, _ = self.model.rollout(torch.zeros(1, 3), torch.tensor([0.2]), torch.tensor([0.0]), cmds[:1])
            paths, _, _ = self.model.rollout(torch.zeros(400, 3), torch.full((400,), 0.2), torch.zeros(400), cmds,
                                             torch.randn(400, 15, 3, generator=torch.Generator().manual_seed(0)))
        end = paths[:, -1, :2]
        self.assertLess((end.mean(dim=0) - mean[0, -1, :2]).norm().item(), 0.01)    # same centre
        spread = end.std(dim=0).norm().item()
        self.assertGreater(spread, 0.002)                                             # it is a distribution,
        self.assertLess(spread, 0.05)                                                 # and a narrow one

    def test_controller_with_sampled_paths_keeps_clear_of_an_obstacle(self):
        area, obstacles = [0.0, 0.0, 1.2, 1.0], [[0.6, 0.47, 0.04]]
        start, goal = (0.15, 0.3, 0.4), (1.0, 0.75)
        points, ok = plan_route(start, goal, obstacles, area, BODY_RADIUS + 0.04, body=(-0.11, -0.04, 0.04))
        self.assertTrue(ok)
        route = Route(points)
        mppi = MPPI(self.model, area, obstacles=obstacles, clearance=0.02, planned=True, particles=4)
        gen = torch.Generator().manual_seed(3)
        pose, v, d = torch.tensor([start]), torch.zeros(1), torch.zeros(1)
        history, s, gap = [(0.0, 0.0)], 0.0, math.inf
        for _ in range(120):
            p = pose[0].tolist()
            s = route.project(p[:2], s)
            gap = min(gap, obstacle_gap(p, obstacles))
            if s >= route.length - 0.04:
                break
            steer, motor = mppi.control(p, v.item(), d.item(), history, route, s)
            history = [(motor, steer)]
            with torch.no_grad():       # the car itself is the same model, with its own noise
                pose, v, d = self.model.step(pose, v, d, torch.tensor([history[0]]), torch.randn(1, 3, generator=gen))
        self.assertGreaterEqual(s, route.length - 0.04)
        self.assertGreater(gap, BODY_RADIUS + 0.01)
        self.assertLess(math.dist(pose[0, :2].tolist(), goal), 0.08)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="overhead-sim-")
        base = Path(cls.directory.name)
        rng = np.random.default_rng(7)
        for run in range(6):
            rig = SimRig(start=(rng.uniform(0.8, 1.6), rng.uniform(0.6, 1.0), rng.uniform(-3, 3)), seed=run)
            policy = excitation_policy(AREA, np.random.default_rng(run), [8.0, 10.0, 12.0])
            cls.last_result = run_session(rig, policy, AREA, base / f"run{run}.csv", 30.0)
        torch.set_num_threads(2)
        cls.model, cls.meta = train(sorted(base.glob("run*.csv")), quiet=True, delays=(1,),
                                    nominal_steps=200, residual_steps=300)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_collection_stays_inside_until_time_limit(self):
        self.assertEqual(self.last_result, "overhead_time_limit")

    def test_nominal_fit_finds_the_simulators_steering_trim(self):
        self.assertAlmostEqual(self.model.d0.item(), 1.5, delta=1.0)
        self.assertLess(self.model.k_s.item(), 0)

    def test_network_residual_improves_held_out_prediction(self):
        self.assertTrue(self.model.use_residual)
        self.assertLess(self.meta["residual_loss"], 0.7 * self.meta["nominal_loss"])

    def test_model_round_trips_through_a_file(self):
        path = Path(self.directory.name) / "model.pt"
        self.model.save(path)
        loaded = CarModel.load(path)
        cmds = torch.tensor([[[10.0, 8.0]] * 10])
        with torch.no_grad():
            a = self.model.rollout(torch.zeros(1, 3), torch.tensor([0.1]), torch.tensor([0.0]), cmds)[0]
            b = loaded.rollout(torch.zeros(1, 3), torch.tensor([0.1]), torch.tensor([0.0]), cmds)[0]
        self.assertTrue(torch.allclose(a, b))

    def drive(self, **shape):
        args = argparse.Namespace(goto=None, circle=None, figure8=None, laps=1.0, motor_min=8.0, motor_max=12.0,
                                  tolerance=0.04, steer_sign=-1.0, wheelbase=0.10,
                                  obstacle=[], clearance=0.05, turn_radius=0.37, particles=1, risk=0.25)
        vars(args).update(shape)
        rig, stats = SimRig(start=(0.5, 0.5, 0.3), seed=3), []
        result = run_session(rig, route_policy(args, AREA, self.model, stats), AREA,
                             Path(self.directory.name) / "drive.csv", 80.0)
        return result, stats, rig

    def test_mpc_reaches_a_goal_point(self):
        result, stats, rig = self.drive(goto=[1.8, 1.1])
        self.assertEqual(result, "overhead_done")
        self.assertLess(np.mean(stats), 0.03)
        for _ in range(30):                         # let it coast to rest
            rig.read()
        x, y, _ = rig.true_pose()
        self.assertLess(math.hypot(x - 1.8, y - 1.1), 0.10)
        self.assertFalse(rig.armed)

    def test_mpc_follows_a_circle_inside_the_area(self):
        result, stats, _ = self.drive(circle=0.45)
        self.assertEqual(result, "overhead_done")
        self.assertLess(np.mean(stats), 0.04)

    def gap_driven(self, obstacles):
        run = load_run(Path(self.directory.name) / "drive.csv")["pose"]
        return min(obstacle_gap(row, obstacles) for row in run[~np.isnan(run).any(axis=1)])

    def test_mpc_goes_round_an_obstacle_on_the_route(self):
        obstacles = [[1.15, 0.80, 0.08]]                # on the straight line from the start to the goal
        self.drive(goto=[1.8, 1.1])
        self.assertLess(self.gap_driven(obstacles), BODY_RADIUS)        # without the term: drives through it
        result, _, rig = self.drive(goto=[1.8, 1.1], obstacle=obstacles)
        self.assertEqual(result, "overhead_done")
        self.assertGreater(self.gap_driven(obstacles), BODY_RADIUS + 0.02)
        for _ in range(30):
            rig.read()
        x, y, _ = rig.true_pose()
        self.assertLess(math.hypot(x - 1.8, y - 1.1), 0.10)

    def test_mpc_threads_between_two_obstacles(self):
        obstacles = [[1.0, 0.55, 0.06], [1.35, 1.05, 0.06]]
        result, _, _ = self.drive(goto=[1.8, 1.1], obstacle=obstacles)
        self.assertEqual(result, "overhead_done")
        self.assertGreater(self.gap_driven(obstacles), BODY_RADIUS + 0.02)

    def test_slalom_round_three_obstacles_ends_at_the_goal(self):
        obstacles = [[0.95, 0.72, 0.05], [1.35, 0.95, 0.05], [1.75, 1.18, 0.05]]    # all on the straight line
        result, stats, rig = self.drive(goto=[2.1, 1.35], obstacle=obstacles)
        self.assertEqual(result, "overhead_done")
        self.assertGreater(self.gap_driven(obstacles), BODY_RADIUS + 0.02)
        self.assertLess(np.mean(stats), 0.04)           # it follows the planned detour, not the straight line
        for _ in range(30):
            rig.read()
        x, y, _ = rig.true_pose()
        self.assertLess(math.hypot(x - 2.1, y - 1.35), 0.10)

    def test_mpc_step_with_obstacles_is_fast_enough_for_10_hz(self):
        mppi = MPPI(self.model, AREA, obstacles=[[1.15, 0.8, 0.08], [1.5, 0.6, 0.05]])
        route = Route([(0.5, 0.5), (1.8, 1.1)])
        mppi.control((0.5, 0.5, 0.3), 0.1, 0.0, [(8.0, 0.0)], route, 0.0)
        started = time.perf_counter()
        for _ in range(10):
            mppi.control((0.5, 0.5, 0.3), 0.1, 0.0, [(8.0, 0.0)], route, 0.0)
        self.assertLess((time.perf_counter() - started) / 10, 0.05)

    def test_mpc_step_is_fast_enough_for_10_hz(self):
        mppi, route, est = MPPI(self.model, AREA), Route([(0.5, 0.5), (1.8, 1.1)]), Estimator()
        mppi.control((0.5, 0.5, 0.3), 0.1, 0.0, [(8.0, 0.0)], route, 0.0)
        started = time.perf_counter()
        for _ in range(10):
            mppi.control((0.5, 0.5, 0.3), 0.1, 0.0, [(8.0, 0.0)], route, 0.0)
        self.assertLess((time.perf_counter() - started) / 10, 0.05)

    def test_leaving_the_area_stops_the_run(self):
        rig = SimRig(start=(2.0, 0.8, 0.0), seed=5)
        result = run_session(rig, lambda t, est: (0.0, 10.0, False), AREA,
                             Path(self.directory.name) / "escape.csv", 30.0)
        self.assertEqual(result, "overhead_left_area")
        self.assertFalse(rig.armed)

    def test_lost_tracking_stops_the_run(self):
        rig = SimRig(start=(0.8, 0.8, 0.0), seed=5)
        reads = [0]
        original = rig.read

        def read():
            reads[0] += 1
            t, pose = original()
            return t, (None if reads[0] > 60 else pose)

        rig.read = read
        result = run_session(rig, lambda t, est: (0.0, 8.0, False), AREA,
                             Path(self.directory.name) / "lost.csv", 30.0)
        self.assertEqual(result, "overhead_tracking_lost")
        self.assertFalse(rig.armed)


if __name__ == "__main__":
    unittest.main()
