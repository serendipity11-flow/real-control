"""Hardware-free adapter checks; image checks run when OpenCV is available."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from hardware import Hardware, calibrated_copy

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "config.json").read_text())

    def test_calibration_original_unchanged(self):
        content = (b"# existing saved offsets\npicarx_dir_servo = -3.5\n"
                   b"picarx_cam_pan_servo = 1\npicarx_cam_tilt_servo = -4\n"
                   b"picarx_dir_motor = [1, -1]\nunrelated = keep me\n")
        with tempfile.TemporaryDirectory() as directory:
            source, copied = Path(directory) / "original", Path(directory) / "copy"
            source.write_bytes(content)
            calibrated_copy(source, copied)
            self.assertEqual(content, source.read_bytes())
            self.assertEqual(content, copied.read_bytes())
            copied.write_text("changed private copy")
            self.assertEqual(content, source.read_bytes())

    def test_missing_calibration_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "original"
            source.write_text("picarx_dir_servo = 0\n")
            with self.assertRaises(RuntimeError):
                calibrated_copy(source, Path(directory) / "copy")

    def test_modes_cannot_accidentally_drive(self):
        for mode in ("observe", "steering"):
            hardware = Hardware({**self.config, "mode": mode}, mock=True)
            with self.assertRaises(ValueError):
                hardware.apply(10.0, 1.0)
            self.assertEqual(hardware.motor, 0)
            hardware.apply(10.0, 0.0)
            self.assertEqual(hardware.steering, 0 if mode == "observe" else 10)

    def test_motor_bounds_and_shutdown(self):
        hardware = Hardware({**self.config, "mode": "drive"}, mock=True)
        hardware.apply(0.0, 12.0)
        self.assertEqual(hardware.motor, 12)
        for motor in (-1, 21, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                hardware.apply(0.0, motor)
            self.assertEqual(hardware.motor, 0)
        hardware.apply(10.0, 12.0)
        hardware.close()
        self.assertEqual(hardware.motor, 0)


@unittest.skipIf(cv2 is None, "OpenCV/numpy unavailable; run with Pi system Python after installation")
class VisionTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "config.json").read_text())
        self.config.update(target_color="green", target_shape="rectangle",
                           hsv_ranges=[[35, 90, 60, 85, 255, 255]])

    def test_green_rectangle_and_centroid(self):
        from vision import detect_target
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(frame, (360, 120), (480, 260), (0, 255, 0), -1)
        valid, x, area, _ = detect_target(frame, self.config)
        self.assertTrue(valid)
        self.assertAlmostEqual(x, 420.0, delta=1.0)
        self.assertGreater(area, 15000)

    def test_wrong_color_noise_and_nonrectangle(self):
        from vision import detect_target
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(frame, (80, 80), (250, 250), (0, 0, 255), -1)
        cv2.rectangle(frame, (400, 80), (410, 90), (0, 255, 0), -1)
        cv2.circle(frame, (400, 300), 50, (0, 255, 0), -1)
        self.assertFalse(detect_target(frame, self.config)[0])

    def test_red_wraparound_ranges(self):
        from vision import detect_target
        config = {**self.config, "target_color": "red", "hsv_ranges":
                  [[0, 100, 70, 10, 255, 255], [170, 100, 70, 179, 255, 255]]}
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(frame, (200, 100), (340, 260), (0, 0, 255), -1)
        self.assertTrue(detect_target(frame, config)[0])

    def test_blue_round_and_perspective_ellipses(self):
        from vision import detect_target
        config = {**self.config, "target_color": "blue", "target_shape": "round",
                  "hsv_ranges": [[90, 80, 40, 135, 255, 255]],
                  "min_aspect_ratio": 0.25, "max_aspect_ratio": 4.0}
        for axes, angle in (((65, 65), 0), ((120, 40), 0), ((110, 32), 40)):
            with self.subTest(axes=axes, angle=angle):
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.ellipse(frame, (360, 250), axes, angle, 0, 360, (255, 0, 0), -1)
                valid, x, area, _ = detect_target(frame, config)
                self.assertTrue(valid)
                self.assertAlmostEqual(x, 360, delta=1.0)
                self.assertGreater(area, 9000)

    def test_round_mode_rejects_blue_triangle_rectangle_and_wrong_color(self):
        from vision import detect_target
        config = {**self.config, "target_color": "blue", "target_shape": "round",
                  "hsv_ranges": [[90, 80, 40, 135, 255, 255]], "min_fill_ratio": 0.3}
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.fillConvexPoly(frame, np.array([[40, 210], [110, 60], [180, 210]]), (255, 0, 0))
        cv2.rectangle(frame, (230, 80), (390, 220), (255, 0, 0), -1)
        cv2.circle(frame, (490, 310), 65, (0, 255, 0), -1)
        self.assertFalse(detect_target(frame, config)[0])

    def test_pale_blue_pad_separates_from_touching_dark_blue_background(self):
        from vision import detect_target
        config = json.loads((ROOT / "config.json").read_text())
        config.update(target_color="blue", target_shape="round",
                      hsv_ranges=[[90, 45, 120, 135, 255, 255]])
        # Saved Pi image: pad interior HSV median (101,78,159). Its original
        # S>=80 threshold fragmented it; low V also merged blue background.
        # Settled live frames vary down to saturation 58 and brighten background.
        for saturation, brightness in ((78, 159), (57, 176)):
            with self.subTest(saturation=saturation, brightness=brightness):
                hsv = np.full((480, 640, 3), (0, 0, 35), dtype=np.uint8)
                cv2.rectangle(hsv, (150, 0), (280, 150), (105, 140, 115), -1)
                self.assertFalse(detect_target(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), config)[0])
                cv2.ellipse(hsv, (386, 142), (177, 33), 10, 0, 360,
                            (101, saturation, brightness), -1)
                valid, x, area, box = detect_target(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), config)
                self.assertTrue(valid)
                self.assertAlmostEqual(x, 386, delta=1)
                self.assertGreater(area, 17000)
                self.assertGreater(box[1], 80)

    def test_any_shape_keeps_color_and_size_filters(self):
        from vision import detect_target
        config = {**self.config, "target_shape": "any", "min_fill_ratio": 0.3}
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.fillConvexPoly(frame, np.array([[200, 300], [300, 100], [400, 300]]), (0, 255, 0))
        self.assertTrue(detect_target(frame, config)[0])
        config["min_area_px"] = 30000
        self.assertFalse(detect_target(frame, config)[0])


class TargetConfigurationTests(unittest.TestCase):
    def test_shape_settings_and_legacy_rectangle_default(self):
        from configuration import load_config
        config = json.loads((ROOT / "config.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for shape in ("rectangle", "round", "any"):
                config["target_shape"] = shape
                path.write_text(json.dumps(config))
                self.assertEqual(load_config(path)["target_shape"], shape)
            config.pop("target_shape")
            path.write_text(json.dumps(config))
            self.assertEqual(load_config(path)["target_shape"], "rectangle")
            for shape in ("triangle", 4, None):
                config["target_shape"] = shape
                path.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, "target_shape"):
                    load_config(path)


if __name__ == "__main__":
    unittest.main()
