"""Background camera capture with per-frame host timestamps (same clock as the bus log)."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2


def find_camera(c: dict) -> int:
    """DirectShow index of the camera whose name contains c['name'] (never another camera)."""
    if not c.get("name"):
        return c["index"]
    from pygrabber.dshow_graph import FilterGraph
    names = FilterGraph().get_input_devices()
    hits = [i for i, n in enumerate(names) if c["name"].lower() in n.lower()]
    if not hits:
        raise RuntimeError(f"camera '{c['name']}' not found (devices: {names})")
    return hits[0]


class CameraRecorder(threading.Thread):
    def __init__(self, cfg: dict, out_dir: Path, clock0: float):
        super().__init__(daemon=True)
        self.cfg, self.out_dir, self.clock0 = cfg, Path(out_dir), clock0
        self.stop_event = threading.Event()
        self.ready = threading.Event()
        self.error: str | None = None
        self.frames = 0
        self.last_frame = None
        self.props: dict = {}

    def run(self) -> None:
        c = self.cfg
        # DirectShow only: device indices differ between backends (MSMF index 1 is the laptop's
        # own camera here), so never fall back to another backend - that records the wrong camera.
        try:
            c = dict(c, index=find_camera(c))
        except RuntimeError as ex:
            self.error = str(ex)
            self.ready.set()
            return
        cap = cv2.VideoCapture(c["index"], cv2.CAP_DSHOW)
        self.backend = "DSHOW"
        try:
            if not cap.isOpened():
                self.error = (f"camera {c['index']} (Brio) not available - is another app "
                              f"(video call, Camera app, browser) using it?")
                return
            # Order matters on DirectShow: size first, then MJPG (else YUY2 at ~5 fps for 720p).
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, c["width"])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c["height"])
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            if c.get("autofocus") is False:
                cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            if c.get("exposure") is not None:
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                cap.set(cv2.CAP_PROP_EXPOSURE, c["exposure"])
            for _ in range(10):        # let auto exposure settle
                cap.read()
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.props = dict(index=c["index"], backend=self.backend, width=w, height=h, fps_requested=c["fps"],
                              fps_reported=cap.get(cv2.CAP_PROP_FPS),
                              exposure=cap.get(cv2.CAP_PROP_EXPOSURE),
                              autofocus=cap.get(cv2.CAP_PROP_AUTOFOCUS))
            writer = cv2.VideoWriter(str(self.out_dir / "camera.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), c["fps"], (w, h))
            with open(self.out_dir / "camera_timestamps.csv", "w", buffering=1 << 16) as ts:
                ts.write("frame,t\n")
                self.ready.set()
                while not self.stop_event.is_set():
                    ok, frame = cap.read()
                    t = time.perf_counter() - self.clock0   # time the frame reached the host
                    if not ok:
                        continue
                    writer.write(frame)
                    self.last_frame = frame
                    ts.write(f"{self.frames},{t:.6f}\n")
                    self.frames += 1
            writer.release()
        except Exception as ex:  # keep the arm loop alive if the camera fails
            self.error = repr(ex)
        finally:
            cap.release()
            self.ready.set()

    def stop(self) -> None:
        self.stop_event.set()
        self.join(timeout=5)
