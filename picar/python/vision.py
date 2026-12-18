"""Camera + browser preview worker; runs in a separate process from motor safety."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Empty, Full
import threading
import time


def latest_put(queue, value):
    try:
        queue.put_nowait(value)
        return
    except Full:
        pass
    try:
        queue.get_nowait()
    except Empty:
        pass
    try:
        queue.put_nowait(value)
    except Full:
        pass


def detect_target(frame, config):
    import cv2
    import numpy as np
    shape = config.get("target_shape", "rectangle")
    if shape not in ("rectangle", "round", "any"):
        raise ValueError("target_shape must be rectangle, round, or any")
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    for h0, s0, v0, h1, s1, v1 in config["hsv_ranges"]:
        mask |= cv2.inRange(hsv, np.array([h0, s0, v0], dtype=np.uint8),
                            np.array([h1, s1, v1], dtype=np.uint8))
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < config["min_area_px"]:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if not config["min_aspect_ratio"] <= w / h <= config["max_aspect_ratio"]:
            continue
        fill_box_area = w * h
        perimeter = cv2.arcLength(contour, True)
        if shape == "rectangle":
            polygon = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
            if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                continue
        elif shape == "round":
            # A floor-level circular target projects to an ellipse, often rotated.
            # A finer polygon retains its curved outline while rejecting triangles
            # and rectangles; solidity/circularity reject fragmented blue clutter.
            if perimeter <= 0 or len(contour) < 5:
                continue
            polygon = cv2.approxPolyDP(contour, 0.015 * perimeter, True)
            hull_area = cv2.contourArea(cv2.convexHull(contour))
            if (len(polygon) < 5 or not cv2.isContourConvex(polygon)
                    or hull_area <= 0 or area / hull_area < 0.90
                    or 4 * np.pi * area / (perimeter * perimeter) < 0.35):
                continue
            _, (axis_a, axis_b), _ = cv2.fitEllipse(contour)
            ellipse_area = np.pi * axis_a * axis_b / 4
            if ellipse_area <= 0 or not 0.80 <= area / ellipse_area <= 1.20:
                continue
            _, (box_width, box_height), _ = cv2.minAreaRect(contour)
            fill_box_area = box_width * box_height
        if fill_box_area <= 0 or area / fill_box_area < config["min_fill_ratio"]:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] > 0:
            candidates.append((area, moments["m10"] / moments["m00"], (x, y, w, h)))
    if not candidates:
        return False, 0.0, 0.0, None
    area, centre_x, box = max(candidates, key=lambda candidate: candidate[0])
    return True, float(centre_x), area, box


class Preview:
    def __init__(self, config):
        self.jpeg = None
        self.updated = 0.0
        self.status = {}
        self.lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                # Each request transfers one latest frame. No streaming backlog.
                with owner.lock:
                    jpeg, updated, status = owner.jpeg, owner.updated, owner.status.copy()
                if self.path.split("?", 1)[0] == "/frame.jpg":
                    if jpeg is None or time.monotonic() - updated > 1.0:
                        self.send_error(503, "Camera frame is unavailable or stale")
                        return
                    data, mime = jpeg, "image/jpeg"
                elif self.path.split("?", 1)[0] == "/status":
                    status["preview_age_ms"] = (time.monotonic() - updated) * 1000 if updated else None
                    data, mime = json.dumps(status, allow_nan=False).encode(), "application/json"
                elif self.path == "/":
                    data = b'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>PiCar-X target view</title><style>body{font:18px system-ui;background:#15202b;color:#fff;max-width:850px;margin:2rem auto;padding:1rem}img{width:100%;background:#000}pre{white-space:pre-wrap}</style>
<h1>PiCar-X target view</h1><p>The camera locates the colored target. Ultrasonic distance measures an echo ahead and may refer to a different object.</p><p>The status below shows the current mode.</p>
<img id="camera" alt="Camera unavailable"><pre id="status">Waiting for observations...</pre>
<script>const img=document.getElementById('camera'),out=document.getElementById('status');
async function refresh(){try{const r=await fetch('/frame.jpg?t='+Date.now(),{signal:AbortSignal.timeout(1500)});if(!r.ok)throw Error('Camera unavailable or stale');const url=URL.createObjectURL(await r.blob());const old=img.src;img.src=url;if(old.startsWith('blob:'))URL.revokeObjectURL(old);const s=await (await fetch('/status',{signal:AbortSignal.timeout(1500)})).json();out.textContent=JSON.stringify(s,null,2)}catch(e){img.removeAttribute('src');out.textContent=e.message}setTimeout(refresh,200)}refresh();</script>'''
                    mime = "text/html; charset=utf-8"
                else:
                    self.send_error(404)
                    return
                self.connection.settimeout(1.0)
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", mime)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (OSError, TimeoutError):
                    pass

        class BoundedServer(ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 8
            slots = threading.BoundedSemaphore(4)

            def process_request(self, request, client_address):
                request.settimeout(1.0)
                if not self.slots.acquire(blocking=False):
                    request.close()
                    return
                try:
                    super().process_request(request, client_address)
                except BaseException:
                    self.slots.release()
                    raise

            def process_request_thread(self, request, client_address):
                try:
                    super().process_request_thread(request, client_address)
                finally:
                    self.slots.release()

        self.server = BoundedServer((config["preview_host"], config["preview_port"]), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def update(self, frame, status):
        import cv2
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.lock:
                self.jpeg = data.tobytes()
                self.updated = time.monotonic()
                self.status = status.copy()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def camera_worker(config, queue, stop_event, mock=False, status_queue=None):
    camera = preview = None
    sequence = 0
    status = {}
    try:
        # Mock mode is stdlib-only and never opens camera/GPIO or a browser port.
        if not mock:
            import cv2
            from picamera2 import Picamera2
            camera = Picamera2()
            camera.configure(camera.create_video_configuration(
                main={"size": (config["camera_width"], config["camera_height"]), "format": "RGB888"},
                controls={"FrameRate": config["camera_fps"]}, queue=False, buffer_count=4))
            camera.start()
            if config["preview_port"]:
                try:
                    preview = Preview(config)
                except OSError as error:
                    print(f"Preview unavailable: {error}", flush=True)
        next_preview = 0.0
        while not stop_event.is_set():
            started = time.monotonic_ns() / 1_000_000
            sequence += 1
            if mock:
                width, height = config["camera_width"], config["camera_height"]
                valid, target_x, area, box = True, width * 0.52, 20000.0, None
            else:
                # flush prevents an old pipeline frame being retimestamped as new.
                request = camera.capture_request(flush=True)
                try:
                    frame = request.make_array("main")
                finally:
                    request.release()
                height, width = frame.shape[:2]
                valid, target_x, area, box = detect_target(frame, config)
            observation = {"vision_seq": sequence, "vision_ts_ms": started,
                           "width": width, "height": height, "target_valid": valid,
                           "target_x": target_x, "area": area}
            latest_put(queue, observation)
            if status_queue is not None:
                try:
                    status = status_queue.get_nowait()
                except Empty:
                    pass
            if preview and time.monotonic() >= next_preview:
                if box:
                    x, y, w, h = box
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.circle(frame, (round(target_x), y + h // 2), 5, (255, 255, 255), -1)
                cv2.line(frame, (width // 2, 0), (width // 2, height), (255, 0, 0), 1)
                distance = status.get("distance_cm", 0)
                distance_text = f"{distance:.1f} cm" if status.get("distance_valid") else "INVALID"
                label = f"Target ({config['target_color']}): {'detected' if valid else 'lost'}"
                cv2.putText(frame, label, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                cv2.putText(frame, f"Ultrasonic ahead: {distance_text}", (8, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                cv2.putText(frame, f"{status.get('state', 'DISARMED')} {status.get('reason', '')}",
                            (8, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                preview_status = {**status, **observation}
                displayed_ms = time.monotonic_ns() / 1_000_000
                preview_status["vision_age_ms"] = displayed_ms - started
                if "distance_ts_ms" in status:
                    preview_status["distance_age_ms"] = displayed_ms - status["distance_ts_ms"]
                preview.update(frame, preview_status)
                next_preview = time.monotonic() + 1.0 / config["preview_fps"]
            if mock:
                stop_event.wait(1.0 / config["camera_fps"])
    except Exception as error:
        latest_put(queue, {"vision_seq": sequence + 1, "vision_ts_ms": time.monotonic_ns() / 1_000_000,
                          "width": config["camera_width"], "height": config["camera_height"],
                          "target_valid": False, "target_x": 0.0, "area": 0.0})
        print(f"Camera worker stopped: {error}", flush=True)
    finally:
        if camera:
            camera.close()
        if preview:
            preview.close()
