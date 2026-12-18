"""Offscreen rendering of an episode with a text overlay."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from src.robot import Robot
from src.task import PegInHoleTask, Phase

WIDTH, HEIGHT, FPS = 1280, 720, 30
HOLD_SECONDS = 1.5  # freeze on the last frame
PHASE_COLOR = {Phase.DONE: (30, 130, 60), Phase.FAILED: (190, 40, 40)}


class VideoRecorder:
    """Pass `recorder.on_step` to `run_episode`, then call `close`."""

    def __init__(self, path: Path, title: str, camera: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = imageio.get_writer(str(path), fps=FPS, codec="libx264", quality=8, macro_block_size=8)
        self._title, self._camera = title, camera
        self._renderer: mujoco.Renderer | None = None
        self._frames = 0
        self._peak = 0.0
        font = font_manager.findfont("DejaVu Sans")
        self._large, self._small = ImageFont.truetype(font, 34), ImageFont.truetype(font, 24)

    def on_step(self, robot: Robot, task: PegInHoleTask) -> None:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(robot.model, HEIGHT, WIDTH)
        force = float(np.linalg.norm(task.force))
        self._peak = max(self._peak, force)
        if robot.data.time * FPS < self._frames and not task.finished:
            return
        self._renderer.update_scene(robot.data, camera=self._camera)
        frame = self._overlay(self._renderer.render(), robot.data.time, task, force)
        for _ in range(int(HOLD_SECONDS * FPS) if task.finished else 1):
            self._writer.append_data(frame)
            self._frames += 1

    def _overlay(self, pixels: np.ndarray, time: float, task: PegInHoleTask, force: float) -> np.ndarray:
        image = Image.fromarray(pixels)
        draw = ImageDraw.Draw(image, "RGBA")
        left, top, right = 44, HEIGHT - 196, 640
        draw.rectangle((left - 20, top - 10, right + 20, HEIGHT - 24), fill=(255, 255, 255, 215))
        phase = task.phase.name + (f" ({task.failure_reason})" if task.failure_reason else "")
        limit = task.config.force_limit
        draw.text((left, top), self._title, font=self._small, fill=(60, 60, 60))
        draw.text((left, top + 34), phase, font=self._large, fill=PHASE_COLOR.get(task.phase, (20, 60, 130)))
        line = f"t = {time:.1f} s     wrist force {force:.0f} N     limit {limit:.0f} N"
        draw.text((left, top + 82), line, font=self._small, fill=(20, 20, 20))
        # Force bar: the right end is the force limit, the red mark is the peak so far.
        bar_top, bar_bottom = top + 122, top + 146
        draw.rectangle((left, bar_top, right, bar_bottom), outline=(90, 90, 90), fill=(235, 235, 235))
        draw.rectangle((left, bar_top, left + (right - left) * min(force / limit, 1.0), bar_bottom), fill=(220, 120, 40))
        peak_x = left + (right - left) * min(self._peak / limit, 1.0)
        draw.line((peak_x, bar_top - 4, peak_x, bar_bottom + 4), fill=(150, 30, 30), width=3)
        return np.asarray(image)

    def close(self) -> None:
        self._writer.close()
        if self._renderer is not None:
            self._renderer.close()
