"""Offline MP4 recording utilities for tracking benchmark episodes."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .mujoco_plant import UnifiedMujocoPlant, _require_mujoco

_DEFAULT_TRACK_BODY_NAME = "pelvis"
_DEFAULT_CAMERA_DISTANCE = 3.0
_DEFAULT_CAMERA_AZIMUTH = -130.0
_DEFAULT_CAMERA_ELEVATION = -20.0
_VIDEO_SIZE_ALIGNMENT = 16


def configure_headless_video_rendering() -> None:
    """Configure MuJoCo for headless offscreen rendering if not set already."""
    backend = os.environ.get("MUJOCO_GL")
    if backend is None:
        os.environ["MUJOCO_GL"] = "egl"
        backend = "egl"

    if backend == "osmesa":
        os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
        return

    if backend != "glfw":
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def _require_imageio():
    try:
        import imageio.v2 as imageio  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "Failed to import `imageio` for MP4 recording. "
            "Use /home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python "
            "or install imageio[ffmpeg]."
        ) from exc
    return imageio


def _round_up_to_alignment(value: int, alignment: int) -> int:
    if value <= 0:
        raise ValueError(f"Expected a positive integer, got {value}")
    return ((int(value) + alignment - 1) // alignment) * alignment


class TrackingBenchmarkVideoRecorder:
    """Stream frames from the benchmark plant to an MP4 file."""

    def __init__(
        self,
        plant: UnifiedMujocoPlant,
        *,
        output_path: str | Path,
        fps: int,
        width: int = 1280,
        height: int = 720,
        track_body_name: str = _DEFAULT_TRACK_BODY_NAME,
        camera_distance: float = _DEFAULT_CAMERA_DISTANCE,
        camera_azimuth: float = _DEFAULT_CAMERA_AZIMUTH,
        camera_elevation: float = _DEFAULT_CAMERA_ELEVATION,
    ) -> None:
        if int(fps) <= 0:
            raise ValueError(f"fps must be positive, got {fps}")

        mujoco = _require_mujoco()
        imageio = _require_imageio()

        self.plant = plant
        self.output_path = Path(output_path)
        if self.output_path.suffix.lower() != ".mp4":
            self.output_path = self.output_path.with_suffix(".mp4")
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        self.fps = int(fps)
        self.width = _round_up_to_alignment(int(width), _VIDEO_SIZE_ALIGNMENT)
        self.height = _round_up_to_alignment(int(height), _VIDEO_SIZE_ALIGNMENT)
        self.track_body_name = str(track_body_name)
        self.camera_distance = float(camera_distance)
        self.camera_azimuth = float(camera_azimuth)
        self.camera_elevation = float(camera_elevation)
        self.frame_count = 0
        self._expected_total_frames: int | None = None
        self._progress_report_every_frames: int = 1
        self._next_progress_report_frame: int = 1
        self._last_reported_frame: int = -1

        self._renderer = None
        self._writer = None
        self._camera = None

        try:
            self.plant.model.vis.global_.offwidth = max(
                int(self.plant.model.vis.global_.offwidth),
                self.width,
            )
            self.plant.model.vis.global_.offheight = max(
                int(self.plant.model.vis.global_.offheight),
                self.height,
            )

            self._renderer = mujoco.Renderer(
                self.plant.model,
                height=self.height,
                width=self.width,
            )
            self._camera = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(self._camera)
            self._camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self._camera.trackbodyid = int(self.plant.get_body_ids([self.track_body_name])[0])
            self._camera.distance = self.camera_distance
            self._camera.azimuth = self.camera_azimuth
            self._camera.elevation = self.camera_elevation

            mujoco.mj_forward(self.plant.model, self.plant.data)

            self._writer = imageio.get_writer(
                str(self.output_path),
                fps=self.fps,
                codec="libx264",
                quality=6,
                pixelformat="yuv420p",
                macro_block_size=_VIDEO_SIZE_ALIGNMENT,
            )
        except Exception:
            self.close()
            raise

    def set_expected_total_frames(self, total_frames: int) -> None:
        total = int(total_frames)
        if total <= 0:
            raise ValueError(f"Expected positive total_frames, got {total_frames}")
        self._expected_total_frames = total
        self._progress_report_every_frames = max(1, total // 20)
        self._next_progress_report_frame = self._progress_report_every_frames
        self._last_reported_frame = -1
        print(f"mp4_recording_progress: 0/{total} (0.0%)")

    def _maybe_report_progress(self) -> None:
        total = self._expected_total_frames
        if total is None:
            return

        should_report = (
            self.frame_count >= total
            or self.frame_count >= self._next_progress_report_frame
        )
        if not should_report:
            return

        if self.frame_count == self._last_reported_frame:
            return

        percent = 100.0 * float(self.frame_count) / float(total)
        percent = min(100.0, percent)
        print(f"mp4_recording_progress: {self.frame_count}/{total} ({percent:.1f}%)")
        self._last_reported_frame = self.frame_count
        while self._next_progress_report_frame <= self.frame_count:
            self._next_progress_report_frame += self._progress_report_every_frames

    def capture_frame(self) -> None:
        if self._renderer is None or self._writer is None or self._camera is None:
            raise RuntimeError("Video recorder is not initialized.")

        self._renderer.update_scene(self.plant.data, camera=self._camera)
        frame = self._renderer.render()
        self._writer.append_data(frame)
        self.frame_count += 1
        self._maybe_report_progress()

    def close(self) -> None:
        writer = self._writer
        self._writer = None
        if writer is not None:
            writer.close()

        renderer = self._renderer
        self._renderer = None
        if renderer is not None and hasattr(renderer, "close"):
            renderer.close()


def _load_video_frame_count(reader: object) -> int:
    if not hasattr(reader, "count_frames"):
        raise RuntimeError("Video reader does not support count_frames().")
    count = int(reader.count_frames())  # type: ignore[attr-defined]
    if count <= 0:
        raise ValueError(f"Expected positive frame count, got {count}")
    return count


def _pad_frame_height(frame: np.ndarray, *, target_height: int) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim != 3:
        raise ValueError(f"Expected frame rank 3 [H, W, C], got shape {arr.shape}")
    height = int(arr.shape[0])
    if height == target_height:
        return arr
    if height > target_height:
        raise ValueError(f"Frame height {height} exceeds target_height {target_height}")
    pad_height = target_height - height
    return np.pad(arr, ((0, pad_height), (0, 0), (0, 0)), mode="edge")


def combine_side_by_side_mp4(
    *,
    left_video_path: str | Path,
    right_video_path: str | Path,
    output_path: str | Path,
    fps: int,
    left_pad_start_frames: int = 0,
    right_pad_start_frames: int = 0,
) -> int:
    """Combine two MP4 videos into one side-by-side MP4.

    The shorter stream can be front-padded by repeating its first frame, and
    either stream is tail-padded by repeating its last frame so both sides stay
    aligned for the full output duration.
    """
    if int(fps) <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    imageio = _require_imageio()

    left_path = Path(left_video_path)
    right_path = Path(right_video_path)
    out_path = Path(output_path)
    if out_path.suffix.lower() != ".mp4":
        out_path = out_path.with_suffix(".mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not left_path.exists():
        raise FileNotFoundError(left_path)
    if not right_path.exists():
        raise FileNotFoundError(right_path)

    left_reader = None
    right_reader = None
    writer = None
    try:
        left_reader = imageio.get_reader(str(left_path))
        right_reader = imageio.get_reader(str(right_path))

        left_count = _load_video_frame_count(left_reader)
        right_count = _load_video_frame_count(right_reader)
        left_first = np.asarray(left_reader.get_data(0))
        right_first = np.asarray(right_reader.get_data(0))
        left_last = np.asarray(left_reader.get_data(left_count - 1))
        right_last = np.asarray(right_reader.get_data(right_count - 1))

        total_frames = max(
            int(left_pad_start_frames) + left_count,
            int(right_pad_start_frames) + right_count,
        )
        if total_frames <= 0:
            raise ValueError("No frames available to combine.")

        target_height = max(int(left_first.shape[0]), int(right_first.shape[0]))
        print(f"compare_mp4_progress: 0/{total_frames} (0.0%)")

        writer = imageio.get_writer(
            str(out_path),
            fps=int(fps),
            codec="libx264",
            quality=6,
            pixelformat="yuv420p",
            macro_block_size=_VIDEO_SIZE_ALIGNMENT,
        )

        report_every = max(1, total_frames // 20)
        for output_idx in range(total_frames):
            left_src_idx = output_idx - int(left_pad_start_frames)
            right_src_idx = output_idx - int(right_pad_start_frames)

            if left_src_idx < 0:
                left_frame = left_first
            elif left_src_idx >= left_count:
                left_frame = left_last
            else:
                left_frame = np.asarray(left_reader.get_data(left_src_idx))

            if right_src_idx < 0:
                right_frame = right_first
            elif right_src_idx >= right_count:
                right_frame = right_last
            else:
                right_frame = np.asarray(right_reader.get_data(right_src_idx))

            left_frame = _pad_frame_height(left_frame, target_height=target_height)
            right_frame = _pad_frame_height(right_frame, target_height=target_height)
            writer.append_data(np.concatenate([left_frame, right_frame], axis=1))

            frame_num = output_idx + 1
            if frame_num == total_frames or frame_num % report_every == 0:
                percent = 100.0 * float(frame_num) / float(total_frames)
                print(f"compare_mp4_progress: {frame_num}/{total_frames} ({percent:.1f}%)")

        return total_frames
    finally:
        if writer is not None:
            writer.close()
        if left_reader is not None and hasattr(left_reader, "close"):
            left_reader.close()
        if right_reader is not None and hasattr(right_reader, "close"):
            right_reader.close()
