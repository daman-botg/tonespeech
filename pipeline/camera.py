"""
ToneSpeech — Camera Module
Runs a background thread that continuously captures frames from the webcam
and places them in a queue for the tracking pipeline to consume.
"""

import threading
import queue
import logging
from typing import Optional

import cv2
import numpy as np

import config

logger = logging.getLogger(__name__)


class CameraCapture:
    """
    Threaded webcam capture. Start it once; read the latest frame
    from the `frame_queue` whenever you need it.

    Usage:
        cam = CameraCapture()
        cam.start()
        frame = cam.get_frame()   # returns latest BGR numpy array, or None
        cam.stop()
    """

    def __init__(
        self,
        camera_index: int = config.CAMERA_INDEX,
        width: int = config.CAMERA_WIDTH,
        height: int = config.CAMERA_HEIGHT,
        fps: int = config.CAMERA_FPS,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Only keep the latest frame — old frames are useless in a live pipeline
        self.frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=2)

        self.is_running = False

    # ─── Public API ──────────────────────────────────────────────────────────

    def start(self) -> None:
        """Open the webcam and start the capture thread."""
        self._cap = cv2.VideoCapture(self.camera_index)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera at index {self.camera_index}. "
                "Check that the webcam is connected and not in use by another app."
            )

        # Set resolution and frame rate
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True, name="CameraThread")
        self._thread.start()
        self.is_running = True
        logger.info(f"Camera started: index={self.camera_index}, {self.width}x{self.height} @ {self.fps}fps")

    def stop(self) -> None:
        """Signal the capture thread to stop and release the webcam."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self._cap is not None:
            self._cap.release()
        self.is_running = False
        logger.info("Camera stopped.")

    def get_frame(self) -> Optional[np.ndarray]:
        """
        Return the most recent frame (BGR numpy array), or None if not available.
        Non-blocking — returns immediately.
        """
        try:
            return self.frame_queue.get_nowait()
        except queue.Empty:
            return None

    # ─── Internal ────────────────────────────────────────────────────────────

    def _capture_loop(self) -> None:
        """Background thread: continuously read frames and push to queue."""
        while not self._stop_event.is_set():
            ret, frame = self._cap.read()
            if not ret:
                logger.warning("Failed to read frame from camera. Retrying...")
                continue

            # Flip horizontally so it acts like a mirror (more natural for the user)
            frame = cv2.flip(frame, 1)

            # Drop stale frames to keep queue fresh
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass

            self.frame_queue.put(frame)
