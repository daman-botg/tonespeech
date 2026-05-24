"""
ToneSpeech — Face Tracker Module
Uses MediaPipe Face Mesh to extract 468 (or 478 with iris) landmarks per face.
These landmarks are the raw input for the Emotion Engine's Action Unit scoring.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

import config

logger = logging.getLogger(__name__)

# ─── Key landmark indices used by the Emotion Engine ─────────────────────────
# These are stable MediaPipe Face Mesh indices — do not change.
# Reference: https://github.com/google/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png

# Eyebrows
LEFT_EYEBROW_INNER = 107    # Inner left brow (AU1 reference — inner brow raise)
LEFT_EYEBROW_OUTER = 70     # Outer left brow (AU2 reference — outer brow raise)
RIGHT_EYEBROW_INNER = 336
RIGHT_EYEBROW_OUTER = 300

# Upper eyelids (for eye widening — AU5)
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374

# Nose bridge (reference point for brow distance measurement)
NOSE_BRIDGE = 6
NOSE_TIP = 4

# Forehead center (stable reference point)
FOREHEAD_CENTER = 10

# Chin / jaw
CHIN = 152

# Lip corners (AU12 — smile pull; AU15 — lip corner depress)
LEFT_LIP_CORNER = 61
RIGHT_LIP_CORNER = 291

# Upper and lower lip (AU20/22 — lip stretch/funnel; AU23/24 — lip press)
UPPER_LIP_CENTER = 13
LOWER_LIP_CENTER = 14
UPPER_LIP_TOP = 0
LOWER_LIP_BOTTOM = 17

# Cheeks (AU6 — cheek raiser)
LEFT_CHEEK = 50
RIGHT_CHEEK = 280

# Lip corner depression reference (AU15 — corners pulled down)
LEFT_LIP_CORNER_LOWER = 146
RIGHT_LIP_CORNER_LOWER = 375

# Chin raise reference (AU17)
CHIN_RAISE_REF = 199


@dataclass
class FaceResult:
    """
    Output from MediaPipe Face Mesh for one detected face.

    landmarks: np.ndarray of shape (468, 3) or (478, 3) if iris enabled.
        Each row is (x, y, z) normalized 0–1 relative to image size.
        z is relative depth (negative = closer to camera).

    image_h, image_w: frame dimensions, needed to convert normalized
        coordinates to pixel coordinates for distance measurements.
    """
    landmarks: np.ndarray     # shape (468 or 478, 3)
    image_h: int
    image_w: int

    def get_point(self, index: int) -> np.ndarray:
        """Return the (x, y, z) for a landmark index as pixel-scaled xy + raw z."""
        lm = self.landmarks[index]
        return np.array([lm[0] * self.image_w, lm[1] * self.image_h, lm[2]], dtype=np.float32)

    def pixel_distance(self, idx_a: int, idx_b: int) -> float:
        """Euclidean pixel distance between two landmarks (ignores z)."""
        a = self.get_point(idx_a)[:2]
        b = self.get_point(idx_b)[:2]
        return float(np.linalg.norm(a - b))

    def face_height(self) -> float:
        """
        Approximate face height in pixels (forehead → chin).
        Used as a normalization denominator for AU ratios.
        """
        return self.pixel_distance(FOREHEAD_CENTER, CHIN)


class FaceTracker:
    """
    Wraps MediaPipe Face Mesh. Call process(frame) on each BGR frame.

    Returns a FaceResult if a face is detected, else None.
    Optionally draws face mesh contours onto the frame in-place.
    """

    def __init__(
        self,
        min_detection_confidence: float = config.FACE_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = config.FACE_MIN_TRACKING_CONFIDENCE,
        refine_landmarks: bool = config.FACE_REFINE_LANDMARKS,
    ) -> None:
        self._mp_face_mesh = mp.solutions.face_mesh
        self._mp_drawing = mp.solutions.drawing_utils
        self._mp_drawing_styles = mp.solutions.drawing_styles

        self._face_mesh = self._mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=refine_landmarks,     # adds iris landmarks
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        logger.info(f"FaceTracker initialized (refine_landmarks={refine_landmarks}).")

    def process(
        self, frame: np.ndarray, draw_mesh: bool = False
    ) -> Optional[FaceResult]:
        """
        Process a BGR frame.

        Args:
            frame: BGR numpy array from OpenCV.
            draw_mesh: If True, draws the full face mesh onto frame in-place.
                       Usually False for the emotion overlay (too noisy);
                       the UI draws a simplified version.

        Returns:
            FaceResult for the first detected face, or None.
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._face_mesh.process(rgb)
        rgb.flags.writeable = True

        if not results.multi_face_landmarks:
            return None

        face_landmarks = results.multi_face_landmarks[0]

        if draw_mesh:
            self._mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=self._mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=self._mp_drawing_styles.get_default_face_mesh_tesselation_style(),
            )
            self._mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=self._mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=self._mp_drawing_styles.get_default_face_mesh_contours_style(),
            )

        landmarks = np.array(
            [[lm.x, lm.y, lm.z] for lm in face_landmarks.landmark],
            dtype=np.float32,
        )

        return FaceResult(landmarks=landmarks, image_h=h, image_w=w)

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._face_mesh.close()
        logger.info("FaceTracker closed.")
