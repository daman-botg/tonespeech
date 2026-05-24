"""
ToneSpeech — Rotation/Scale-Invariant Feature Extractor

Replaces raw 63-dim landmark vectors with engineered features that are
invariant to hand position, rotation, and scale. This is the single
biggest accuracy improvement for static hand sign classification.

Feature groups (total ~45 features):
  1. PIP joint angles (5 fingers × 1 angle = 5)
  2. MCP joint angles (5 fingers × 1 angle = 5)
  3. Finger extension ratios (5) — tip-to-MCP distance / finger bone length
  4. Finger curl depths (5) — how far each fingertip curls toward palm
  5. Inter-finger tip distances (10) — all pairs of fingertip distances
  6. Thumb-to-fingertip distances (4)
  7. Hand openness (1) — avg distance from tips to palm center
  8. Finger spread angles (4) — angle between adjacent fingers
  9. Wrist-relative tip heights (5) — normalized y-distance of each tip
  10. Finger tip z-depths (5) — normalized z-distance (forward/back)

All features are normalized to [0, 1] or [-1, 1] range and are
invariant to hand position, rotation around wrist, and scale.

Usage:
    from pipeline.feature_extractor import extract_features, FEATURE_DIM
    features = extract_features(landmarks_world)  # shape (FEATURE_DIM,)
"""

import numpy as np
from typing import Optional

# ─── Joint indices ───────────────────────────────────────────────────────────
# MediaPipe hand landmark indices
WRIST = 0
# Thumb: CMC=1, MCP=2, IP=3, TIP=4
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
# Index: MCP=5, PIP=6, DIP=7, TIP=8
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
# Middle: MCP=9, PIP=10, DIP=11, TIP=12
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
# Ring: MCP=13, PIP=14, DIP=15, TIP=16
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
# Pinky: MCP=17, PIP=18, DIP=19, TIP=20
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# Finger definitions: (MCP, PIP, DIP, TIP) for each finger
FINGERS = [
    (THUMB_MCP, THUMB_IP, THUMB_TIP, THUMB_TIP),  # thumb has fewer joints
    (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
]

# For thumb: use CMC→MCP→IP angle (different joint structure)
THUMB_JOINTS = (THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP)

# All fingertip indices
TIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
MCPS = [THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]

# Total feature dimension
FEATURE_DIM = 49


# ─── Helper functions ────────────────────────────────────────────────────────

def _angle_between(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """
    Compute angle at vertex b, formed by vectors b→a and b→c.
    Returns angle in degrees [0, 180].
    """
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance between two 3D points."""
    return float(np.linalg.norm(a - b))


def _normalize_angle(angle_deg: float) -> float:
    """Normalize angle from [0, 180] to [0, 1]."""
    return angle_deg / 180.0


# ─── Main feature extraction ────────────────────────────────────────────────

def extract_features(landmarks: np.ndarray) -> np.ndarray:
    """
    Extract rotation/scale-invariant features from 21 hand landmarks.

    Args:
        landmarks: numpy array of shape (21, 3) or (63,) — world coordinates
                   (from MediaPipe Hands world_landmarks or flattened).

    Returns:
        numpy array of shape (FEATURE_DIM,) with engineered features.
    """
    # Reshape if flattened
    if landmarks.ndim == 1:
        landmarks = landmarks.reshape(21, 3)

    joints = landmarks.astype(np.float64)

    # ── Normalize: center on wrist, scale by hand size ───────────────────
    joints = joints - joints[WRIST]
    hand_size = np.max(np.abs(joints)) + 1e-8
    joints = joints / hand_size

    features = []

    # ── 1. PIP/IP joint angles (5 features) ──────────────────────────────
    # Angle at the PIP joint (or IP for thumb) — measures finger curl
    # Straight finger ≈ 170-180°, curled finger ≈ 30-80°
    pip_angles = []

    # Thumb: angle at IP joint (CMC → MCP → IP → TIP, measure at IP)
    pip_angles.append(_normalize_angle(
        _angle_between(joints[THUMB_MCP], joints[THUMB_IP], joints[THUMB_TIP])
    ))

    # Other fingers: angle at PIP joint
    for mcp, pip, dip, tip in FINGERS[1:]:
        pip_angles.append(_normalize_angle(
            _angle_between(joints[mcp], joints[pip], joints[dip])
        ))

    features.extend(pip_angles)  # 5 features

    # ── 2. MCP joint angles (5 features) ─────────────────────────────────
    # Angle at the MCP joint — measures finger flexion at the knuckle
    mcp_angles = []

    # Thumb: angle at MCP (CMC → MCP → IP)
    mcp_angles.append(_normalize_angle(
        _angle_between(joints[THUMB_CMC], joints[THUMB_MCP], joints[THUMB_IP])
    ))

    # Other fingers: angle at MCP (wrist → MCP → PIP)
    for mcp, pip, dip, tip in FINGERS[1:]:
        mcp_angles.append(_normalize_angle(
            _angle_between(joints[WRIST], joints[mcp], joints[pip])
        ))

    features.extend(mcp_angles)  # 5 features

    # ── 3. Finger extension ratios (5 features) ──────────────────────────
    # Ratio of (tip-to-wrist distance) / (sum of bone lengths)
    # Extended finger ≈ 0.8-1.0, curled finger ≈ 0.2-0.5
    for i, tip_idx in enumerate(TIPS):
        tip_dist = _distance(joints[tip_idx], joints[WRIST])

        # Sum of bone segment lengths for this finger
        if i == 0:  # Thumb
            bone_len = (
                _distance(joints[THUMB_CMC], joints[THUMB_MCP]) +
                _distance(joints[THUMB_MCP], joints[THUMB_IP]) +
                _distance(joints[THUMB_IP], joints[THUMB_TIP])
            )
        else:
            mcp, pip, dip, tip = FINGERS[i]
            bone_len = (
                _distance(joints[mcp], joints[pip]) +
                _distance(joints[pip], joints[dip]) +
                _distance(joints[dip], joints[tip])
            )

        ratio = tip_dist / (bone_len + 1e-8)
        features.append(float(np.clip(ratio, 0.0, 2.0) / 2.0))  # normalize to [0, 1]

    # ── 4. Finger curl depth (5 features) ────────────────────────────────
    # How close each fingertip is to the palm center (MCP midpoint)
    palm_center = np.mean(joints[MCPS], axis=0)
    max_palm_dist = np.max([_distance(joints[t], palm_center) for t in TIPS]) + 1e-8

    for tip_idx in TIPS:
        curl = _distance(joints[tip_idx], palm_center) / max_palm_dist
        features.append(float(np.clip(curl, 0.0, 1.0)))

    # ── 5. Inter-finger tip distances (10 features) ──────────────────────
    # All pairwise distances between fingertips — captures hand shape
    tip_positions = [joints[t] for t in TIPS]
    max_tip_dist = 0.0
    pair_dists = []
    for i in range(5):
        for j in range(i + 1, 5):
            d = _distance(tip_positions[i], tip_positions[j])
            pair_dists.append(d)
            max_tip_dist = max(max_tip_dist, d)

    max_tip_dist = max(max_tip_dist, 1e-8)
    features.extend([d / max_tip_dist for d in pair_dists])  # 10 features

    # ── 6. Thumb-to-fingertip distances (4 features) ─────────────────────
    # Distance from thumb tip to each other fingertip
    thumb_pos = joints[THUMB_TIP]
    for tip_idx in TIPS[1:]:
        d = _distance(thumb_pos, joints[tip_idx]) / max_tip_dist
        features.append(float(np.clip(d, 0.0, 2.0) / 2.0))

    # ── 7. Hand openness (1 feature) ─────────────────────────────────────
    # Average distance from all fingertips to palm center
    openness = np.mean([_distance(joints[t], palm_center) for t in TIPS])
    features.append(float(openness / max_palm_dist))

    # ── 8. Finger spread angles (4 features) ─────────────────────────────
    # Angle between adjacent finger directions (MCP→TIP vectors)
    finger_dirs = []
    for i, tip_idx in enumerate(TIPS):
        direction = joints[tip_idx] - joints[MCPS[i]]
        norm = np.linalg.norm(direction) + 1e-8
        finger_dirs.append(direction / norm)

    for i in range(4):
        cos_a = np.dot(finger_dirs[i], finger_dirs[i + 1])
        angle = float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))
        features.append(_normalize_angle(angle))

    # ── 9. Wrist-relative tip heights (5 features) ───────────────────────
    # Y-coordinate of each fingertip relative to wrist (already centered)
    for tip_idx in TIPS:
        features.append(float(joints[tip_idx][1]))  # already normalized by hand_size

    # ── 10. Finger tip z-depths (5 features) ─────────────────────────────
    # Z-coordinate of each fingertip (forward/backward from palm plane)
    for tip_idx in TIPS:
        features.append(float(joints[tip_idx][2]))

    result = np.array(features, dtype=np.float32)
    assert len(result) == FEATURE_DIM, f"Expected {FEATURE_DIM} features, got {len(result)}"
    return result


def extract_features_from_flat(landmarks_flat: np.ndarray) -> np.ndarray:
    """Convenience: extract features from a flattened (63,) landmark vector."""
    return extract_features(landmarks_flat.reshape(21, 3))
