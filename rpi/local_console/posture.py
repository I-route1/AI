"""Estimate a forward-head cue from a single, reasonably side-on camera view."""

import math

from rpi.posture_heuristic import L_EAR, L_SHOULDER, NOSE, R_EAR, R_SHOULDER


def _visible_point(keypoints, index, image_shape):
    height, width = image_shape[:2]
    try:
        x, y, confidence = map(float, keypoints[index])
    except (IndexError, TypeError, ValueError):
        return None
    if (not all(math.isfinite(value) for value in (x, y, confidence))
            or not (0 <= x < width and 0 <= y < height and 0.45 <= confidence <= 1)):
        return None
    return x, y


def forward_head_warning(keypoints, image_shape):
    """Return None when the pose cannot support a side-view comparison."""
    nose = _visible_point(keypoints, NOSE, image_shape)
    left = _visible_point(keypoints, L_SHOULDER, image_shape)
    right = _visible_point(keypoints, R_SHOULDER, image_shape)
    if nose is None or left is None or right is None:
        return None

    ears = [point for index in (L_EAR, R_EAR)
            if (point := _visible_point(keypoints, index, image_shape)) is not None]
    if not ears:
        return None
    offsets = [nose[0] - ear[0] for ear in ears]
    if min(offsets) <= 0 <= max(offsets):
        return None

    offset, ear = max(zip(offsets, ears), key=lambda item: abs(item[0]))
    head_span = abs(offset)
    shoulder_x = (left[0] + right[0]) / 2
    shoulder_y = (left[1] + right[1]) / 2
    if (head_span < image_shape[1] * 0.015
            or math.dist(left, right) > 1.25 * head_span
            or shoulder_y - ear[1] < 0.25 * head_span):
        return None

    forward_offset = (ear[0] - shoulder_x) * math.copysign(1, offset)
    return forward_offset >= 0.7 * head_span
