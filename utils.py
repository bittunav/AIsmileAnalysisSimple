import cv2
import numpy as np
import mediapipe as mp


def euclidean(p1, p2, w, h):
    """Distance between two mediapipe points"""
    return np.sqrt(((p1.x - p2.x) * w) ** 2 + ((p1.y - p2.y) * h) ** 2)


def golden_ratio_score(width, height):
    """Compute Golden Proportion Score (ideal ≈ 1.618)"""
    if height == 0:
        return 0
    ratio = width / height
    return 1 - abs(1.618 - ratio) / 1.618


def compute_smile_metrics(landmarks, w, h):
    """Compute all major metrics used in the research paper."""

    left_corner = landmarks[61]
    right_corner = landmarks[291]
    upper_lip = landmarks[0]
    lower_lip = landmarks[17]
    left_eye_outer = landmarks[33]
    right_eye_outer = landmarks[263]

    # Width & height
    mouth_width = euclidean(left_corner, right_corner, w, h)
    mouth_height = euclidean(upper_lip, lower_lip, w, h)

    # Smile ratio (width/height)
    smile_ratio = mouth_width / mouth_height if mouth_height > 0 else 0

    # Curvature (lip arc calculation)
    mid_upper = landmarks[13]
    curvature = euclidean(mid_upper, upper_lip, w, h)

    # Symmetry index (left vs right)
    nose = landmarks[1]
    left_dist = abs(nose.x - left_corner.x)
    right_dist = abs(right_corner.x - nose.x)
    symmetry = min(left_dist, right_dist) / max(left_dist, right_dist)

    # Eye-to-mouth proportionality (Golden Ratio)
    inter_eye = euclidean(left_eye_outer, right_eye_outer, w, h)
    golden_score = golden_ratio_score(mouth_width, inter_eye)  # paper uses similar logic

    return {
        "width": mouth_width,
        "height": mouth_height,
        "smile_ratio": smile_ratio,
        "curvature": curvature,
        "symmetry": symmetry,
        "golden_score": golden_score
    }


def classify_smile(smile_ratio, curvature, golden_score):
    """Classify smile based on paper conditions."""

    if smile_ratio > 6.2 and curvature > 14 and golden_score > 0.75:
        return "Broad Smile"
    elif smile_ratio > 5.4 and curvature > 10:
        return "Moderate Smile"
    elif smile_ratio > 4.5:
        return "Slight Smile"
    else:
        return "Neutral"


