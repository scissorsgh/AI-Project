"""Conservative source-to-target registration for a planar board."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Features:
    points: np.ndarray
    descriptors: np.ndarray | None


def features(gray: np.ndarray, excluded: np.ndarray) -> Features:
    blocked = cv2.dilate(excluded, np.ones((11, 11), np.uint8))
    keys, descriptors = cv2.SIFT_create(nfeatures=1200).detectAndCompute(gray, cv2.bitwise_not(blocked))
    return Features(np.asarray([key.pt for key in keys], dtype=np.float32).reshape(-1, 2), descriptors)


def project(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(points.reshape(-1, 1, 2), matrix).reshape(-1, 2)


def homography(source: Features, target: Features, shape: tuple[int, int]) -> np.ndarray | None:
    if min(len(source.points), len(target.points)) < 12:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def ratio_matches(first: np.ndarray, second: np.ndarray) -> dict[int, int]:
        return {pair[0].queryIdx: pair[0].trainIdx for pair in matcher.knnMatch(first, second, k=2)
                if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance}

    forward = ratio_matches(source.descriptors, target.descriptors)
    reverse = ratio_matches(target.descriptors, source.descriptors)
    pairs = [(i, j) for i, j in forward.items() if reverse.get(j) == i]
    if len(pairs) < 12:
        return None
    source_index, target_index = zip(*pairs)
    a = source.points[list(source_index)]
    b = target.points[list(target_index)]
    method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
    matrix, flags = cv2.findHomography(a, b, method, 2.5, maxIters=2000, confidence=0.995)
    if matrix is None or flags is None or not np.isfinite(matrix).all():
        return None
    inliers = flags.ravel().astype(bool)
    if inliers.sum() < 12 or inliers.mean() < 0.50:
        return None
    h, w = shape
    for points in (a[inliers], b[inliers]):
        if cv2.contourArea(cv2.convexHull(points)) < 0.012 * h * w:
            return None
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return None
    error = np.maximum(np.linalg.norm(project(a[inliers], matrix) - b[inliers], axis=1),
                       np.linalg.norm(project(b[inliers], inverse) - a[inliers], axis=1))
    if not np.isfinite(error).all() or np.median(error) > 2.5 or np.quantile(error, 0.90) > 5:
        return None
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    denominators = corners @ matrix[2, :2] + matrix[2, 2]
    if np.any(np.abs(denominators) < 1e-7) or np.any(np.sign(denominators) != np.sign(denominators[0])):
        return None
    warped = project(corners, matrix)
    area = cv2.contourArea(warped, oriented=True)
    if not cv2.isContourConvex(warped) or not (0.35 * h * w < area < 2.8 * h * w):
        return None
    overlap, _ = cv2.intersectConvexConvex(corners, warped)
    if overlap < 0.30 * h * w:
        return None
    return matrix


def warp_candidate(source: np.ndarray, source_blocked: np.ndarray, target_gray: np.ndarray,
                   target_blocked: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Accept only overlapping, visible content that agrees outside the occlusion."""
    h, w = target_gray.shape
    warped = cv2.warpPerspective(source, matrix, (w, h), flags=cv2.INTER_LINEAR)
    visible = cv2.warpPerspective((source_blocked == 0).astype(np.uint8) * 255, matrix, (w, h),
                                  flags=cv2.INTER_LINEAR) == 255
    visible = cv2.erode(visible.astype(np.uint8), np.ones((3, 3), np.uint8),
                        borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    common = visible & (target_blocked == 0)
    if np.count_nonzero(common) < 0.12 * h * w:
        return None
    source_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    difference = source_gray.astype(np.int16) - target_gray.astype(np.int16)
    samples = difference[::3, ::3][common[::3, ::3]]
    shift = float(np.median(samples))
    if abs(shift) > 32 or np.quantile(np.abs(samples - shift), 0.85) > 31:
        return None
    safe_common = cv2.erode(common.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    first = (cv2.Canny(source_gray, 50, 120) > 0) & safe_common
    second = (cv2.Canny(target_gray, 50, 120) > 0) & safe_common
    tolerance = np.ones((5, 5), np.uint8)
    for edges, other in ((first, second), (second, first)):
        count = int(edges.sum())
        if count >= 80:
            nearby = cv2.dilate(other.astype(np.uint8), tolerance).astype(bool)
            if np.count_nonzero(edges & nearby) / count < 0.42:
                return None
    if abs(shift) > 2:
        table = np.clip(np.arange(256) - shift, 0, 255).astype(np.uint8)
        warped = cv2.LUT(warped, table)
    return warped, visible
