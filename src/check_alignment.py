"""Exercise perspective registration with known geometry and an occlusion."""
from __future__ import annotations

import cv2
import numpy as np

from alignment import features, homography, project, warp_candidate


def main() -> None:
    cv2.setNumThreads(2)
    generator = np.random.default_rng(721)
    source = np.full((480, 720, 3), (40, 76, 48), np.uint8)
    for index in range(150):
        x, y = generator.integers((10, 20), (675, 460))
        shade = int(generator.integers(135, 255))
        cv2.putText(source, str(index), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (shade, shade, shade), 1, cv2.LINE_AA)
    expected = np.array([[0.92, 0.045, 24], [-0.034, 0.96, 22], [0.00015, -0.00021, 1]])
    target = cv2.warpPerspective(source, expected, (720, 480))
    source_clear = np.zeros(source.shape[:2], np.uint8)
    target_blocked = source_clear.copy()
    cv2.rectangle(target_blocked, (265, 145), (430, 370), 255, -1)
    target[target_blocked > 0] = (145, 96, 58)
    source_features = features(cv2.cvtColor(source, cv2.COLOR_BGR2GRAY), source_clear)
    target_gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    matrix = homography(source_features, features(target_gray, target_blocked), target_gray.shape)
    assert matrix is not None, "Synthetic perspective transform was rejected"
    points = np.float32([[120, 145], [500, 175], [340, 270], [90, 400]])
    error = np.linalg.norm(project(points, expected) - project(points, matrix), axis=1)
    assert error.max() < 2.5, f"Incorrect reprojection: {error.tolist()}"
    blocked = source_clear.copy()
    blocked[250:300, 330:390] = 255
    candidate = warp_candidate(source, blocked, target_gray, target_blocked, matrix)
    assert candidate is not None, "Aligned candidate failed its visibility check"
    _, usable = candidate
    x, y = project(np.float32([[360, 275]]), expected).round().astype(int)[0]
    assert not usable[y, x], "Source person mask leaked into the reconstruction"
    assert usable[220, 300], "Visible board region was incorrectly discarded"
    blank = np.full_like(target_gray, 90)
    assert homography(source_features, features(blank, source_clear), blank.shape) is None
    print(f"Perspective registration OK | max synthetic point error: {error.max():.2f} px")


if __name__ == "__main__":
    main()
