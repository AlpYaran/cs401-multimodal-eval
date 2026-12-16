import time
import cv2
import numpy as np


def evaluate_matches(
    pts0: np.ndarray,
    pts1: np.ndarray,
    H_gt: np.ndarray,
    img_shape: tuple[int, int],
    ransac_thresh: float = 3.0,
) -> dict:
    """
    Evaluate predicted keypoint correspondences against a known ground-truth homography.

    Args:
        pts0: (N, 2) matched point coordinates in the source image.
        pts1: (N, 2) matched point coordinates in the target image.
        H_gt: Ground-truth 3x3 homography mapping img0 -> img1.
        img_shape: (height, width) of the source image.
        ransac_thresh: Reprojection error threshold (px) for RANSAC.
    """
    num_matches = int(len(pts0))
    if num_matches < 4:
        return {
            "num_matches": num_matches,
            "num_inliers": 0,
            "inlier_ratio": 0.0,
            "corner_err_px": float("inf"),
            "sr_5px": False,
            "sr_10px": False,
        }

    ransac_method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
    H_est, mask = cv2.findHomography(
        pts0.astype(np.float32),
        pts1.astype(np.float32),
        ransac_method,
        ransacReprojThreshold=ransac_thresh,
        maxIters=10000,
        confidence=0.9999,
    )

    if H_est is None or mask is None:
        return {
            "num_matches": num_matches,
            "num_inliers": 0,
            "inlier_ratio": 0.0,
            "corner_err_px": float("inf"),
            "sr_5px": False,
            "sr_10px": False,
        }

    num_inliers = int(mask.ravel().sum())
    inlier_ratio = num_inliers / max(num_matches, 1)

    h, w = img_shape
    corners = np.array(
        [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32
    ).reshape(-1, 1, 2)

    gt_corners = cv2.perspectiveTransform(corners, H_gt).reshape(-1, 2)
    est_corners = cv2.perspectiveTransform(corners, H_est).reshape(-1, 2)
    corner_err = float(np.mean(np.linalg.norm(gt_corners - est_corners, axis=1)))

    return {
        "num_matches": num_matches,
        "num_inliers": num_inliers,
        "inlier_ratio": round(inlier_ratio, 4),
        "corner_err_px": round(corner_err, 3),
        "sr_5px": corner_err < 5.0,
        "sr_10px": corner_err < 10.0,
    }


def run_sift_baseline(
    img0: np.ndarray, img1: np.ndarray, ratio: float = 0.75
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run classical detector-based baseline (SIFT + Lowe's ratio test)."""
    gray0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY) if img0.ndim == 3 else img0
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) if img1.ndim == 3 else img1

    t0 = time.perf_counter()
    sift = cv2.SIFT_create(nfeatures=2000)
    kp0, des0 = sift.detectAndCompute(gray0, None)
    kp1, des1 = sift.detectAndCompute(gray1, None)

    if des0 is None or des1 is None or len(kp0) < 2 or len(kp1) < 2:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return np.empty((0, 2)), np.empty((0, 2)), round(elapsed_ms, 2)

    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw_matches = bf.knnMatch(des0, des1, k=2)

    pts0, pts1 = [], []
    for pair in raw_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio * n.distance:
                pts0.append(kp0[m.queryIdx].pt)
                pts1.append(kp1[m.trainIdx].pt)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return np.array(pts0, dtype=np.float32), np.array(pts1, dtype=np.float32), round(elapsed_ms, 2)