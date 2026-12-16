import cv2
import numpy as np


def build_similarity_homography(
    width: int, height: int, angle_deg: float = 0.0, scale: float = 1.0
) -> np.ndarray:
    """Build an exact 3x3 similarity homography matrix around the image center."""
    center = (width / 2.0, height / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, scale)
    H = np.vstack([M, [0.0, 0.0, 1.0]]).astype(np.float64)
    return H


def apply_perturbation(
    img: np.ndarray,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    blur_sigma: float = 0.0,
    border_margin: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply a known geometric transform and optional Gaussian blur to an image.
    Uses BORDER_REFLECT_101 to avoid artificial black border edges, and returns
    an eroded binary valid_mask indicating interior pixels that belong to the
    original unpadded content.
    """
    h, w = img.shape[:2]
    H_gt = build_similarity_homography(w, h, angle_deg=angle_deg, scale=scale)
    warped = cv2.warpPerspective(
        img, H_gt, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )

    # Track true interior pixels so artificial warped borders cannot bias matching
    ones = np.full((h, w), 255, dtype=np.uint8)
    raw_mask = cv2.warpPerspective(
        ones,
        H_gt,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    if border_margin > 0:
        kernel = np.ones((2 * border_margin + 1, 2 * border_margin + 1), dtype=np.uint8)
        valid_mask = cv2.erode(raw_mask, kernel) > 0
    else:
        valid_mask = raw_mask > 0

    if blur_sigma > 0.0:
        warped = cv2.GaussianBlur(
            warped, ksize=(0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma
        )

    return warped, H_gt, valid_mask