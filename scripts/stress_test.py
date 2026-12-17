import hashlib
import cv2
import numpy as np


def _deterministic_seed(base_seed: int, key: str) -> int:
    """Create a cross-run deterministic 32-bit seed from base_seed and a string key."""
    digest = hashlib.md5(f"{base_seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


def build_similarity_homography(
    width: int, height: int, angle_deg: float = 0.0, scale: float = 1.0
) -> np.ndarray:
    """Build an exact 3x3 similarity homography matrix around the image center."""
    center = (width / 2.0, height / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, scale)
    return np.vstack([M, [0.0, 0.0, 1.0]]).astype(np.float64)


def build_perspective_homography(
    width: int, height: int, max_shift_px: float, seed: int
) -> np.ndarray:
    """Build a deterministic 4-corner random projective homography."""
    rng = np.random.default_rng(seed)
    src = np.array(
        [[0.0, 0.0], [width - 1.0, 0.0], [width - 1.0, height - 1.0], [0.0, height - 1.0]],
        dtype=np.float32,
    )
    offsets = rng.uniform(-max_shift_px, max_shift_px, size=(4, 2)).astype(np.float32)
    dst = src + offsets
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)


def apply_multiplicative_speckle(
    img: np.ndarray, looks: float, seed: int
) -> np.ndarray:
    """Apply physically motivated L-look Gamma multiplicative SAR speckle noise."""
    rng = np.random.default_rng(seed)
    arr = img.astype(np.float32) / 255.0
    # Generate single-channel speckle field so grayscale/3-channel SAR stays spatially coherent
    h, w = arr.shape[:2]
    noise = rng.gamma(shape=looks, scale=1.0 / looks, size=(h, w)).astype(np.float32)
    if arr.ndim == 3:
        noise = noise[:, :, None]
    noisy = np.clip(arr * noise, 0.0, 1.0)
    return (noisy * 255.0).round().astype(np.uint8)


def apply_contrast_gamma(
    img: np.ndarray, gamma: float, alpha: float = 0.85, beta: float = 0.05
) -> np.ndarray:
    """Apply nonlinear radiometric tone/contrast distortion."""
    arr = np.clip(img.astype(np.float32) / 255.0, 1e-6, 1.0)
    shifted = np.clip(alpha * np.power(arr, gamma) + beta, 0.0, 1.0)
    return (shifted * 255.0).round().astype(np.uint8)


def apply_perturbation(
    img: np.ndarray,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    perspective_shift_px: float = 0.0,
    blur_sigma: float = 0.0,
    speckle_looks: float = 0.0,
    contrast_gamma: float = 1.0,
    border_margin: int = 16,
    base_seed: int = 42,
    pair_key: str = "default",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply a controlled geometric and/or radiometric perturbation to img1 (SAR)
    and return (warped_img, H_gt, valid_mask).
    """
    h, w = img.shape[:2]

    if perspective_shift_px > 0.0:
        p_seed = _deterministic_seed(base_seed, f"persp:{pair_key}:{perspective_shift_px}")
        H_gt = build_perspective_homography(w, h, max_shift_px=perspective_shift_px, seed=p_seed)
    else:
        H_gt = build_similarity_homography(w, h, angle_deg=angle_deg, scale=scale)

    warped = cv2.warpPerspective(
        img, H_gt, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )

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
        warped = cv2.GaussianBlur(warped, ksize=(0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)

    if speckle_looks > 0.0:
        s_seed = _deterministic_seed(base_seed, f"speckle:{pair_key}:{speckle_looks}")
        warped = apply_multiplicative_speckle(warped, looks=speckle_looks, seed=s_seed)

    if abs(contrast_gamma - 1.0) > 1e-6:
        warped = apply_contrast_gamma(warped, gamma=contrast_gamma)

    return warped, H_gt, valid_mask


def build_condition_list(cfg: dict) -> list[dict]:
    """Expand YAML perturbation config into a clean ordered list of benchmark conditions."""
    p = cfg["perturbations"]
    conditions: list[dict] = []

    for ang in p.get("rotations_deg", [0]):
        if float(ang) == 0.0:
            conditions.append(
                {
                    "cond_id": "identity",
                    "sweep": "identity",
                    "param_label": "0 deg",
                    "angle_deg": 0.0,
                    "scale": 1.0,
                    "perspective_shift_px": 0.0,
                    "blur_sigma": 0.0,
                    "speckle_looks": 0.0,
                    "contrast_gamma": 1.0,
                }
            )
        else:
            conditions.append(
                {
                    "cond_id": f"rot_{int(ang)}",
                    "sweep": "rotation",
                    "param_label": f"{int(ang)} deg",
                    "angle_deg": float(ang),
                    "scale": 1.0,
                    "perspective_shift_px": 0.0,
                    "blur_sigma": 0.0,
                    "speckle_looks": 0.0,
                    "contrast_gamma": 1.0,
                }
            )

    for sc in p.get("scales", []):
        if abs(float(sc) - 1.0) > 1e-6:
            conditions.append(
                {
                    "cond_id": f"scale_{sc:.2f}".replace(".", "p"),
                    "sweep": "scale",
                    "param_label": f"{sc:.2f}x",
                    "angle_deg": 0.0,
                    "scale": float(sc),
                    "perspective_shift_px": 0.0,
                    "blur_sigma": 0.0,
                    "speckle_looks": 0.0,
                    "contrast_gamma": 1.0,
                }
            )

    for shift in p.get("perspective_shifts_px", []):
        if float(shift) > 0.0:
            conditions.append(
                {
                    "cond_id": f"persp_{int(shift)}",
                    "sweep": "perspective",
                    "param_label": f"+/-{int(shift)} px",
                    "angle_deg": 0.0,
                    "scale": 1.0,
                    "perspective_shift_px": float(shift),
                    "blur_sigma": 0.0,
                    "speckle_looks": 0.0,
                    "contrast_gamma": 1.0,
                }
            )

    for sig in p.get("blur_sigmas", []):
        if float(sig) > 0.0:
            conditions.append(
                {
                    "cond_id": f"blur_{sig:.1f}".replace(".", "p"),
                    "sweep": "degradation",
                    "param_label": f"blur s={sig:.1f}",
                    "angle_deg": 0.0,
                    "scale": 1.0,
                    "perspective_shift_px": 0.0,
                    "blur_sigma": float(sig),
                    "speckle_looks": 0.0,
                    "contrast_gamma": 1.0,
                }
            )

    for looks in p.get("speckle_looks", []):
        if float(looks) > 0.0:
            conditions.append(
                {
                    "cond_id": f"speckle_L{int(looks)}",
                    "sweep": "degradation",
                    "param_label": f"speckle L={int(looks)}",
                    "angle_deg": 0.0,
                    "scale": 1.0,
                    "perspective_shift_px": 0.0,
                    "blur_sigma": 0.0,
                    "speckle_looks": float(looks),
                    "contrast_gamma": 1.0,
                }
            )

    for gam in p.get("contrast_gammas", []):
        if abs(float(gam) - 1.0) > 1e-6:
            conditions.append(
                {
                    "cond_id": f"contrast_g{gam:.1f}".replace(".", "p"),
                    "sweep": "degradation",
                    "param_label": f"gamma={gam:.1f}",
                    "angle_deg": 0.0,
                    "scale": 1.0,
                    "perspective_shift_px": 0.0,
                    "blur_sigma": 0.0,
                    "speckle_looks": 0.0,
                    "contrast_gamma": float(gam),
                }
            )

    return conditions